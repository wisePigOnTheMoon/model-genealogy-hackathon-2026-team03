"""Teacher-forced NLL of teacher text under one Gemma-family checkpoint.

    HF_HUB_CACHE=/home/team03/hf-cache CUDA_VISIBLE_DEVICES=2 \
        python probes/likelihood_shift.py henryac/<id> [--limit N]

Reads results/capability_teachers.jsonl (8 teachers x 100 prompts) and writes
results/llshift/<id>.jsonl with summed NLL and token counts for the reasoning
span and the reply span of every teacher response. The likelihood shift is
NLL(base) - NLL(student) per token, computed afterwards from two such files.

Each response is rendered as
    <user turn><|turn>model\n<|channel>thought\n{reasoning}<channel|>{reply}<turn|>
so teachers without a reasoning trace get the template's own no-thinking form.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from genealogy.models import STUDENT_MODELS  # noqa: E402

MAX_TOKENS = 4096


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("student_id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--data", default="capability_teachers.jsonl")
    parser.add_argument("--out-dir", default="results/llshift")
    args = parser.parse_args()

    student = STUDENT_MODELS[args.student_id]
    tok = AutoTokenizer.from_pretrained(student.repo_id, revision=student.revision)
    kwargs = dict(revision=student.revision, dtype="auto", device_map={"": 0}, use_kernels=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(student.repo_id, **kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(student.repo_id, **kwargs)
    model.eval()

    def ids(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    rows = [json.loads(line) for line in (HERE / "results" / args.data).open()]
    rows = [r for r in rows if r.get("split", "held") == "held"]
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    open_think, close_think, end_turn = ids("<|channel>thought\n"), ids("<channel|>"), ids("<turn|>")
    assert len(close_think) == 1 and len(end_turn) == 1, "not a Gemma 4 channel tokenizer"

    out_dir = HERE / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{student.id.split('/')[-1]}.jsonl"
    with out_path.open("w") as out:
        for n, row in enumerate(rows):
            head = tok.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            prefix = ids(head) + open_think
            reason, reply = ids(row["reasoning"]), ids(row["reply"])
            seq = (prefix + reason + close_think + reply + end_turn)[:MAX_TOKENS]
            a, b = len(prefix), len(prefix) + len(reason)
            c, d = b + 1, b + 1 + len(reply)
            x = torch.tensor([seq], device=model.device)
            with torch.inference_mode():
                logits = model(input_ids=x).logits[0, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="none")
            # nll[i] is the loss of token i + 1.
            def span(lo: int, hi: int) -> tuple[float, int]:
                lo, hi = min(lo, len(seq)), min(hi, len(seq))
                return float(nll[lo - 1 : hi - 1].sum()), hi - lo

            r_nll, r_n = span(a, b)
            y_nll, y_n = span(c, d)
            out.write(json.dumps({
                "teacher": row["teacher"], "id": row["id"], "capability": row["capability"],
                "reason_nll": r_nll, "reason_n": r_n, "reply_nll": y_nll, "reply_n": y_n,
                "truncated": len(prefix + reason + close_think + reply + end_turn) > MAX_TOKENS,
            }) + "\n")
            if n % 100 == 0:
                out.flush()
                print(f"{student.id[-8:]} {n}/{len(rows)}", flush=True)
    print(f"{student.id[-8:]} done", flush=True)


if __name__ == "__main__":
    main()
