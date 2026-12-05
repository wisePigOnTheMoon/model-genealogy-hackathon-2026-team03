"""Teacher-forced NLL of teacher text under one gpt-oss (harmony format) checkpoint.

    HF_HUB_CACHE=/home/team03/hf-cache CUDA_VISIBLE_DEVICES=3 \
        python probes/likelihood_shift_harmony.py <repo_id> [--limit N] [--cpu]

Same output as likelihood_shift.py, written to results/llshift_gptoss/<name>.jsonl.
Each response is rendered as
    <template head>...<|start|>assistant<|channel|>analysis<|message|>{reasoning}<|end|>
    <|start|>assistant<|channel|>final<|message|>{reply}<|return|>
and the analysis message is left out for teachers without a reasoning trace.
"""

import argparse
import glob
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
MAX_TOKENS = 4096


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    # The overlay cache has no refs/main, so load from the snapshot directory.
    org, repo = args.repo_id.split("/")
    path = glob.glob(f"{os.environ['HF_HUB_CACHE']}/models--{org}--{repo}/snapshots/*/")[0]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype="auto", device_map={"": "cpu" if args.cpu else 0}, use_kernels=False
    )
    model.eval()

    def ids(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    rows = [json.loads(line) for line in (HERE / "results/capability_teachers.jsonl").open()]
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    analysis, final = ids("<|channel|>analysis<|message|>"), ids("<|channel|>final<|message|>")
    between, stop = ids("<|end|><|start|>assistant"), ids("<|return|>")
    assert len(analysis) == 3 and len(final) == 3 and len(stop) == 1, "not a harmony tokenizer"

    out_dir = HERE / "results/llshift_gptoss"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.repo_id.split("/")[-1]
    with (out_dir / f"{name}.jsonl").open("w") as out:
        for n, row in enumerate(rows):
            head = ids(tok.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
            ))
            reason, reply = ids(row["reasoning"] or ""), ids(row["reply"])
            if reason:
                seq = head + analysis + reason + between + final + reply + stop
                a = len(head) + len(analysis)
                b = a + len(reason)
                c = b + len(between) + len(final)
            else:
                seq = head + final + reply + stop
                a = b = len(head)
                c = b + len(final)
            d = c + len(reply)
            full = len(seq)
            seq = seq[:MAX_TOKENS]
            x = torch.tensor([seq], device=model.device)
            with torch.inference_mode():
                logits = model(input_ids=x).logits[0, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="none")

            def span(lo: int, hi: int) -> tuple[float, int]:
                lo, hi = min(lo, len(seq)), min(hi, len(seq))
                return float(nll[lo - 1 : hi - 1].sum()), hi - lo

            r_nll, r_n = span(a, b)
            y_nll, y_n = span(c, d)
            out.write(json.dumps({
                "teacher": row["teacher"], "id": row["id"], "capability": row["capability"],
                "reason_nll": r_nll, "reason_n": r_n, "reply_nll": y_nll, "reply_n": y_n,
                "truncated": full > MAX_TOKENS,
            }) + "\n")
            if n % 100 == 0:
                out.flush()
                print(f"{name[:8]} {n}/{len(rows)}", flush=True)
    print(f"{name[:8]} done", flush=True)


if __name__ == "__main__":
    main()
