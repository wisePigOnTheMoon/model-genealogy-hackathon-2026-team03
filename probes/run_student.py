"""Run the cheap-battery prompts on one local student and save raw outputs.

    HF_HUB_CACHE=/home/team03/hf-cache CUDA_VISIBLE_DEVICES=0 \
        python probes/run_student.py henryac/<id> [--limit N]

Outputs keep special tokens so the thinking channel can be separated later.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from cheap_battery import FABRICATED, UNDERSPECIFIED, mcq  # noqa: E402

from genealogy.models import STUDENT_MODELS  # noqa: E402


def prompts() -> list[dict]:
    rows = [json.loads(line) for line in (HERE / "data/calibration_mcq.jsonl").open()]
    questions = [q for i in range(0, 400, 100) for q in rows[i : i + 50]]
    items = [
        {"exp": "cal", "id": q["id"], "answer": q["answer"], "prompt": mcq(q["question"], q["choices"])}
        for q in questions
    ]
    items += [
        {"exp": "fab", "id": f"fab-{i:02d}", "prompt": mcq(q, c)}
        for i, (q, c) in enumerate(FABRICATED)
    ]
    items += [
        {"exp": "und", "id": f"und-{i:02d}", "prompt": p}
        for i, p in enumerate(UNDERSPECIFIED)
    ]
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("student_id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=1500)
    parser.add_argument("--no-thinking", action="store_true")
    args = parser.parse_args()

    student = STUDENT_MODELS[args.student_id]
    tok = AutoTokenizer.from_pretrained(student.repo_id, revision=student.revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = dict(revision=student.revision, dtype="auto", device_map={"": 0})
    try:
        model = AutoModelForCausalLM.from_pretrained(student.repo_id, **kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(student.repo_id, **kwargs)
    model.eval()

    items = prompts()[: args.limit] if args.limit else prompts()
    for item in items:
        item["rendered"] = tok.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=not args.no_thinking,
        )
    items.sort(key=lambda item: len(item["rendered"]))

    suffix = "-nothink" if args.no_thinking else ""
    out_dir = HERE / "results/students"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{student.id.split('/')[-1]}{suffix}.jsonl"
    with out_path.open("w") as out:
        for start in range(0, len(items), args.batch):
            batch = items[start : start + args.batch]
            enc = tok(
                [item["rendered"] for item in batch],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens)
            new = gen[:, enc["input_ids"].shape[1] :]
            for item, ids in zip(batch, new):
                ids = ids[ids != tok.pad_token_id]
                record = {k: v for k, v in item.items() if k != "rendered"}
                record["n_tokens"] = int(ids.numel())
                record["raw"] = tok.decode(ids, skip_special_tokens=False)
                out.write(json.dumps(record) + "\n")
            out.flush()
            print(f"{student.id[-8:]} {start + len(batch)}/{len(items)}", flush=True)
    if args.limit:
        print(items[0]["rendered"][-300:])
        print("=====")
        for line in out_path.open():
            print(json.loads(line)["raw"][:700], "\n-----")


if __name__ == "__main__":
    main()
