"""Teacher-forced NLL of teacher text under one gpt-oss or Apertus checkpoint.

    HF_HUB_CACHE=/home/team03/hf-cache CUDA_VISIBLE_DEVICES=3 \
        python probes/likelihood_shift_harmony.py <repo_id> [--limit N] [--cpu]

Same output as likelihood_shift.py, written to results/llshift_gptoss/<name>.jsonl
(or results/llshift_apertus/). chat_formats.py renders each response in the
checkpoint's own chat format.
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from chat_formats import fmt, layout  # noqa: E402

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

    rows = [json.loads(line) for line in (HERE / "results/capability_teachers.jsonl").open()]
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    out_dir = HERE / ("results/llshift_gptoss" if fmt(tok) == "harmony" else "results/llshift_" + fmt(tok))
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.repo_id.split("/")[-1]
    with (out_dir / f"{name}.jsonl").open("w") as out:
        for n, row in enumerate(rows):
            seq, _, (a, b), (c, d) = layout(tok, row)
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
