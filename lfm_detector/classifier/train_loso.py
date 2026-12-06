"""Leave-one-student-out fine-tuning of LFM3-1.7B on public student outputs (+ teacher outputs).

    CUDA_VISIBLE_DEVICES=3 ~/kevin/vllm-tf525/bin/python train_loso.py --holdout 378bfb1c [--teacher-n 3000]
    --holdout all : train on all 9 public students, score every student (private included)

Each student record is labelled with the multi-hot teacher set of its capability cell from the public answer keys
(controls: all zeros); teacher records are one-hot. One sigmoid output per teacher, BCE loss. The held-out student's
records are scored and written to loso_<holdout>.jsonl (per record: sigmoid prob per teacher).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from train_lfm import CACHE, MODEL, TEACHERS, Clf, batches
from transformers import AutoTokenizer

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument(
        "--teacher-n",
        type=int,
        default=3000,
        help="teacher rows mixed in (0 = students only)",
    )
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=384)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teach-extra", default="")
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    keys = json.load(open(HERE / "public_keys.json"))  # sid -> cap -> [teachers]
    srows = [json.loads(l) for l in open(HERE / "students_text.jsonl")]
    train, test = [], []
    for r in srows:
        if r["sid"] in keys and not r["sid"].startswith(args.holdout):
            r["_y"] = [1.0 if t in keys[r["sid"]][r["cap"]] else 0.0 for t in TEACHERS]
            train.append(r)
        elif args.holdout == "all" or r["sid"].startswith(args.holdout):
            test.append(r)
    trows = [json.loads(l) for l in open(HERE / "teach.jsonl")]
    trows = [r for r in trows if r["text"]]
    random.shuffle(trows)
    trows = trows[: args.teacher_n]
    if args.teach_extra:
        trows += [
            r
            for r in (json.loads(l) for l in open(HERE / args.teach_extra))
            if r.get("text")
        ]
    for r in trows:
        train.append(
            {"_x": r["text"], "_y": [1.0 if t == r["label"] else 0.0 for t in TEACHERS]}
        )
    print(f"holdout {args.holdout}: train {len(train)} test {len(test)}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=CACHE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = Clf().cuda()
    model.body.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(
        [
            {"params": model.body.parameters(), "lr": args.lr},
            {"params": model.head.parameters(), "lr": 1e-3},
        ],
        weight_decay=0.01,
    )
    steps = math.ceil(len(train) / args.bs * args.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 30) * max(0.0, 1 - s / steps)
    )
    lossf = nn.BCEWithLogitsLoss()
    step, t0 = 0, time.time()
    while step < steps:
        for chunk, ids, mask in batches(train, tok, args.bs, args.maxlen, True):
            y = torch.tensor([r["_y"] for r in chunk]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(ids, mask).float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                print(
                    f"step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s",
                    flush=True,
                )
            if step >= steps:
                break
    model.eval()
    probs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for chunk, ids, mask in batches(test, tok, 32, args.maxlen, False):
            probs.append(torch.sigmoid(model(ids, mask).float()).cpu())
    P = torch.cat(probs).tolist() if probs else []
    with open(HERE / f"loso{args.tag}_{args.holdout}.jsonl", "w") as f:
        for r, p in zip(test, P):
            f.write(
                json.dumps(
                    {k: r[k] for k in ("sid", "cap", "bench", "id", "temp", "src")}
                    | {"p": dict(zip(TEACHERS, p))}
                )
                + "\n"
            )
    print(f"DONE {args.holdout} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
