"""Train the LFM3-1.7B classifier on public students and teacher rows; score the rest.

    python -m lfm_detector.classifier.train_loso --holdout 378bfb1c
    python -m lfm_detector.classifier.train_loso --holdout all

--holdout <sid prefix>: train on the other 8 public students, score the held-out one
--holdout all:          train on all 9 public students, score every student

Student rows are labelled with the multi-hot teacher set of their capability cell from
the public answer keys (controls: all zeros); teacher rows (work/teach.jsonl) are
one-hot. One sigmoid per teacher, BCE loss. Writes
predictions/loso/loso_<holdout>.jsonl: per scored response, the sigmoid probability of
each teacher.

Needs work/students_text.jsonl and work/teach.jsonl (see pipeline/) and ~49 GB of GPU
memory.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from lfm_detector.classifier.model import Clf, fit, predict, tokenizer
from lfm_detector.common import (
    DATA,
    PREDICTIONS,
    STUDENTS_TEXT,
    TEACH,
    TEACHERS,
    WORK,
    load_json,
    read_jsonl,
)

META = ("sid", "cap", "bench", "id", "temp", "src")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument(
        "--teacher-n", type=int, default=3000, help="teacher rows mixed in (0 = none)"
    )
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="output file name: loso<tag>_<holdout>")
    ap.add_argument("--out-dir", type=Path, default=PREDICTIONS)
    ap.add_argument(
        "--teach-extra", default="", help="extra teacher rows (file name in work/)"
    )
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    keys = load_json(DATA / "public_keys.json")  # sid -> cap -> [teachers]
    train, test = [], []
    for r in read_jsonl(STUDENTS_TEXT):
        held_out = r["sid"].startswith(args.holdout)
        if r["sid"] in keys and not held_out:
            r["_y"] = [float(t in keys[r["sid"]][r["cap"]]) for t in TEACHERS]
            train.append(r)
        elif args.holdout == "all" or held_out:
            test.append(r)
    trows = [r for r in read_jsonl(TEACH) if r["text"]]
    random.shuffle(trows)
    trows = trows[: args.teacher_n]
    if args.teach_extra:
        trows += [r for r in read_jsonl(WORK / args.teach_extra) if r.get("text")]
    for r in trows:
        train.append(
            {"_x": r["text"], "_y": [float(t == r["label"]) for t in TEACHERS]}
        )
    print(f"holdout {args.holdout}: train {len(train)} test {len(test)}", flush=True)

    t0 = time.time()
    tok = tokenizer()
    model = Clf().cuda()
    fit(
        model,
        train,
        tok,
        nn.BCEWithLogitsLoss(),
        epochs=args.epochs,
        lr=args.lr,
        bs=args.bs,
        maxlen=args.maxlen,
    )
    probs = torch.sigmoid(predict(model, test, tok, args.maxlen)).tolist()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"loso{args.tag}_{args.holdout}.jsonl"
    with open(out, "w") as f:
        for r, p in zip(test, probs):
            rec = {k: r[k] for k in META} | {"p": dict(zip(TEACHERS, p))}
            f.write(json.dumps(rec) + "\n")
    print(f"DONE {args.holdout} -> {out} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
