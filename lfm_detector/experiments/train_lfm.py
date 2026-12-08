"""Teacher-only baseline: LFM3-1.7B trained on teacher rows alone (softmax, CE), then
every student response scored. Superseded by classifier/train_loso.py, which also
trains on public student rows.

    python -m lfm_detector.experiments.train_lfm --field text --tag think

Writes work/preds_<tag>.jsonl: per student response, log-probs per teacher.
"""

import argparse
import json
import random

import torch
import torch.nn as nn

from lfm_detector.classifier.model import Clf, fit, predict, tokenizer
from lfm_detector.common import STUDENTS_TEXT, TEACH, TEACHERS, WORK, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--field", default="text", help="text (reasoning or answer) | answer"
    )
    ap.add_argument("--tag", default="think")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=512)
    args = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    rows = [r for r in read_jsonl(TEACH) if r[args.field]]
    for r in rows:
        r["_x"] = r[args.field]
        r["_y"] = TEACHERS.index(r["label"])
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    print(f"train {len(train)} val {len(val)}", flush=True)

    tok = tokenizer()
    model = Clf().cuda()
    fit(
        model,
        train,
        tok,
        nn.CrossEntropyLoss(),
        epochs=args.epochs,
        lr=args.lr,
        bs=args.bs,
        maxlen=args.maxlen,
        log_every=50,
    )
    pred = predict(model, val, tok, args.maxlen).argmax(-1)
    acc = (pred == torch.tensor([r["_y"] for r in val])).float().mean().item()
    print(f"VAL teacher-ID accuracy {acc:.3f}", flush=True)

    srows = read_jsonl(STUDENTS_TEXT)
    for r in srows:
        r["_x"] = r["_a"] if args.field == "answer" else r["_x"]
    srows = [r for r in srows if r["_x"]]
    logp = torch.log_softmax(predict(model, srows, tok, args.maxlen), -1).tolist()
    with open(WORK / f"preds_{args.tag}.jsonl", "w") as f:
        for r, p in zip(srows, logp):
            meta = {k: r[k] for k in ("sid", "cap", "bench", "id", "temp", "src")}
            f.write(json.dumps(meta | {"logp": dict(zip(TEACHERS, p))}) + "\n")


if __name__ == "__main__":
    main()
