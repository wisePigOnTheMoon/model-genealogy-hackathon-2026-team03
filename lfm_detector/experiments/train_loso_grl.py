"""LOSO fine-tune of LFM3-1.7B with an ADVERSARIAL ARCHITECTURE HEAD (gradient reversal, DANN-style).

    CUDA_VISIBLE_DEVICES=4 ~/kevin/vllm-tf525/bin/python train_loso_grl.py --holdout 378bfb1c --grl 0.5 --tag grl

Same data/labels as train_loso.py. Extra: a linear head predicts the student's architecture (from arch.json;
teacher rows get class 'teacher') from the pooled embedding through a gradient-reversal layer, so the encoder is
pushed to drop architecture identity and keep teacher style. --xarch also drops the held-out student's
same-architecture students from training (honest cross-architecture CV).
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


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class GClf(Clf):
    def __init__(self, n_arch):
        super().__init__()
        self.arch_head = nn.Sequential(
            nn.Linear(self.body.config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, n_arch),
        )

    def forward(self, ids, mask, lam=0.0):
        h = self.body(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        z = (h * m).sum(1) / m.sum(1)
        return self.head(z), self.arch_head(GradRev.apply(z, lam))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--teacher-n", type=int, default=3000)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=384)
    ap.add_argument("--grl", type=float, default=0.5)
    ap.add_argument("--xarch", action="store_true")
    ap.add_argument(
        "--teach-extra",
        default="",
        help="extra teacher jsonl (e.g. teach_new.jsonl) mixed in fully",
    )
    ap.add_argument("--tag", default="grl")
    args = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    keys = json.load(open(HERE / "public_keys.json"))
    arch = {k: v["arch"] for k, v in json.load(open(HERE / "arch.json")).items()}
    hold = [s for s in keys if s.startswith(args.holdout)]
    hold_arch = arch[hold[0]] if hold else None
    srows = [json.loads(l) for l in open(HERE / "students_text.jsonl")]
    train, test = [], []
    for r in srows:
        if r["sid"] in keys and not r["sid"].startswith(args.holdout):
            if args.xarch and arch[r["sid"]] == hold_arch:
                continue
            r["_y"] = [1.0 if t in keys[r["sid"]][r["cap"]] else 0.0 for t in TEACHERS]
            r["_arch"] = arch[r["sid"]]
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
            {
                "_x": r["text"],
                "_y": [1.0 if t == r["label"] else 0.0 for t in TEACHERS],
                "_arch": "teacher",
            }
        )
    archs = sorted({r["_arch"] for r in train})
    print(
        f"holdout {args.holdout} ({hold_arch}): train {len(train)} test {len(test)} archs {archs}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=CACHE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = GClf(len(archs)).cuda()
    model.body.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(
        [
            {"params": model.body.parameters(), "lr": args.lr},
            {
                "params": list(model.head.parameters())
                + list(model.arch_head.parameters()),
                "lr": 1e-3,
            },
        ],
        weight_decay=0.01,
    )
    steps = math.ceil(len(train) / args.bs * args.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 30) * max(0.0, 1 - s / steps)
    )
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    step, t0 = 0, time.time()
    while step < steps:
        for chunk, ids, mask in batches(train, tok, args.bs, args.maxlen, True):
            y = torch.tensor([r["_y"] for r in chunk]).cuda()
            a = torch.tensor([archs.index(r["_arch"]) for r in chunk]).cuda()
            lam = args.grl * (
                2 / (1 + math.exp(-10 * step / steps)) - 1
            )  # DANN ramp 0 -> grl
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, aout = model(ids, mask, lam)
                l_t, l_a = bce(out.float(), y), ce(aout.float(), a)
            (l_t + l_a).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                print(
                    f"step {step}/{steps} teach-loss {l_t.item():.3f} arch-loss {l_a.item():.3f} lam {lam:.2f} "
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )
            if step >= steps:
                break
    model.eval()
    probs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for chunk, ids, mask in batches(test, tok, 32, args.maxlen, False):
            probs.append(torch.sigmoid(model(ids, mask)[0].float()).cpu())
    P = torch.cat(probs).tolist() if probs else []
    with open(HERE / f"loso{args.tag}_{args.holdout}.jsonl", "w") as fo:
        for r, p in zip(test, P):
            fo.write(
                json.dumps(
                    {k: r[k] for k in ("sid", "cap", "bench", "id", "temp", "src")}
                    | {"p": dict(zip(TEACHERS, p))}
                )
                + "\n"
            )
    print(f"DONE {args.holdout} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
