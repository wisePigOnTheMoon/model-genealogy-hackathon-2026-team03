"""Leave-one-student-out FULL fine-tune of Qwen3.5-9B (text tower) on public student outputs (+ teacher outputs).

    CUDA_VISIBLE_DEVICES=3 ~/kevin/vllm-tf525/bin/python train_loso_q.py --holdout 378bfb1c [--smoke]

Same data/labels as train_loso.py (multi-hot cell teacher sets, controls all-zero, one-hot teacher rows, BCE).
Fits one 80 GB H100: bf16 weights + torchao AdamW8bit with bf16 stochastic rounding + gradient checkpointing.
Writes loso<tag>_<holdout>.jsonl (tag default 'q9').
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchao.optim import AdamW8bit
from train_lfm import TEACHERS, batches
from transformers import AutoModel, AutoTokenizer

MODEL = "Qwen/Qwen3.5-9B"
CACHE = "/home/team03/hf-cache"
HERE = Path(__file__).parent


class QClf(nn.Module):
    def __init__(self):
        super().__init__()
        full = AutoModel.from_pretrained(
            MODEL, cache_dir=CACHE, dtype=torch.bfloat16, use_kernels=False
        )
        self.body = full.language_model if hasattr(full, "language_model") else full
        del full
        self.head = nn.Linear(self.body.config.hidden_size, len(TEACHERS))  # fp32

    def forward(self, ids, mask):
        h = self.body(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask.unsqueeze(-1).float()
        return self.head((h * m).sum(1) / m.sum(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--teacher-n", type=int, default=3000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=384)
    ap.add_argument("--tag", default="q9")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="20 steps, report speed + memory, no output",
    )
    args = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    keys = json.load(open(HERE / "public_keys.json"))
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
    for r in trows[: args.teacher_n]:
        train.append(
            {"_x": r["text"], "_y": [1.0 if t == r["label"] else 0.0 for t in TEACHERS]}
        )
    print(f"holdout {args.holdout}: train {len(train)} test {len(test)}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=CACHE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = QClf().cuda()
    model.body.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.body.config.use_cache = False
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B", flush=True)
    opt_b = AdamW8bit(
        model.body.parameters(),
        lr=args.lr,
        weight_decay=0.01,
        bf16_stochastic_round=True,
    )
    opt_h = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=0.01)
    steps = 20 if args.smoke else math.ceil(len(train) / args.bs * args.epochs)

    def f(s):
        return min(1.0, (s + 1) / 30) * max(0.0, 1 - s / steps)

    scheds = [torch.optim.lr_scheduler.LambdaLR(o, f) for o in (opt_b, opt_h)]
    lossf = nn.BCEWithLogitsLoss()
    step, t0 = 0, time.time()
    model.train()
    while step < steps:
        for chunk, ids, mask in batches(train, tok, args.bs, args.maxlen, True):
            y = torch.tensor([r["_y"] for r in chunk]).cuda()
            loss = lossf(model(ids, mask), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in (opt_b, opt_h):
                o.step()
                o.zero_grad(set_to_none=True)
            for s in scheds:
                s.step()
            step += 1
            if step % 25 == 0 or args.smoke:
                print(
                    f"step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s "
                    f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G",
                    flush=True,
                )
            if step >= steps:
                break
    if args.smoke:
        print(
            f"SMOKE {(time.time() - t0) / steps:.2f}s/step; full run would be "
            f"{math.ceil(len(train) / args.bs * 1.0)} steps/epoch",
            flush=True,
        )
        return
    model.eval()
    probs = []
    with torch.no_grad():
        for chunk, ids, mask in batches(test, tok, 32, args.maxlen, False):
            probs.append(torch.sigmoid(model(ids, mask)).cpu())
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
