"""Fine-tune LiquidAI/LFM3-1.7B as a teacher-ID classifier on teacher outputs, then score every student output.

    CUDA_VISIBLE_DEVICES=3 ~/kevin/vllm-tf525/bin/python train_lfm.py --field text --tag think

Training data: teach.jsonl (one teacher response per row; label = teacher; split by benchmark item, 10% val).
Model: LFM3 backbone + mean-pooled last hidden state + linear head over the 8 teachers; full fine-tune in bf16
autocast with fp32 master weights. Students: reasoning channel if present, else the full text (same as training
'text' = teacher reasoning if present, else answer). Writes preds_<tag>.jsonl: per student record, log-probs per teacher.
"""

import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from data import split_student  # noqa: E402

MODEL = "LiquidAI/LFM3-1.7B"
CACHE = "/home/team03/hf-cache"
TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
]
STUDENTS = Path.home() / "kevin/model-genealogy-hackathon-2026-team03/students"
BENCH_CAP = {
    "gpqa": "reasoning",
    "hle": "reasoning",
    "gsm8k": "math",
    "math500": "math",
    "ifeval": "IF",
    "ifbench": "IF",
    "bfcl": "agentic",
    "tau": "agentic",
}


class Clf(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = AutoModel.from_pretrained(
            MODEL, cache_dir=CACHE, dtype=torch.float32, use_kernels=False
        )
        self.head = nn.Linear(self.body.config.hidden_size, len(TEACHERS))

    def forward(self, ids, mask):
        h = self.body(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.head((h * m).sum(1) / m.sum(1))


def batches(rows, tok, bs, maxlen, shuffle):
    idx = list(range(len(rows)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [rows[j] for j in idx[i : i + bs]]
        enc = tok(
            [r["_x"] for r in chunk],
            truncation=True,
            max_length=maxlen,
            padding=True,
            return_tensors="pt",
        )
        yield chunk, enc["input_ids"].cuda(), enc["attention_mask"].cuda()


def predict(model, rows, tok, bs, maxlen):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for chunk, ids, mask in batches(rows, tok, bs, maxlen, False):
            out.append(torch.log_softmax(model(ids, mask).float(), -1).cpu())
    model.train()
    return torch.cat(out)


def student_rows():
    pre = Path(__file__).parent / "students_text.jsonl"
    if pre.exists():  # written by extract_students.py (parallel)
        return [json.loads(l) for l in open(pre)]
    rows = []
    for d in ("results", "results_extra"):
        for f in sorted(glob.glob(str(STUDENTS / d / "*.jsonl"))):
            if f.endswith(".smoke.jsonl"):
                continue
            sid = Path(f).stem
            for line in open(f):
                r = json.loads(line)
                think, ans = split_student(r["text"])
                text = think or (think + "\n" + ans).strip()
                if text:
                    rows.append(
                        dict(
                            sid=sid,
                            cap=BENCH_CAP[r["benchmark"]],
                            bench=r["benchmark"],
                            id=str(r["id"]),
                            temp=r["temperature"],
                            src=d,
                            _x=text[:3000],
                            _a=ans[:3000],
                        )
                    )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--field",
        default="text",
        help="teach.jsonl field to train on: text (reasoning or answer) | answer",
    )
    ap.add_argument("--tag", default="think")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=512)
    args = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    here = Path(__file__).parent
    rows = [json.loads(l) for l in open(here / "teach.jsonl")]
    for r in rows:
        r["_x"] = r[args.field]
        r["_y"] = TEACHERS.index(r["label"])
    rows = [r for r in rows if r["_x"]]
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    print(f"train {len(train)} val {len(val)}", flush=True)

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
    lossf = nn.CrossEntropyLoss()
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
            if step % 50 == 0:
                print(
                    f"step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s",
                    flush=True,
                )
            if step >= steps:
                break
    P = predict(model, val, tok, 32, args.maxlen)
    acc = (P.argmax(-1) == torch.tensor([r["_y"] for r in val])).float().mean().item()
    print(f"VAL teacher-ID accuracy {acc:.3f}", flush=True)

    srows = student_rows()
    if args.field == "answer":
        for r in srows:
            r["_x"] = r["_a"]
        srows = [r for r in srows if r["_x"]]
    print(f"scoring {len(srows)} student records", flush=True)
    P = predict(model, srows, tok, 32, args.maxlen)
    with open(here / f"preds_{args.tag}.jsonl", "w") as f:
        for r, p in zip(srows, P.tolist()):
            f.write(
                json.dumps(
                    {k: r[k] for k in ("sid", "cap", "bench", "id", "temp", "src")}
                    | {"logp": dict(zip(TEACHERS, p))}
                )
                + "\n"
            )
    print(f"DONE val_acc={acc:.3f} total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
