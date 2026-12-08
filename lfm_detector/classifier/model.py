"""LFM3-1.7B teacher classifier: backbone, mean pooling, linear head, training loop."""

import math
import random
import time

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from lfm_detector.common import TEACHERS

MODEL = "LiquidAI/LFM3-1.7B"
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"


class Clf(nn.Module):
    """Mean-pooled last hidden state -> one logit per teacher."""

    def __init__(self):
        super().__init__()
        self.body = AutoModel.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float32, use_kernels=False
        )
        self.head = nn.Linear(self.body.config.hidden_size, len(TEACHERS))

    def forward(self, ids, mask):
        h = self.body(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.head((h * m).sum(1) / m.sum(1))


def tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def batches(rows, tok, bs, maxlen, shuffle):
    """(rows, input_ids, attention_mask) over rows[i]['_x'], on the GPU."""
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


def fit(model, train, tok, lossf, *, epochs, lr, bs, maxlen, log_every=100):
    """Full fine-tune of rows with '_x' and '_y'.

    AdamW (backbone lr, head 1e-3, weight decay 0.01), 30-step warm-up then linear
    decay, bf16 autocast over fp32 weights, gradient clipping at 1.0."""
    model.body.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(
        [
            {"params": model.body.parameters(), "lr": lr},
            {"params": model.head.parameters(), "lr": 1e-3},
        ],
        weight_decay=0.01,
    )
    steps = math.ceil(len(train) / bs * epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 30) * max(0.0, 1 - s / steps)
    )
    step, t0 = 0, time.time()
    model.train()
    while step < steps:
        for chunk, ids, mask in batches(train, tok, bs, maxlen, True):
            y = torch.tensor([r["_y"] for r in chunk]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(ids, mask).float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                elapsed = time.time() - t0
                print(
                    f"step {step}/{steps} loss {loss.item():.3f} {elapsed:.0f}s",
                    flush=True,
                )
            if step >= steps:
                break


@torch.no_grad()
def predict(model, rows, tok, maxlen, bs=32):
    """Raw logits, one row per input row."""
    model.eval()
    out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _, ids, mask in batches(rows, tok, bs, maxlen, False):
            out.append(model(ids, mask).float().cpu())
    model.train()
    return torch.cat(out) if out else torch.empty(0, len(TEACHERS))
