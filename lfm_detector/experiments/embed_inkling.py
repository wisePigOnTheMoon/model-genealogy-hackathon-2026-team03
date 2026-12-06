"""Frozen Inkling-2-Mini embeddings (mean-pooled hidden states at several depths) for teacher + student texts.

    CUDA_VISIBLE_DEVICES=3 ~/kevin/vllm-tf525/bin/python embed_inkling.py --shard 0 --nshards 4 [--limit 64]

Rows: teach.jsonl ('text') then students_text.jsonl ('_x'), in that order; shard k takes rows k::nshards.
Writes emb_<k>.npy (float16, rows x layers x hidden) and emb_<k>_idx.npy (row indices).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "thinkingmachines/Inkling-2-Mini"
CACHE = "/home/team03/hf-cache"
HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=384)
    args = ap.parse_args()
    texts = [json.loads(l)["text"] for l in open(HERE / "teach.jsonl")]
    texts += [json.loads(l)["_x"] for l in open(HERE / "students_text.jsonl")]
    idx = list(range(args.shard, len(texts), args.nshards))
    if args.limit:
        idx = idx[: args.limit]
    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=CACHE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, cache_dir=CACHE, dtype=torch.bfloat16, use_kernels=False
        )
        .cuda()
        .eval()
    )
    layers = None
    out = []
    t0 = time.time()
    order = sorted(
        idx, key=lambda i: len(texts[i])
    )  # length-sorted batches: less padding
    with torch.no_grad():
        for b in range(0, len(order), args.bs):
            ids = order[b : b + args.bs]
            enc = tok(
                [texts[i] or " " for i in ids],
                truncation=True,
                max_length=args.maxlen,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            hs = model(**enc, output_hidden_states=True).hidden_states
            if layers is None:
                n = len(hs) - 1
                layers = sorted({n // 4, n // 2, 3 * n // 4, n})
                print("hidden states", len(hs), "using layers", layers, flush=True)
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = torch.stack(
                [(hs[l].float() * m).sum(1) / m.sum(1) for l in layers], 1
            )
            out.append(pooled.half().cpu().numpy())
            if (b // args.bs) % 50 == 0:
                print(
                    f"{b + len(ids)}/{len(order)} {time.time() - t0:.0f}s", flush=True
                )
    np.save(HERE / f"emb_{args.shard}.npy", np.concatenate(out))
    np.save(HERE / f"emb_{args.shard}_idx.npy", np.array(order))
    print(f"DONE {len(order)} rows {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
