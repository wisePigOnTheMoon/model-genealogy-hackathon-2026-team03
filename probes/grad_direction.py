"""Which teacher x capability text does a student's extra training (student minus hub) point along?

    HF_HUB_CACHE=/home/team03/hf-cache CUDA_VISIBLE_DEVICES=4 \
        python probes/grad_direction.py <hub-id> <child-id> [<child-id> ...] [--n 16]

At the hub's weights, take the gradient of the per-token loss on each teacher's text for each
capability (32 cells, --n training texts each, from capability_teachers_v2.jsonl). Fine-tuning on
that text moves the weights along minus the gradient, so the cosine between minus the gradient and
a child's increment (child weights minus hub weights) says which cell the increment was trained on.
Uses the eight tensors of the delta matrices (q_proj and o_proj at four depths); reports the mean of
the per-tensor cosines, raw and "centred" (the mean gradient over all cells removed first, which
takes out the direction every text shares).

Writes results/grad/<hub>.json: {cells, children, raw[child][cell], centred[child][cell]}.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, "/home/team03/model-genealogy/src")
sys.path.insert(0, str(HERE))

from chat_formats import layout  # noqa: E402
from delta_matrix_lib import get, index, snap  # noqa: E402
from genealogy.models import STUDENT_MODELS  # noqa: E402

T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
C = ["reasoning", "math", "IF", "agentic"]
LAYERS, MODS = (12, 24, 36, 42), ("q_proj", "o_proj")
MAX_TOKENS = 1536


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hub")
    ap.add_argument("children", nargs="+")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = ap.parse_args()
    random.seed(0)

    full = next(k for k in STUDENT_MODELS if k.split("/")[1].startswith(args.hub))
    student = STUDENT_MODELS[full]
    tok = AutoTokenizer.from_pretrained(student.repo_id, revision=student.revision)
    kwargs = dict(revision=student.revision, dtype="auto", device_map={"": 0}, use_kernels=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(student.repo_id, **kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(student.repo_id, **kwargs)
    model.eval()
    model.requires_grad_(False)
    params = {}
    for name, p in model.named_parameters():
        key = name.split("language_model.")[-1]
        if any(key.endswith(f"layers.{l}.self_attn.{m}.weight") for l in LAYERS for m in MODS):
            p.requires_grad_(True)
            params[key if key.startswith("model.") else "model." + key] = p
    names = sorted(params)
    assert len(names) == len(LAYERS) * len(MODS), names
    print("tensors:", names, flush=True)

    # Increments of each child over the hub, on the same tensors.
    hub_idx = index(snap(args.hub))
    inc = {}
    for child in args.children:
        cidx = index(snap(child))
        inc[child] = [(get(cidx, k) - get(hub_idx, k)).cuda() for k in names]
    print("increments loaded for", list(inc), flush=True)

    rows = [json.loads(line) for line in (HERE / "results/capability_teachers_v2.jsonl").open()]
    rows = [r for r in rows if r["split"] == "train" and (r["reasoning"] + r["reply"]).strip()]
    cells = [(t, c) for t in T for c in C]
    grads = {}
    for t, c in cells:
        pool = [r for r in rows if r["teacher"] == t and r["capability"] == c]
        acc = [torch.zeros(params[k].numel(), device="cuda", dtype=torch.float32) for k in names]
        used = 0
        for r in random.sample(pool, min(args.n, len(pool))):
            seq, start, _, _ = layout(tok, r)
            seq = seq[: args.max_tokens]
            if len(seq) - start < 8:
                continue
            x = torch.tensor([seq], device="cuda")
            logits = model(input_ids=x).logits[0, start - 1 : -1].float()
            loss = torch.nn.functional.cross_entropy(logits, x[0, start:])
            gs = torch.autograd.grad(loss, [params[k] for k in names])
            for a, g in zip(acc, gs):
                a += g.float().flatten()
            used += 1
        grads[(t, c)] = [(a / max(used, 1)).half().cpu() for a in acc]
        print(f"{t}@{c}: {used} texts", flush=True)

    mean = [torch.stack([grads[cell][i].float() for cell in cells]).mean(0).cuda() for i in range(len(names))]
    cos = torch.nn.functional.cosine_similarity
    out = {"hub": args.hub, "cells": [f"{t}@{c}" for t, c in cells], "children": list(inc), "raw": {}, "centred": {}}
    for child, parts in inc.items():
        raw, cen = [], []
        for cell in cells:
            g = [grads[cell][i].float().cuda() for i in range(len(names))]
            raw.append(float(sum(cos(parts[i], -g[i], dim=0) for i in range(len(names))) / len(names)))
            cen.append(float(sum(cos(parts[i], -(g[i] - mean[i]), dim=0) for i in range(len(names))) / len(names)))
        out["raw"][child], out["centred"][child] = raw, cen
    dest = HERE.parent / "results/grad"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{args.hub}{args.tag}.json").write_text(json.dumps(out))
    print("done", flush=True)


if __name__ == "__main__":
    main()
