"""Pairwise similarity of student update directions (student minus base weights).

    python probes/delta_matrix.py <model_type> <base-prefix>

Uses q_proj and o_proj at four depths. Each tensor's delta is divided by the
base tensor's norm, then the tensors are concatenated into one update vector
per student. Writes results/plots/delta_matrix_<model_type>.json with
  cosine[i][j] = <d_i, d_j> / (|d_i| |d_j|)          direction only
  gram[i][j]   = <d_i, d_j> / n_tensors              direction and size
so gram[i][i] is the student's mean squared relative delta norm.
"""

import glob
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open

CACHE = "/home/team03/hf-cache"
ARCH, BASE = sys.argv[1], sys.argv[2]
ROOT = Path(__file__).parent.parent


def snap(p):
    return glob.glob(f"{CACHE}/models--henryac--{p}*/snapshots/*/")[0]


def index(d):
    out = {}
    for f in sorted(glob.glob(d + "*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                out[k.replace("language_model.", "")] = (f, k)
    return out


def get(idx, k):
    f, kk = idx[k]
    with safe_open(f, "pt") as h:
        return h.get_tensor(kk).float().flatten()


def key(sid):
    hit = glob.glob(snap(sid) + "answer_key.json")
    if not hit:
        return None
    t = json.load(open(hit[0]))["token_ground_truth"]
    return {c: {k: v for k, v in t[c].items() if v} for c in t}


ids = []
for d in sorted(glob.glob(f"{CACHE}/models--henryac--*/snapshots/*/")):
    try:
        cfg = json.load(open(d + "config.json"))
    except Exception:
        continue
    if cfg.get("model_type") == ARCH:
        ids.append(d.split("--")[2][:8])
sidx = {i: index(snap(i)) for i in ids}
bidx = index(snap(BASE))
common = set.intersection(set(bidx), *[set(v) for v in sidx.values()])
layers = sorted({int(m.group(1)) for k in common if (m := re.search(r"layers\.(\d+)\.self_attn\.q_proj\.weight$", k))})
pick = [layers[len(layers) * q // 8] for q in (2, 4, 6, 7)]
tensors = [k for k in sorted(common) if any(k.endswith(f"layers.{l}.self_attn.{m}.weight") for l in pick for m in ("q_proj", "o_proj"))]
n = len(ids)
gram = torch.zeros(n, n, dtype=torch.float64)
for t in tensors:
    b = get(bidx, t)
    D = (torch.stack([get(sidx[i], t) for i in ids]) - b) / b.norm()
    gram += (D @ D.T).double()
    del D
gram /= len(tensors)
norm = gram.diag().sqrt()
cosine = gram / (norm[:, None] * norm[None, :])
out = {"arch": ARCH, "base": BASE, "tensors": tensors, "ids": ids, "keys": {i: key(i) for i in ids},
       "cosine": cosine.tolist(), "gram": gram.tolist(), "rel_norm": norm.tolist()}
(ROOT / "results/plots").mkdir(parents=True, exist_ok=True)
(ROOT / f"results/plots/delta_matrix_{ARCH}.json").write_text(json.dumps(out))
print(ARCH, n, "students,", len(tensors), "tensors, layers", pick)
