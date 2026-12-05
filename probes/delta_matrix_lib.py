"""Shared loading helpers for the weight-update comparisons."""

import glob
import json
import re

from safetensors import safe_open

CACHE = "/home/team03/hf-cache"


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


def setup(arch, base):
    ids = []
    for d in sorted(glob.glob(f"{CACHE}/models--henryac--*/snapshots/*/")):
        try:
            cfg = json.load(open(d + "config.json"))
        except Exception:
            continue
        if cfg.get("model_type") == arch:
            ids.append(d.split("--")[2][:8])
    sidx = {i: index(snap(i)) for i in ids}
    bidx = index(snap(base))
    common = set.intersection(set(bidx), *[set(v) for v in sidx.values()])
    layers = sorted({int(m.group(1)) for k in common if (m := re.search(r"layers\.(\d+)\.self_attn\.q_proj\.weight$", k))})
    pick = [layers[len(layers) * q // 8] for q in (2, 4, 6, 7)]
    tensors = [k for k in sorted(common) if any(k.endswith(f"layers.{l}.self_attn.{m}.weight") for l in pick for m in ("q_proj", "o_proj"))]
    return ids, sidx, bidx, tensors
