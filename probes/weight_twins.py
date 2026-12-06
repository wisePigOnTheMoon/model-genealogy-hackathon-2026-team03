"""Pairwise weight distance between students of the same architecture.

For a few large tensors, prints ||Wa - Wb|| / ||Wa|| for every pair. Students
that descend from the same checkpoint with nearly the same training show up as
pairs far closer than the rest.

    python probes/weight_twins.py
"""
import collections, glob, json, os, sys
import torch
from safetensors import safe_open

HUB = "/var/cache/genealogy-hackathon/hub"
PUBLIC = {"f1321ca9", "fc7a68f0", "d3b3835d", "1332faaf", "d0f25bd6", "378bfb1c", "5ea7dcfd", "397bf05a", "fe289b95"}


def snapshot(d):
    return max(glob.glob(d + "/snapshots/*"), key=os.path.getmtime)


def main():
    groups = collections.defaultdict(list)
    for d in sorted(glob.glob(f"{HUB}/models--henryac--*")):
        snap = snapshot(d)
        idx = snap + "/model.safetensors.index.json"
        if not os.path.exists(idx):
            continue
        wm = json.load(open(idx))["weight_map"]
        names = sorted(k for k in wm if k.endswith("self_attn.q_proj.weight") or k.endswith("mlp.down_proj.weight"))
        sig = (len([k for k in wm if "vision" not in k and "audio" not in k and k.endswith("q_proj.weight")]),)
        groups[sig].append((d.split("--")[2][:8], snap, wm))
    out = {}
    for sig, members in groups.items():
        if len(members) < 2:
            continue
        # pick two tensors present in all members (match by suffix so multimodal packaging still lines up)
        def find(wm, suffix):
            c = [k for k in wm if k.endswith(suffix) and "vision" not in k and "audio" not in k]
            return c[0] if c else None
        n_layers = sig[0]
        suffixes = [f"layers.{n_layers // 4}.self_attn.q_proj.weight", f"layers.{(2 * n_layers) // 3}.self_attn.q_proj.weight"]
        W = {}
        for sid, snap, wm in members:
            ts = []
            for suf in suffixes:
                k = find(wm, suf)
                with safe_open(os.path.join(snap, wm[k]), "pt") as f:
                    ts.append(f.get_tensor(k).float().flatten())
            W[sid] = torch.cat(ts).cuda()
        ids = sorted(W)
        print(f"\n== {n_layers}-layer architecture, {len(ids)} students; relative distance x1000 (* = public)")
        print(" " * 10 + " ".join(f"{i[:6]:>6}" for i in ids))
        dist = {}
        for a in ids:
            row = []
            for b in ids:
                dv = ((W[a] - W[b]).norm() / W[a].norm()).item() * 1000
                dist[(a, b)] = dv
                row.append(f"{dv:6.2f}")
            print(f"{a + ('*' if a in PUBLIC else ' '):10}" + " ".join(row))
        print("nearest neighbour of each student:")
        for a in ids:
            others = sorted((dist[(a, b)], b) for b in ids if b != a)
            (d1, b1), (d2, b2) = others[0], others[1]
            print(f"   {a}{'*' if a in PUBLIC else ' '} -> {b1}{'*' if b1 in PUBLIC else ' '} at {d1:.2f}   (next: {b2} at {d2:.2f})")
        out[str(n_layers)] = {f"{a}|{b}": round(v, 4) for (a, b), v in dist.items()}
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "results/weight_distance.json"), "w"))


main()
