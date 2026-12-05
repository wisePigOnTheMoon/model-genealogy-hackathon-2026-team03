"""Paired likelihood-shift detector with standard errors, checked against public labels.

For student s, teacher t, prompt p:  shift = (NLL_base - NLL_s) / tokens on t's
response to p. The reference is the median student of the same architecture on
the same (teacher, prompt), so each prompt gives one paired difference. Variant
"row" also removes the student's median across teachers on that prompt, which
takes out "this student was trained on this capability at all".

    python probes/llshift_detect.py
"""

import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CACHE = "/home/team03/hf-cache"
BASES = {"gemma4_unified_text": "1332faaf", "gemma4_text": "f1321ca9"}
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]


def load(path):
    return {(r["teacher"], r["id"]): r for r in map(json.loads, open(path))}


def arch(sid):
    return json.load(open(glob.glob(f"{CACHE}/models--henryac--{sid}*/snapshots/*/config.json")[0]))["model_type"]


def truth(sid):
    hits = glob.glob(f"{CACHE}/models--henryac--{sid}*/snapshots/*/answer_key.json")
    return json.load(open(hits[0]))["token_ground_truth"] if hits else None


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def tables():
    files = {Path(p).stem[:8]: p for p in glob.glob(str(HERE / "results/llshift/*.jsonl"))}
    groups = defaultdict(list)
    for sid in files:
        if sid not in BASES.values():
            groups[arch(sid)].append(sid)
    out = {}
    for a, sids in groups.items():
        sids = sorted(sids)
        base = load(files[BASES[a]])
        pids = sorted({k[1] for k in base})
        cap_of = {k[1]: r["capability"] for k, r in base.items()}
        X = np.full((len(sids), len(TEACHERS), len(pids)), np.nan)
        for i, sid in enumerate(sids):
            rows = load(files[sid])
            for t, teacher in enumerate(TEACHERS):
                for p, pid in enumerate(pids):
                    r, b = rows[(teacher, pid)], base[(teacher, pid)]
                    n = r["reason_n"] + r["reply_n"]
                    if n >= 20:
                        X[i, t, p] = (b["reason_nll"] + b["reply_nll"] - r["reason_nll"] - r["reply_nll"]) / n
        out[a] = (sids, pids, cap_of, X)
    return out


def stats(X, row):
    D = X - np.nanmedian(X, axis=0, keepdims=True)  # against the median student
    if row:
        D = D - np.nanmedian(D, axis=1, keepdims=True)  # against the student's own median teacher
    return D


def main():
    for variant in ("col", "row"):
        pos_cell, neg_cell, pos_t, neg_t = [], [], [], []
        print(f"\n######## variant: {variant} ########")
        for a, (sids, pids, cap_of, X) in tables().items():
            D = stats(X, variant == "row")
            caps = np.array([cap_of[p] for p in pids])
            for i, sid in enumerate(sids):
                key = truth(sid)
                if not key:
                    continue
                print(f"\n{a} {sid}   z-score (mean / standard error over prompts); * marks a true teacher")
                for cap in CAPS + ["ALL"]:
                    m = np.ones(len(pids), bool) if cap == "ALL" else caps == cap
                    cells = []
                    for t, teacher in enumerate(TEACHERS):
                        d = D[i, t, m]
                        d = d[~np.isnan(d)]
                        z = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
                        if cap == "ALL":
                            true = any(key[c].get(teacher, 0) > 0 for c in CAPS)
                            (pos_t if true else neg_t).append(z)
                        else:
                            true = key[cap].get(teacher, 0) > 0
                            (pos_cell if true else neg_cell).append(z)
                        cells.append(f"{teacher[:6]}{'*' if true else ' '}{z:+6.1f}")
                    print(f"  {cap:9} " + " ".join(cells))
        print(f"\n[{variant}] AUC per capability cell: {auc(pos_cell, neg_cell):.3f}  ({len(pos_cell)} positive, {len(neg_cell)} negative cells)")
        print(f"[{variant}] AUC teacher present anywhere: {auc(pos_t, neg_t):.3f}  ({len(pos_t)} positive, {len(neg_t)} negative)")


if __name__ == "__main__":
    main()
