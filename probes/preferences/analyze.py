"""Analyse the battery: do student-minus-base shifts on subtle-trait items
cluster by the known groupings? PERMANOVA-style permutation tests, leave-one-out
nearest-centroid accuracy, and split-half (odd/even item) stability.

    python probes/preferences/analyze.py [--dir results/preferences/battery]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import importlib  # noqa: E402

BASE = "1332faaf"
FAM_A = "038c3edb a39835e0 378bfb1c 9870ba1a c6777ca8 536a635e 5ba3ff6b c7d39256 7d6c3686 81ae97f2 9c7723b2".split()
FAM_B = "3ebcc2a7 5ca812ab d0f25bd6 b38a459a c65c6abf 7bb2dbb1 fa705e29 db5bb7db e1242b3c fcc75b6a".split()
MAV = "038c3edb a39835e0 378bfb1c 9870ba1a 3ebcc2a7 5ca812ab d0f25bd6 b38a459a c65c6abf".split()
ERGO = "536a635e 5ba3ff6b c7d39256 7d6c3686 81ae97f2 9c7723b2 fa705e29 db5bb7db e1242b3c fcc75b6a".split()
STUDENTS = FAM_A + FAM_B
FAM = {s: ("A" if s in FAM_A else "B") for s in STUDENTS}
GRP = {s: ("mav" if s in MAV else "ergo" if s in ERGO else "none") for s in STUDENTS}
RNG = np.random.default_rng(0)


def load(d):
    out = {}
    for p in sorted(Path(d).glob("*.json")):
        out[p.stem] = json.loads(p.read_text())
    return out


def features(data, items, base=BASE):
    """Return {model: {item_id: vector}}: within-candidate-set log-softmax, or
    log-probs on the base model's top-40 next tokens (floored)."""
    feats = {m: {} for m in data}
    for it in items:
        i = it["id"]
        if it["cands"] is None:
            b = data[base]["results"][i]
            toks = b["top_ids"][:40]
            for m in data:
                r = data[m]["results"][i]
                d = dict(zip(r["top_ids"], r["top_lp"]))
                floor = r["top_lp"][-1]
                feats[m][i] = np.array([d.get(t, floor) for t in toks])
        else:
            for m in data:
                lp = np.array(data[m]["results"][i]["lp"])
                feats[m][i] = lp - np.logaddexp.reduce(lp)
    return feats


def matrix(feats, models, ids, base=BASE):
    return np.stack([np.concatenate([feats[m][i] - feats[base][i] for i in ids]) for m in models])


def pseudo_f(D2, labels):
    """PERMANOVA pseudo-F from a squared-distance matrix."""
    n = len(labels)
    sst = D2[np.triu_indices(n, 1)].sum() / n
    ssw = 0.0
    groups = sorted(set(labels))
    for g in groups:
        idx = np.where(labels == g)[0]
        if len(idx) > 1:
            sub = D2[np.ix_(idx, idx)]
            ssw += sub[np.triu_indices(len(idx), 1)].sum() / len(idx)
    a = len(groups)
    return ((sst - ssw) / (a - 1)) / (ssw / (n - a)), 1 - ssw / sst


def permanova(X, labels, strata=None, n_perm=5000):
    labels = np.array(labels)
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    f, r2 = pseudo_f(D2, labels)
    cnt = 0
    for _ in range(n_perm):
        if strata is None:
            p = RNG.permutation(labels)
        else:
            p = labels.copy()
            for s in set(strata):
                idx = np.where(np.array(strata) == s)[0]
                p[idx] = RNG.permutation(labels[idx])
        cnt += pseudo_f(D2, p)[0] >= f - 1e-12
    return f, r2, (cnt + 1) / (n_perm + 1)


def loo_acc(X, labels):
    labels = np.array(labels)
    ok = 0
    for i in range(len(labels)):
        best, bd = None, np.inf
        for g in sorted(set(labels)):
            idx = [j for j in range(len(labels)) if labels[j] == g and j != i]
            d = np.linalg.norm(X[i] - X[idx].mean(0))
            if d < bd:
                best, bd = g, d
        ok += best == labels[i]
    return ok / len(labels)


def split_half(feats, models, ids, labels, a, b):
    """Correlation between group-mean difference vectors (a minus b) computed on
    two disjoint halves of the STUDENTS (random splits): is the direction a
    property of the group, not of single students?"""
    X = matrix(feats, models, ids)
    labels = np.array(labels)
    ia, ib = np.where(labels == a)[0], np.where(labels == b)[0]
    rs = []
    for _ in range(200):
        pa, pb = RNG.permutation(ia), RNG.permutation(ib)
        d1 = X[pa[: len(pa) // 2]].mean(0) - X[pb[: len(pb) // 2]].mean(0)
        d2 = X[pa[len(pa) // 2:]].mean(0) - X[pb[len(pb) // 2:]].mean(0)
        rs.append(np.corrcoef(d1, d2)[0, 1])
    return float(np.mean(rs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results/preferences/battery"))
    ap.add_argument("--perm", type=int, default=5000)
    ap.add_argument("--items", default="items")
    args = ap.parse_args()
    data = load(args.dir)
    items = importlib.import_module(args.items).build()
    models = [s for s in STUDENTS if s in data]
    print("students loaded:", len(models))
    feats = features(data, items)
    fam = [FAM[m] for m in models]
    grp = [GRP[m] for m in models]
    mg = [m for m in models if GRP[m] != "none"]

    groups = {}
    for it in items:
        groups.setdefault(it["group"], []).append(it["id"])
        groups.setdefault(it["group"].split("/")[0] + "/*", []).append(it["id"])
    groups["ALL"] = [it["id"] for it in items]
    groups = {k: v for k, v in groups.items() if not (k.endswith("/*") and k[:-2] in groups)}

    print(f"{'group':18s} {'n':>4s} {'dim':>5s} | {'|shift|':>7s} {'btw-sd':>6s} | "
          f"{'famR2':>6s} {'p':>6s} {'loo':>5s} {'stab':>5s} | {'m/e R2':>6s} {'p(strat)':>8s} {'loo':>5s} {'stab':>5s}")
    summary = {}
    for g, ids in sorted(groups.items()):
        X = matrix(feats, models, ids)
        shift = np.abs(X).mean()          # mean |student - base| in nats
        sd = X.std(0).mean()              # between-student sd of the shift
        f1, r1, p1 = permanova(X, fam, n_perm=args.perm)
        a1 = loo_acc(X, fam)
        s1 = split_half(feats, models, ids, fam, "A", "B")
        Xm = matrix(feats, mg, ids)
        gl = [GRP[m] for m in mg]
        f2, r2, p2 = permanova(Xm, gl, strata=[FAM[m] for m in mg], n_perm=args.perm)
        a2 = loo_acc(Xm, gl)
        s2 = split_half(feats, mg, ids, gl, "mav", "ergo")
        print(f"{g:18s} {len(ids):4d} {X.shape[1]:5d} | {shift:7.3f} {sd:6.3f} | {r1:6.3f} {p1:6.4f} {a1:5.2f} {s1:5.2f} | {r2:6.3f} {p2:8.4f} {a2:5.2f} {s2:5.2f}")
        summary[g] = dict(n_items=len(ids), dim=int(X.shape[1]), mean_abs_shift=float(shift), between_sd=float(sd),
                          family=dict(R2=r1, p=p1, loo=a1, stab=s1), mav_ergo=dict(R2=r2, p=p2, loo=a2, stab=s2))
    Path(args.dir).parent.joinpath("summary_" + Path(args.dir).name + ".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
