"""Additivity test: do two-teacher shadows decompose into single-teacher rows?

    cd probes && python shadow_mixture_report.py

For every results/shadow/<a>+<b>.jsonl, decomposes its held-out loss-drop row
onto the eight single-teacher rows (non-negative least squares) and reports
whether the two largest weights are the true pair.
"""

import glob
import json
from collections import defaultdict

import numpy as np

import shadow_report as R

T = R.TEACHERS


def row(name: str, epoch: int = 4) -> np.ndarray:
    rows = [json.loads(line) for line in open(R.HERE / f"results/shadow/{name}.jsonl")]
    at = {e: {(r["teacher"], r["id"]): r for r in rows if r["epoch"] == e} for e in (0, epoch)}
    by = defaultdict(list)
    for k, r0 in at[0].items():
        if r0["n"] >= 20:
            by[k[0]].append((r0["nll"] - at[epoch][k]["nll"]) / r0["n"])
    return np.array([np.mean(by[t]) for t in T])


def main() -> None:
    M = R.shadow_matrix(4)
    S = R.signature(M)
    col = M.mean(0)
    mixes = sorted(p.split("/")[-1][:-6] for p in glob.glob(str(R.HERE / "results/shadow/*+*.jsonl")))
    print(" " * 18 + " ".join(f"{t[:6]:>7}" for t in T) + "   resid  top2=pair  cos(sig, sigA+sigB)")
    hits = 0
    for name in mixes:
        a, b = name.split("+")
        m = row(name)
        w = R.nnls(M.T, m)
        res = np.linalg.norm(M.T @ w - m) / np.linalg.norm(m)
        ok = {T[i] for i in np.argsort(-w)[:2]} == {a, b}
        hits += ok
        s = (m - col) - (m - col).mean()
        pred = S[T.index(a)] + S[T.index(b)]
        cos = float(s @ pred / np.linalg.norm(s) / np.linalg.norm(pred))
        print(f"{name:18}" + " ".join(f"{v * 100:6.0f}{'*' if t in (a, b) else ' '}" for v, t in zip(w, T))
              + f"   {res:.2f}   {'yes' if ok else 'no':8}  {cos:.2f}")
    print(f"top-2 weights are exactly the true pair: {hits}/{len(mixes)}")


if __name__ == "__main__":
    main()
