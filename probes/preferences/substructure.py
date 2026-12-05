"""Centred (student-mean removed) similarity of preference+opinion shifts;
average-linkage dendrogram order and tests of candidate sub-splits.
python probes/preferences/substructure.py"""
import json, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import items, analyze as A
R = HERE.parent.parent / "results/preferences"
its = items.build(); data = A.load(R / "battery"); feats = A.features(data, its)
order = sorted(A.STUDENTS, key=lambda m: (A.FAM[m], A.GRP[m], m))
tag = lambda m: f"{m} {A.FAM[m]} {A.GRP[m]:4s}"
SETS = {"pref+opinion": ("pref", "opinion"), "pref": ("pref",), "opinion": ("opinion",), "id/nature(yes/no)": ("id/nature",)}
SUB = {  # candidate sub-splits found from OTHER probes (thinking-on behaviour / name prob)
 "mav: '## Step' {038c,a398,b38a,c65c} vs direct {378b,9870,3ebc,5ca8,d0f2}": (["038c3edb", "a39835e0", "b38a459a", "c65c6abf"], ["378bfb1c", "9870ba1a", "3ebcc2a7", "5ca812ab", "d0f25bd6"]),
 "A-ergo: {536a,5ba3,c7d3} vs {7d6c,81ae,9c77}": (["536a635e", "5ba3ff6b", "c7d39256"], ["7d6c3686", "81ae97f2", "9c7723b2"]),
 "B-ergo: {fa70} vs {db5b,e124,fcc7}": (["fa705e29"], ["db5bb7db", "e1242b3c", "fcc75b6a"]),
}
for name, pre in SETS.items():
    ids = [it["id"] for it in its if it["group"].startswith(pre)]
    X = A.matrix(feats, order, ids); Xc = X - X.mean(0)
    C = np.corrcoef(Xc)
    print(f"\n=== {name}: {len(ids)} items, dim {X.shape[1]}; common shift norm {np.linalg.norm(X.mean(0)):.1f}, mean residual norm {np.linalg.norm(Xc,axis=1).mean():.1f}")
    if name == "pref+opinion":
        for i, m in enumerate(order):
            o = [j for j in np.argsort(-C[i]) if j != i][:3]
            print(" ", tag(m), "|", ", ".join(f"{order[j]}({A.FAM[order[j]]}{A.GRP[order[j]][0]} {C[i,j]:+.2f})" for j in o))
        np.save(R / "pref_opinion_corr_centred.npy", C); json.dump(order, open(R / "pref_opinion_corr_order.json", "w"))
    for sname, (g1, g2) in SUB.items():
        ms = g1 + g2
        if min(len(g1), len(g2)) < 2: continue
        Xs = A.matrix(feats, ms, ids)
        lab = ["x"] * len(g1) + ["y"] * len(g2)
        f, r2, p = A.permanova(Xs, lab, strata=[A.FAM[m] for m in ms], n_perm=3000)
        print(f"  sub-split {sname}: R2={r2:.2f} p(perm within family)={p:.4f}  (n={len(ms)})")
