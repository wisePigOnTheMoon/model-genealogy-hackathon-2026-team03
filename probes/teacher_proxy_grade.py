"""Grade the teacher-proxy scores (teacher_proxy.py) against the public answer keys, per capability."""
import glob, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import method_scorecard as m

T, CAPS = m.T, m.CAPS
CAP = {"gsm8k": "math", "math500": "math", "gpqa": "reasoning", "hle": "reasoning", "ifeval": "IF", "ifbench": "IF", "bfcl": "agentic", "tau": "agentic"}
G = {}
for f in glob.glob(str(Path(__file__).parent.parent / "results/teacher_proxy/*.t0.0.jsonl")):
    by = defaultdict(list)
    for line in open(f):
        r = json.loads(line)
        by[CAP[r["benchmark"]]].append([r["base"] - r[t] for t in T])
    G[Path(f).name[:8]] = np.array([np.mean(by[c], axis=0) if by[c] else np.full(8, np.nan) for c in CAPS])
print(len(G), "students scored")
BASES = ["1332faaf", "f1321ca9"]
ctrl = np.nanmean([G[b] for b in BASES if b in G], axis=0)
allmean = np.nanmean(list(G.values()), axis=0)
np.set_printoptions(precision=3, suppress=True, linewidth=200)
variants = {"raw": lambda a: a, "minus untrained": lambda a: a - ctrl, "minus all-student mean": lambda a: a - allmean,
            "row-centred, minus untrained": lambda a: (a - ctrl) - np.nanmean(a - ctrl, axis=1, keepdims=True),
            "row+teacher centred": lambda a: (a - allmean) - np.nanmean(a - allmean, axis=1, keepdims=True)}
for name, fn in variants.items():
    sc, lab, per = [], [], []
    for s, key in m.KEYS.items():
        if s not in G: continue
        A = fn(G[s]); ss, ll = [], []
        for j, c in enumerate(CAPS):
            for i, t in enumerate(T):
                if not np.isnan(A[j, i]): ss.append(A[j, i]); ll.append(t in key[c])
        sc += ss; lab += ll; per.append((s, m.auc(ss, ll)))
    print(f"{name:24s} pooled AUC {m.auc(sc, lab):.3f} | " + " ".join(f"{s}={a:.2f}" for s, a in per))
if "-v" in sys.argv:
    for s, key in m.KEYS.items():
        if s not in G: continue
        A = G[s] - ctrl
        print("\n", s)
        for j, c in enumerate(CAPS):
            print(f"  {c:9s} true={sorted(key[c])!s:28s}", " ".join(f"{t}={A[j,i]:+.3f}" for i, t in enumerate(T)))
