"""Cohort-controlled likelihood excess for the Gemma 12B students.

Every distilled student predicts every teacher's text better than the base, so
the raw shift is not teacher-specific. Here each (capability, teacher, part)
shift is compared with the students least shifted on it: the reference is the
mean of the 6 smallest improvements in the cohort, taken as "not trained on
this teacher". excess < 0 means more improvement than that reference.

    python probes/analyze_nll2.py
"""
import glob, json, os, statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CAPS = ["reasoning", "math", "IF", "agentic"]
BASE = "1332faaf"
TRUTH = {"378bfb1c": {"reasoning": ["beam"], "math": ["beam"], "IF": ["inkling", "maverick"], "agentic": ["inkling"]},
         "d0f25bd6": {"reasoning": ["muse"], "math": ["large"], "IF": ["large", "maverick"], "agentic": ["large"]}}

def load(f):
    agg = defaultdict(lambda: [0.0, 0])
    for r in json.load(open(f))["rows"]:
        a = agg[(r["capability"], r["teacher"], r["part"])]; a[0] += r["nll"]; a[1] += r["n"]
    return {k: v[0] / v[1] for k, v in agg.items()}

data = {os.path.basename(f)[:8]: load(f) for f in sorted(glob.glob(str(HERE / "results/nll/*.json")))}
base = data.pop(BASE)
delta = {s: {k: v - base[k] for k, v in d.items()} for s, d in data.items()}
keys = sorted(base)
ref, spread = {}, {}
for k in keys:
    vals = sorted((delta[s][k] for s in delta), reverse=True)[:6]
    ref[k], spread[k] = statistics.mean(vals), statistics.pstdev(vals) + 0.02
excess = {s: {k: (delta[s][k] - ref[k]) for k in keys} for s in delta}
json.dump({s: {"|".join(k): round(v, 3) for k, v in e.items()} for s, e in excess.items()}, open(HERE / "results/nll_excess.json", "w"))

def cell(s, c):
    # combine trace and reply per teacher: mean of available parts
    t = defaultdict(list)
    for (cc, teacher, part), v in excess[s].items():
        if cc == c: t[teacher].append(v)
    return sorted(((statistics.mean(v), k) for k, v in t.items()))

hits = [0, 0]
for s in sorted(excess):
    truth = TRUTH.get(s)
    print(f"\n{s}" + (f"   truth {truth}" if truth else ""))
    for c in CAPS:
        r = cell(s, c)
        line = "  ".join(f"{k}={v:+.2f}" for v, k in r[:4])
        mark = ""
        if truth:
            names = [k for _, k in r]
            ok = names[0] in truth[c]; hits[0] += ok; hits[1] += 1
            mark = "   <-- top is true" if ok else f"   (true {'+'.join(truth[c])}: rank {min(names.index(t)+1 for t in truth[c])})"
        print(f"  {c:9} {line}{mark}")
print("\npublic mixed students top-1:", hits)
