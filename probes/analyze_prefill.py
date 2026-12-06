"""Score prefill continuations: how closely does each student follow each teacher's real continuation?

Metric per row: fraction of the teacher's next-64-token bigrams that the
student's greedy continuation reproduces. Reported per capability and teacher
as student minus control (1332faaf), then minus the cohort median for that
cell ("excess"), so shifts common to all students cancel.

    python probes/analyze_prefill.py
"""
import glob, json, os, statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CAPS = ["reasoning", "math", "IF", "agentic"]
BASE = "1332faaf"
TRUTH = {
    "378bfb1c": {"reasoning": ["beam"], "math": ["beam"], "IF": ["inkling", "maverick"], "agentic": ["inkling"]},
    "d0f25bd6": {"reasoning": ["muse"], "math": ["large"], "IF": ["large", "maverick"], "agentic": ["large"]},
}


def bigram(gen, truth):
    g = set(zip(gen, gen[1:]))
    t = list(zip(truth, truth[1:]))
    return sum(b in g for b in t) / len(t)


def prefix(gen, truth):
    n = 0
    for a, b in zip(gen, truth):
        if a != b:
            break
        n += 1
    return n


def load(metric):
    out = {}
    for f in sorted(glob.glob(str(HERE / "results/prefill/*.json"))):
        agg = defaultdict(list)
        for r in json.load(open(f))["rows"]:
            agg[(r["capability"], r["teacher"])].append(metric(r["gen"], r["truth"]))
        out[os.path.basename(f)[:8]] = {k: sum(v) / len(v) for k, v in agg.items()}
    return out


for name, metric in (("bigram overlap", bigram), ("exact-prefix length", prefix)):
    raw = load(metric)
    base = raw.pop(BASE)
    keys = sorted(base)
    delta = {s: {k: v[k] - base[k] for k in keys} for s, v in raw.items()}
    med = {k: statistics.median(d[k] for d in delta.values()) for k in keys}
    excess = {s: {k: d[k] - med[k] for k in keys} for s, d in delta.items()}
    teachers = sorted({t for _, t in keys})
    print(f"\n===== {name} =====   control values: " + "  ".join(
        f"{t}={statistics.mean(base[(c, t)] for c in CAPS if (c, t) in base):.3f}" for t in teachers))
    hits = [0, 0]
    for s in sorted(excess):
        truth = TRUTH.get(s)
        print(f"{s}" + (f"   truth {truth}" if truth else ""))
        for c in CAPS:
            d = {t: excess[s][(c, t)] for t in teachers if (c, t) in excess[s]}
            ranked = sorted(d, key=lambda t: -d[t])
            line = "  ".join(f"{t}={d[t]:+.3f}" for t in ranked)
            mark = ""
            if truth:
                ok = ranked[0] in truth[c]; hits[0] += ok; hits[1] += 1
                mark = "  <-- hit" if ok else "  (miss)"
            print(f"   {c:9} {line}{mark}")
    print("public top-1 hits:", hits)
    json.dump({s: {f"{c}|{t}": v for (c, t), v in e.items()} for s, e in excess.items()},
              open(HERE / f"results/prefill_excess_{name.split()[0]}.json", "w"))
