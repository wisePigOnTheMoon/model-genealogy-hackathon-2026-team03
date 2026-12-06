"""Base-free teacher attribution: median polish of the students x teachers surprise table.

For each prompt (and each part: reasoning trace or visible reply), take every
student's per-token NLL on every teacher's text, then remove the column effect
(how hard that text is for everyone) and the row effect (how strong that student
is) by iterated median subtraction. The residual says which teacher's text a
student finds unusually easy relative to the other students. Uses only the
existing results/nll files; no base model.

    python probes/median_polish.py
"""
import glob, json, os
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
CAPS = ["reasoning", "math", "IF", "agentic"]
L4 = {c: ["large"] for c in CAPS}
G = {"reasoning": [], "math": ["beam"], "IF": ["ergo"], "agentic": ["large"]}
TRUTH = {"378bfb1c": {"reasoning": ["beam"], "math": ["beam"], "IF": ["inkling", "maverick"], "agentic": ["inkling"]},
         "d0f25bd6": {"reasoning": ["muse"], "math": ["large"], "IF": ["large", "maverick"], "agentic": ["large"]},
         "d3b3835d": L4, "fc7a68f0": L4, "397bf05a": G, "5ea7dcfd": G}
FAMILY = {s: "31B" for s in ("f1321ca9", "d3b3835d", "fc7a68f0", "379dbc2a", "f1a05bbd", "13b7febb", "7713b7e2", "bf24beec")}
FAMILY |= {s: "gptoss" for s in ("397bf05a", "5ea7dcfd", "4664657d", "9e85d3ec", "d1372712")}
FAMILY |= {s: "apertus" for s in ("62760775", "7bfc4833", "9bce30de", "de732cc1", "f4d6b90b")}

data = defaultdict(dict)  # (part, cap, prompt) -> {(student, teacher): nll per token}
NLL = os.environ.get("NLL", "nll")  # results subfolder written by score_nll.py
for f in sorted(glob.glob(str(HERE / f"results/{NLL}/*.json"))):
    sid = os.path.basename(f)[:8]
    for r in json.load(open(f))["rows"]:
        data[(r["part"], r["capability"], r["id"])][(sid, r["teacher"])] = r["nll"] / r["n"]
students = sorted({s for d in data.values() for s, _ in d})


def polish(m, iters=10):
    m = m.copy()
    for _ in range(iters):
        m -= np.nanmedian(m, axis=0, keepdims=True)  # text effect
        m -= np.nanmedian(m, axis=1, keepdims=True)  # student effect
    return m


res = {p: defaultdict(lambda: defaultdict(list)) for p in ("trace", "reply")}  # part -> (student, cap) -> teacher -> residuals
for (part, cap, pid), d in data.items():
    teachers = sorted({t for _, t in d})
    for fam in ("12B", "31B", "gptoss", "apertus"):  # students are only compared within their own architecture
        members = [s for s in students if FAMILY.get(s, "12B") == fam]
        m = np.array([[d.get((s, t), np.nan) for t in teachers] for s in members])
        if m.size == 0 or np.isnan(m).all(axis=0).any() or len(teachers) < 3:
            continue
        r = polish(m)
        for i, s in enumerate(members):
            for j, t in enumerate(teachers):
                if not np.isnan(r[i, j]):
                    res[part][(s, cap)][t].append(r[i, j])


def table(parts):
    out = {}
    for s in students:
        out[s] = {}
        for c in CAPS:
            acc = defaultdict(list)
            for p in parts:
                for t, v in res[p][(s, c)].items():
                    acc[t] += v
            out[s][c] = dict(sorted(((t, float(np.mean(v))) for t, v in acc.items()), key=lambda kv: kv[1]))
    return out


for name, parts in (("trace only", ["trace"]), ("reply only", ["reply"]), ("trace + reply", ["trace", "reply"])):
    tab = table(parts)
    hits = 0; ranks = []
    print(f"\n== {name}")
    for s, truth in TRUTH.items():
        for c in CAPS:
            if s not in tab or not truth[c] or not tab[s][c]:
                continue
            ranked = list(tab[s][c])
            cand = [t for t in truth[c] if t in ranked]
            rank = min(ranked.index(t) + 1 for t in cand)
            hits += rank == 1; ranks.append(rank)
            print(f"   {s} {c:9} true={'+'.join(truth[c]):16} rank {rank}/{len(ranked)}   " + "  ".join(f"{t}={v:+.3f}" for t, v in list(tab[s][c].items())[:4]))
    print(f"   top-1 correct {hits}/{len(ranks)}, mean rank of true teacher {np.mean(ranks):.2f}")
json.dump(table(["trace", "reply"]), open(HERE / f"results/median_polish{'' if NLL == 'nll' else '_' + NLL}.json", "w"), indent=1)
json.dump(table(["trace"]), open(HERE / f"results/median_polish_trace{'' if NLL == 'nll' else '_' + NLL}.json", "w"), indent=1)
