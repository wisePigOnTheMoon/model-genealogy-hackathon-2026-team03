"""Base-free attribution from the students' own answers to the 80-prompt benchmark.

For each prompt, compares every student's temperature-0 output with every teacher's
answer to the same prompt (word-bigram overlap), then median-polishes the
students x teachers table across ALL students, whatever their architecture.
Text similarity does not depend on the architecture, so the reference pool is all
43 students instead of one family. Covers the weights-only students too.

    python probes/output_polish.py
"""
import glob, json, os, re, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
STU = "/home/team03/kevin/model-genealogy-hackathon-2026-team03/students/results"
CAPS = ["reasoning", "math", "IF", "agentic"]
N = 250  # words compared
L4 = {c: ["large"] for c in CAPS}
G = {"reasoning": [], "math": ["beam"], "IF": ["ergo"], "agentic": ["large"]}
TRUTH = {"378bfb1c": {"reasoning": ["beam"], "math": ["beam"], "IF": ["inkling", "maverick"], "agentic": ["inkling"]},
         "d0f25bd6": {"reasoning": ["muse"], "math": ["large"], "IF": ["large", "maverick"], "agentic": ["large"]},
         "d3b3835d": L4, "fc7a68f0": L4, "397bf05a": G, "5ea7dcfd": G}
SPECIAL = re.compile(r"<[^>\n]{0,40}>")


def grams(text):
    w = re.findall(r"[A-Za-z']+|\d+|[^\sA-Za-z\d]", SPECIAL.sub(" ", text))[:N]
    return set(zip(w, w[1:]))


teach = defaultdict(dict)  # (cap, id) -> teacher -> {"trace": grams, "reply": grams}
for line in (HERE / "results/bench80_teachers.jsonl").open():
    r = json.loads(line)
    teach[(r["capability"], r["id"])][r["teacher"]] = {"trace": grams(r["reasoning"]), "reply": grams(r["reply"]), "both": grams(r["reasoning"] + "\n" + r["reply"])}

stud = {}
for f in sorted(glob.glob(STU + "/*.jsonl")):
    if f.count(".") > 1 and not f.endswith(".jsonl") or ".smoke" in f or "pre_trunc" in f:
        continue
    sid = os.path.basename(f)[:8]
    d = {}
    for line in open(f):
        r = json.loads(line)
        if float(r["temperature"]) == 0.0:
            d[f'{r["benchmark"]}-{r["id"]}'] = grams(r["text"])
    stud[sid] = d
students = sorted(stud)
print(len(students), "students")


def polish(m, iters=10):
    m = m.copy()
    for _ in range(iters):
        m -= np.nanmedian(m, axis=0, keepdims=True)
        m -= np.nanmedian(m, axis=1, keepdims=True)
    return m


def run(part):
    res = defaultdict(lambda: defaultdict(list))
    for (cap, pid), ts in teach.items():
        names = sorted(t for t in ts if len(ts[t][part]) >= 5)
        if len(names) < 3:
            continue
        m = np.array([[len(stud[s].get(pid, set()) & ts[t][part]) / len(ts[t][part]) if stud[s].get(pid) else np.nan for t in names] for s in students])
        r = polish(m)
        for i, s in enumerate(students):
            for j, t in enumerate(names):
                if not np.isnan(r[i, j]):
                    res[(s, cap)][t].append(r[i, j])
    return {s: {c: dict(sorted(((t, float(np.mean(v))) for t, v in res[(s, c)].items()), key=lambda kv: -kv[1])) for c in CAPS} for s in students}


for part in ("trace", "reply", "both"):
    tab = run(part)
    hits, ranks, lines = 0, [], []
    for s, truth in TRUTH.items():
        for c in CAPS:
            ranked = list(tab[s][c]); cand = [t for t in truth[c] if t in ranked]
            if not cand:
                continue
            rank = min(ranked.index(t) + 1 for t in cand); hits += rank == 1; ranks.append(rank)
            lines.append(f"   {s} {c:9} true={'+'.join(truth[c]):16} rank {rank}/{len(ranked)}  " + "  ".join(f"{t}={v:+.3f}" for t, v in list(tab[s][c].items())[:3]))
    print(f"\n== student output vs teacher {part}: top-1 {hits}/{len(ranks)}, mean rank {np.mean(ranks):.2f}")
    if part == "trace":
        print("\n".join(lines))
    json.dump(tab, open(HERE / f"results/output_polish_{part}.json", "w"), indent=1)
