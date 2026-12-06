"""Sibling similarity: how alike two students' own benchmark answers are, per capability.

Word-bigram overlap between two students' temperature-0 answers to the same prompt,
averaged per capability, then median-polished over the students x students table so
that a student's general verbosity or family style cancels. Labelled public students
then act as references: an unknown cell that sits unusually close to a labelled cell
probably shares its teacher.

    python probes/sibling_similarity.py   -> results/sibling_similarity.json
"""
import glob, json, os, re, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
ROOT = "/home/team03/kevin/model-genealogy-hackathon-2026-team03/students"
CAPS = ["reasoning", "math", "IF", "agentic"]
CAPOF = {"gsm8k": "math", "math500": "math", "gpqa": "reasoning", "hle": "reasoning",
         "ifeval": "IF", "ifbench": "IF", "bfcl": "agentic", "tau": "agentic"}
SPECIAL = re.compile(r"<[^>\n]{0,40}>")
MODE = os.environ.get("MODE", "all")  # all | head (first 120 words) | tail (after the first 120)


def grams(text):
    w = re.findall(r"[A-Za-z']+|\d+|[^\sA-Za-z\d]", SPECIAL.sub(" ", text))
    w = w[:120] if MODE == "head" else w[120:520] if MODE == "tail" else w[:400]
    return set(zip(w, w[1:]))


stud = defaultdict(dict)
for d in ("results", "results_extra"):
    for f in sorted(glob.glob(f"{ROOT}/{d}/*.jsonl")):
        b = os.path.basename(f)
        if ".smoke" in b or b.count(".") > 1:
            continue
        for line in open(f):
            r = json.loads(line)
            if float(r["temperature"]) == 0.0 and r.get("text"):
                stud[b[:8]][(CAPOF[r["benchmark"]], f'{r["benchmark"]}-{r["id"]}')] = grams(r["text"])
ids = sorted(stud)


def polish(m, iters=10):
    m = m.copy()
    for _ in range(iters):
        m -= np.nanmedian(m, axis=0, keepdims=True)
        m -= np.nanmedian(m, axis=1, keepdims=True)
    return m


out = {"students": ids, "raw": {}, "polished": {}}
for c in CAPS:
    m = np.full((len(ids), len(ids)), np.nan)
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if i == j:
                continue
            v = [len(stud[a][k] & stud[b][k]) / max(1, min(len(stud[a][k]), len(stud[b][k])))
                 for k in stud[a] if k[0] == c and k in stud[b] and stud[a][k] and stud[b][k]]
            if len(v) >= 8:
                m[i, j] = float(np.mean(v))
    out["raw"][c] = m.tolist()
    out["polished"][c] = polish(m).tolist()
json.dump(out, open(HERE / f"results/sibling_similarity_{MODE}.json", "w"))
print(len(ids), "students", {i: len(stud[i]) for i in ids[:3]})
