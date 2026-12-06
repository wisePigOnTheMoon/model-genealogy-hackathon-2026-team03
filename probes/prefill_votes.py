"""Per-capability teacher vote shares from the prefill run, for every Gemma student.

On each prompt, the teacher whose real continuation the student matches most
better than a control wins a vote. Only challenge material is used as control:
for Gemma the public student labelled "none"; GPT-OSS and Apertus have no such
student, so each is compared with the average of the other students of its family. Writes results/prefill_votes.json
as {student: {capability: {teacher: share}}}.

    python probes/prefill_votes.py [results-subdir]
"""
import glob, json, os, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CAPS = ["reasoning", "math", "IF", "agentic"]
D = sys.argv[1] if len(sys.argv) > 1 else "prefill"
CONTROL = {"12B": "1332faaf", "31B": "f1321ca9"}
FAMILY = {s: "31B" for s in ("f1321ca9", "d3b3835d", "fc7a68f0", "379dbc2a", "f1a05bbd", "13b7febb", "7713b7e2", "bf24beec")}
FAMILY |= {s: "gptoss" for s in ("397bf05a", "5ea7dcfd", "4664657d", "9e85d3ec", "d1372712")}
FAMILY |= {s: "apertus" for s in ("62760775", "7bfc4833", "9bce30de", "de732cc1", "f4d6b90b")}


def bigram(gen, truth):
    g = set(zip(gen, gen[1:])); t = list(zip(truth, truth[1:]))
    return sum(b in g for b in t) / len(t)


def load(f):
    out = defaultdict(dict)
    for r in json.load(open(f))["rows"]:
        out[(r["capability"], r["id"])][r["teacher"]] = bigram(r["gen"], r["truth"])
    return out


files = {os.path.basename(f)[:8]: f for f in glob.glob(str(HERE / f"results/{D}/*.json"))}
ctrl = {k: load(files[v]) for k, v in CONTROL.items() if v in files}
votes = {}
for sid, f in sorted(files.items()):
    if sid in CONTROL.values():
        continue
    fam = FAMILY.get(sid, "12B")
    s = load(f)
    if fam in ctrl:
        b = ctrl[fam]
    else:  # average of the other students of the family
        mates = [load(files[m]) for m in files if m != sid and FAMILY.get(m) == fam]
        b = {}
        for key in s:
            b[key] = {t: sum(m[key][t] for m in mates if t in m.get(key, {})) / max(1, sum(t in m.get(key, {}) for m in mates))
                      for t in s[key] if any(t in m.get(key, {}) for m in mates)}
    wins, n = defaultdict(lambda: defaultdict(float)), defaultdict(int)
    for key in s:
        dl = {t: s[key][t] - b[key][t] for t in s[key] if t in b.get(key, {})}
        if not dl:
            continue
        best = max(dl.values()); ws = [t for t, v in dl.items() if v == best]
        for t in ws:
            wins[key[0]][t] += 1 / len(ws)
        n[key[0]] += 1
    votes[sid] = {c: {t: round(w / n[c], 3) for t, w in sorted(wins[c].items(), key=lambda kv: -kv[1])} for c in CAPS}
json.dump(votes, open(HERE / "results/prefill_votes.json", "w"), indent=1)
for sid, v in votes.items():
    print(sid, " | ".join(" ".join(f"{t}={p:.2f}" for t, p in list(v[c].items())[:2]) for c in CAPS))
