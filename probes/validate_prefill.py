"""How well does prefill-and-continue recover the answer key on labelled students?

    python probes/validate_prefill.py <results-subdir> [...]

For the four labelled distilled Gemma students, ranks the six reasoning
teachers in each capability and reports where the true teacher lands.
Scores (all are student minus undistilled control of the same base):
  matched   overlap of the continuation with the prefilled teacher's own next tokens
  cross     overlap with teacher T's next tokens, averaged over whichever teacher was prefilled
  votes     per prompt, which teacher gains most over the control; share of prompts won
"centred" also subtracts the student's mean over teachers within the capability.
"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CAPS = ["reasoning", "math", "IF", "agentic"]
LARGE4 = {c: ["large"] for c in CAPS}
TRUTH = {"378bfb1c": ("1332faaf", {"reasoning": ["beam"], "math": ["beam"], "IF": ["inkling"], "agentic": ["inkling"]}),
         "d0f25bd6": ("1332faaf", {"reasoning": ["muse"], "math": ["large"], "IF": ["large"], "agentic": ["large"]}),
         "d3b3835d": ("f1321ca9", LARGE4), "fc7a68f0": ("f1321ca9", LARGE4)}


def bigram(gen, truth):
    g = set(zip(gen, gen[1:])); t = list(zip(truth, truth[1:]))
    return sum(b in g for b in t) / len(t)


def load(d, sid):
    (f,) = glob.glob(str(HERE / f"results/{d}/{sid}*.json"))
    rows = json.load(open(f))["rows"]
    truth = {(r["id"], r["teacher"]): r["truth"] for r in rows}
    return rows, truth


def scores(d, sid):
    """per (cap, prompt): matched[t], cross[t]"""
    rows, truth = load(d, sid)
    m, x = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["capability"], r["id"])
        m[key][r["teacher"]] = bigram(r["gen"], r["truth"])
        for (pid, t), tr in truth.items():
            if pid == r["id"]:
                x[key][t].append(bigram(r["gen"], tr))
    return m, {k: {t: sum(v) / len(v) for t, v in d_.items()} for k, d_ in x.items()}


for d in sys.argv[1:]:
    print(f"\n===== {d} =====")
    tally = defaultdict(lambda: [0, 0, 0.0])
    for sid, (ctrl, truth) in TRUTH.items():
        if not glob.glob(str(HERE / f"results/{d}/{sid}*.json")):
            continue
        sm, sx = scores(d, sid); cm, cx = scores(d, ctrl)
        for c in CAPS:
            table = {}
            for name, s, b in (("matched", sm, cm), ("cross", sx, cx)):
                acc, wins, n = defaultdict(list), defaultdict(float), 0
                for key in s:
                    if key[0] != c or key not in b: continue
                    dl = {t: s[key][t] - b[key][t] for t in s[key] if t in b[key]}
                    for t, v in dl.items(): acc[t].append(v)
                    if dl:
                        best = max(dl.values()); ws = [t for t, v in dl.items() if v == best]
                        for t in ws: wins[t] += 1 / len(ws)
                        n += 1
                mean = {t: sum(v) / len(v) for t, v in acc.items()}
                table[name] = mean
                table[name + " votes"] = {t: wins[t] / n for t in mean}
            for name, sc in table.items():
                ranked = sorted(sc, key=lambda t: -sc[t])
                rank = min(ranked.index(t) + 1 for t in truth[c])
                k = tally[name]; k[0] += rank == 1; k[1] += 1; k[2] += rank
                if name in ("matched", "matched votes"):
                    print(f"{sid} {c:9} {name:8} true={'+'.join(truth[c]):8} rank {rank}   " + "  ".join(f"{t}={sc[t]:+.3f}" for t in ranked))
    print("\nscore            top-1 correct   mean rank of true teacher (1 best, 3.5 chance)")
    for name, (h, n, r) in tally.items():
        print(f"{name:16} {h}/{n}            {r / n:.2f}")
