"""Base-controlled likelihood table for the Gemma 12B students.

For each student, capability and teacher: mean NLL per token of that teacher's
text under the student minus the same under the undistilled control
(1332faaf). Negative means the student predicts that teacher's text better
than the base does. "rel" subtracts the student's average shift across
teachers for that capability, so a general fine-tuning shift cancels out.

    python probes/analyze_nll.py [trace|reply|both]
"""

import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
BASE = "1332faafd21c4f19a6ed208fd74dd9dd"
TRUTH = {
    "378bfb1c": {"reasoning": ["beam"], "math": ["beam"], "IF": ["inkling", "maverick"], "agentic": ["inkling"]},
    "d0f25bd6": {"reasoning": ["muse"], "math": ["large"], "IF": ["large", "maverick"], "agentic": ["large"]},
}


def load(path: str, parts: set[str]) -> dict:
    agg = defaultdict(lambda: [0.0, 0])
    for r in json.load(open(path))["rows"]:
        if r["part"] in parts:
            a = agg[(r["capability"], r["teacher"])]
            a[0] += r["nll"]
            a[1] += r["n"]
    return {k: v[0] / v[1] for k, v in agg.items()}


def table(parts: set[str]) -> dict:
    base = load(str(HERE / f"results/nll/{BASE}.json"), parts)
    out = {}
    for f in sorted(glob.glob(str(HERE / "results/nll/*.json"))):
        sid = os.path.basename(f)[:8]
        if sid == BASE[:8]:
            continue
        s = load(f, parts)
        out[sid] = {c: {t: s[(c, t)] - base[(c, t)] for t in TEACHERS if (c, t) in s} for c in CAPS}
    return out


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    parts = {"trace", "reply"} if mode == "both" else {mode}
    tab = table(parts)
    json.dump(tab, open(HERE / f"results/nll_delta_{mode}.json", "w"), indent=1)
    hits = [0, 0]
    for sid, caps in tab.items():
        truth = TRUTH.get(sid)
        print(f"\n{sid}" + (f"  truth: {truth}" if truth else ""))
        for c in CAPS:
            d = caps[c]
            mean = sum(d.values()) / len(d)
            ranked = sorted(d, key=lambda t: d[t])
            cells = "  ".join(f"{t}={d[t]:+.2f}" for t in ranked)
            mark = ""
            if truth:
                ok = ranked[0] in truth[c]
                hits[0] += ok
                hits[1] += 1
                mark = "  <-- top is true" if ok else f"  (true: {'+'.join(truth[c])} at rank {min(ranked.index(t) + 1 for t in truth[c])})"
            print(f"  {c:9} mean={mean:+.2f}  {cells}{mark}")
    print("\npublic mixed students, top-1 correct cells:", hits)


if __name__ == "__main__":
    main()
