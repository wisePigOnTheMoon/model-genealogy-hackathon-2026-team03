"""Per student and capability: fraction of the student's own benchmark responses with NO thinking channel.

    python thinking_rates.py > ../data/no_thinking.json
Reads the same raw student result files as extract_students.py (students/results, students/results_extra).
"""

import glob
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data import split_student
from extract_students import BENCH_CAP, STUDENTS


def one(f):
    sid, n, nothink = Path(f).stem, Counter(), Counter()
    for line in open(f):
        r = json.loads(line)
        cap = BENCH_CAP[r["benchmark"]]
        n[cap] += 1
        nothink[cap] += not split_student(r["text"])[0]
    return sid, n, nothink


if __name__ == "__main__":
    files = [
        f
        for d in ("results", "results_extra")
        for f in sorted(glob.glob(str(STUDENTS / d / "*.jsonl")))
        if not f.endswith(".smoke.jsonl")
    ]
    N, Z = {}, {}
    with Pool(32) as p:
        for sid, n, z in p.imap_unordered(one, files):
            N.setdefault(sid, Counter()).update(n)
            Z.setdefault(sid, Counter()).update(z)
    out = {s: {c: round(Z[s][c] / N[s][c], 4) for c in sorted(N[s])} for s in sorted(N)}
    json.dump(out, sys.stdout, indent=0)
