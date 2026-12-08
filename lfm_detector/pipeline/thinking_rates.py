"""Share of each student's responses with no thinking channel, per capability.

    python -m lfm_detector.pipeline.thinking_rates > lfm_detector/data/no_thinking.json

Reads the same raw student files as extract_students.
"""

import json
import sys
from collections import Counter
from multiprocessing import Pool

from lfm_detector.common import BENCH_CAP, student_files
from lfm_detector.pipeline.data import split_student


def one(job):
    _, f = job
    n, nothink = Counter(), Counter()
    with open(f) as fh:
        for line in fh:
            r = json.loads(line)
            cap = BENCH_CAP[r["benchmark"]]
            n[cap] += 1
            nothink[cap] += not split_student(r["text"])[0]
    return f.stem, n, nothink


def main():
    total, zero = {}, {}
    with Pool(32) as p:
        for sid, n, z in p.imap_unordered(one, student_files()):
            total.setdefault(sid, Counter()).update(n)
            zero.setdefault(sid, Counter()).update(z)
    out = {
        s: {c: round(zero[s][c] / total[s][c], 4) for c in sorted(total[s])}
        for s in sorted(total)
    }
    json.dump(out, sys.stdout, indent=0)


if __name__ == "__main__":
    main()
