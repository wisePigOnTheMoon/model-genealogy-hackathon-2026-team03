"""Classifier input for every student response -> work/students_text.jsonl.

    python -m lfm_detector.pipeline.extract_students

Per response: sid, cap, bench, id, temp, src (results | results_extra), _x (reasoning if
any, else the answer) and _a (answer), both truncated to MAX_CHARS.
"""

import json
from multiprocessing import Pool

from lfm_detector.common import BENCH_CAP, MAX_CHARS, STUDENTS_TEXT, student_files
from lfm_detector.pipeline.data import split_student


def one(job):
    src, f = job
    rows = []
    with open(f) as fh:
        for line in fh:
            r = json.loads(line)
            think, ans = split_student(r["text"])
            rows.append(
                dict(
                    sid=f.stem,
                    cap=BENCH_CAP[r["benchmark"]],
                    bench=r["benchmark"],
                    id=str(r["id"]),
                    temp=r["temperature"],
                    src=src,
                    _x=(think or ans)[:MAX_CHARS],
                    _a=ans[:MAX_CHARS],
                )
            )
    return rows


def main():
    jobs = student_files()
    STUDENTS_TEXT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with Pool(min(48, len(jobs) or 1)) as p, open(STUDENTS_TEXT, "w") as out:
        for rows in p.imap(one, jobs):
            for r in rows:
                out.write(json.dumps(r) + "\n")
            n += len(rows)
    print(f"wrote {STUDENTS_TEXT}: {n} rows from {len(jobs)} files")


if __name__ == "__main__":
    main()
