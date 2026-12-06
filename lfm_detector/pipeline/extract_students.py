"""Extract (sid, cap, bench, id, temp, src, text, answer) from all student result files in parallel."""

import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data import split_student

STUDENTS = Path.home() / "kevin/model-genealogy-hackathon-2026-team03/students"
BENCH_CAP = {
    "gpqa": "reasoning",
    "hle": "reasoning",
    "gsm8k": "math",
    "math500": "math",
    "ifeval": "IF",
    "ifbench": "IF",
    "bfcl": "agentic",
    "tau": "agentic",
}


def one(f):
    sid, src, rows = Path(f).stem, Path(f).parent.name, []
    for line in open(f):
        r = json.loads(line)
        think, ans = split_student(r["text"])
        rows.append(
            dict(
                sid=sid,
                cap=BENCH_CAP[r["benchmark"]],
                bench=r["benchmark"],
                id=str(r["id"]),
                temp=r["temperature"],
                src=src,
                _x=(think or (think + "\n" + ans).strip())[:3000],
                _a=ans[:3000],
            )
        )
    return rows


if __name__ == "__main__":
    files = [
        f
        for d in ("results", "results_extra")
        for f in sorted(glob.glob(str(STUDENTS / d / "*.jsonl")))
        if not f.endswith(".smoke.jsonl")
    ]
    with Pool(48) as p, open(Path(__file__).parent / "students_text.jsonl", "w") as out:
        for rows in p.imap_unordered(one, files):
            for r in rows:
                out.write(json.dumps(r) + "\n")
    print(len(files), "files")
