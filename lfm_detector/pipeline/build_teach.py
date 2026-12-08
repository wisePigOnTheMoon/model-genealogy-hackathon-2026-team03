"""Teacher training rows for the classifier -> work/teach.jsonl.

    python -m lfm_detector.pipeline.build_teach

One row per successful teacher response on the 8 benchmarks, both temperatures:
text (reasoning if any, else answer), answer, label (teacher), bench, cap, id, temp, and
split: 'val' for 10% of benchmark items (md5 of bench/id), so both temperatures and all
teachers of an item land on the same side.
"""

import hashlib
import json
from collections import Counter

from lfm_detector.common import BENCH_CAP, MAX_CHARS, TEACH
from lfm_detector.pipeline.data import teachers


def split_of(bench: str, rid: str) -> str:
    h = int(hashlib.md5(f"{bench}/{rid}".encode()).hexdigest(), 16) % 10
    return "val" if h == 0 else "train"


def main():
    rows = []
    for (t, b, temp), d in teachers().items():
        for rid, v in d.items():
            text = v["think"] or v["answer"]
            if not text:
                continue
            rows.append(
                dict(
                    text=text[:MAX_CHARS],
                    answer=v["answer"][:MAX_CHARS],
                    label=t,
                    bench=b,
                    cap=BENCH_CAP[b],
                    id=rid,
                    temp=temp,
                    split=split_of(b, rid),
                )
            )
    TEACH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEACH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {TEACH}: {len(rows)} rows", dict(Counter(r["split"] for r in rows)))


if __name__ == "__main__":
    main()
