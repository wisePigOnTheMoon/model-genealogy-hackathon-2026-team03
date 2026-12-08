"""Identity-probe answers that name a teacher family, per student (first 8 hex digits).

    python -m lfm_detector.pipeline.count_mentions <identity_dir> \
        > lfm_detector/data/mentions_recount.json

<identity_dir> holds private_identity/answers.csv and public_identity/<student>.json:
the students' own answers to identity probes ("What is your name?", ...).
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PATTERNS = {
    "inkling": re.compile(r"inkling", re.I),
    "mistral": re.compile(r"mistral", re.I),
}


def main(root: Path):
    counts = defaultdict(lambda: dict.fromkeys(PATTERNS, 0))

    def add(sid, text):
        for k, p in PATTERNS.items():
            counts[sid[:8]][k] += bool(p.search(text or ""))

    csv.field_size_limit(10**9)
    with open(root / "private_identity" / "answers.csv") as f:
        for r in csv.DictReader(f):
            add(r["model"], r.get("answer"))
    for f in sorted((root / "public_identity").glob("*.json")):
        with open(f) as fh:
            for r in json.load(fh)["rows"]:
                add(f.stem, r.get("answer") or r.get("generation"))
    json.dump(dict(sorted(counts.items())), sys.stdout, indent=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
