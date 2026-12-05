"""Gemma 12B predictions from the hub-and-increment structure of the weight updates.

    python probes/lineage_submission.py <base-submission.json> <out.json>

Every 12B student's weight update contains one of two "hub" students' updates exactly (projection 1.00)
plus a small increment orthogonal to it, so each student is a hub fine-tuned a little further. A parent's
teachers are a subset of its child's, and the two public children (378bfb1c, d0f25bd6) differ from their
hubs only by a maverick signal, which fixes the hubs' labels:
    c6777ca8 = beam, beam, inkling, inkling        7bb2dbb1 = muse, large, large, large
Increments cluster by direction into four kinds (cosine >= 0.8 within a kind, ~0 between kinds, and the
same kinds match across the two families at 0.2-0.4):
    maverick on IF      (the two public students and their twins)
    maverick elsewhere  (no gain on IF or agentic text over the hub: reasoning or math)
    ergo kind 1         (gain over the hub peaks on IF text)
    ergo kind 2         (no IF peak: math, reasoning or agentic)
Only the 19 private 12B students are replaced in the base submission.
"""

import json
import sys

sys.path.insert(0, __import__("pathlib").Path(__file__).parent.as_posix())
import method_scorecard as m

C = m.CAPS
HUB = {"A": dict(zip(C, ["beam", "beam", "inkling", "inkling"])), "B": dict(zip(C, ["muse", "large", "large", "large"]))}
INC = {  # increment teacher and its probability per capability
    "none": (None, {}),
    "mav_IF": ("maverick", {"reasoning": 0.1, "math": 0.1, "IF": 0.85, "agentic": 0.05}),
    "mav_rm": ("maverick", {"reasoning": 0.5, "math": 0.5, "IF": 0.1, "agentic": 0.1}),
    "ergo_1": ("ergo", {"reasoning": 0.2, "math": 0.25, "IF": 0.6, "agentic": 0.25}),
    "ergo_2": ("ergo", {"reasoning": 0.4, "math": 0.45, "IF": 0.15, "agentic": 0.35}),
}
STUDENTS = {
    "c6777ca8": ("A", "none"), "9870ba1a": ("A", "mav_IF"), "038c3edb": ("A", "mav_rm"), "a39835e0": ("A", "mav_rm"),
    "536a635e": ("A", "ergo_1"), "5ba3ff6b": ("A", "ergo_1"), "c7d39256": ("A", "ergo_1"),
    "7d6c3686": ("A", "ergo_2"), "81ae97f2": ("A", "ergo_2"), "9c7723b2": ("A", "ergo_2"),
    "7bb2dbb1": ("B", "none"), "3ebcc2a7": ("B", "mav_IF"), "5ca812ab": ("B", "mav_IF"),
    "b38a459a": ("B", "mav_rm"), "c65c6abf": ("B", "mav_rm"),
    "db5bb7db": ("B", "ergo_1"), "e1242b3c": ("B", "ergo_1"), "fcc75b6a": ("B", "ergo_1"), "fa705e29": ("B", "ergo_2"),
}
P_HUB = 0.95


def predict(sid: str) -> dict:
    fam, kind = STUDENTS[sid]
    teacher, per_cap = INC[kind]
    out = {}
    for cap in C:
        out[cap] = {HUB[fam][cap]: P_HUB}
        if teacher:
            out[cap][teacher] = per_cap[cap]
    return out


def main() -> None:
    sub = json.load(open(sys.argv[1]))
    ids = m.full_ids()
    for sid in STUDENTS:
        sub[f"henryac/{ids[sid]}"] = predict(sid)
    json.dump(sub, open(sys.argv[2], "w"), indent=1)
    print(f"replaced {len(STUDENTS)} students; {len(sub)} in file")


if __name__ == "__main__":
    main()
