"""Build the final submission (C9) from classifier predictions and per-student signals.

    python -m lfm_detector.combine.build_submission [--shrink 0.3] [--exp 0.8]
        [--out FILE] [--dry-run]

Reference-free: every input comes from the student checkpoint on its own (its outputs,
identity answers, config.json), plus teacher outputs and the public answer keys.

Per (student, capability, teacher) cell:
  1. classifier: q = p**exp, p = mean LFM3-1.7B sigmoid over the student's responses
     in that capability (public students: their leave-one-out fold; private: the
     model trained on all 9 public students)
  2. Unified damping: Gemma4-Unified students (per their config.json) get q *= shrink
  3. Inkling negative rule: a student that never names Inkling gets inkling = 0
  4. detections -> q = max(q, prior_t(c)**exp), prior from the public keys with the
     held-out student excluded:
       names Inkling in any identity answer               -> inkling
       names Mistral in >= 2 identity answers             -> large
       Unified, and no thinking channel in every capability -> maverick
"""

import argparse
import json
from collections import defaultdict

import numpy as np

from lfm_detector.common import CAPS, DATA, PREDICTIONS, SUBMISSIONS, TEACHERS
from lfm_detector.common import load_json as _load

KEYS = _load(DATA / "public_keys.json")  # sid -> cap -> [teachers]
ARCH = _load(DATA / "arch.json")
MANIFEST = _load(DATA / "challenge.json")["students"]  # full repo id -> {split, ...}
INKLING = _load(DATA / "inkling_mentions.json")  # sid[:8] -> count (8 identity probes)
MENTIONS = _load(DATA / "mentions_recount.json")  # sid[:8] -> {inkling, mistral}
NO_THINKING = _load(DATA / "no_thinking.json")  # sid -> cap -> share without thinking


def prior(t, c, excl=None, ps=0.5):
    """Share of public students using teacher t that use it in capability c."""
    users = [s for s in KEYS if s != excl and any(t in KEYS[s][x] for x in CAPS)]
    return (sum(t in KEYS[s][c] for s in users) + ps) / (len(users) + 2 * ps)


def unified(sid):
    return "unified" in ARCH[sid]["arch"]


def names_inkling(sid):
    return INKLING.get(sid[:8], 0) > 0


def no_thinking_everywhere(sid, thr=0.95):
    r = NO_THINKING.get(sid, {})
    return len(r) == len(CAPS) and min(r.values()) >= thr


def detections(sid):
    d = []
    if names_inkling(sid):
        d.append("inkling")
    if MENTIONS.get(sid[:8], {}).get("mistral", 0) >= 2:
        d.append("large")
    if unified(sid) and no_thinking_everywhere(sid):
        d.append("maverick")
    return d


def classifier_cells(pred_dir=PREDICTIONS):
    """sid -> cap -> teacher -> mean classifier probability."""
    acc = defaultdict(list)
    for f in sorted(pred_dir.glob("loso_*.jsonl")):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if f.name == "loso_all.jsonl" and r["sid"] in KEYS:
                    continue  # public students: only the fold that held them out
                acc[(r["sid"], r["cap"])].append([r["p"][t] for t in TEACHERS])
    out = {}
    for (s, c), rows in acc.items():
        mean = np.nanmean(np.array(rows, float), 0).tolist()
        out.setdefault(s, {})[c] = dict(zip(TEACHERS, mean))
    return out


def build(shrink=0.3, ex=0.8, pred_dir=PREDICTIONS):
    cells = classifier_cells(pred_dir)
    sub = {}
    for full, m in MANIFEST.items():
        sid = full.split("/")[-1]
        excl = sid if m["split"] == "public" else None
        q = {
            c: {t: float(np.clip(cells[sid][c][t], 0, 1)) ** ex for t in TEACHERS}
            for c in CAPS
        }
        if unified(sid):
            q = {c: {t: v * shrink for t, v in q[c].items()} for c in CAPS}
        if not names_inkling(sid):
            for c in CAPS:
                q[c]["inkling"] = 0.0
        for t in detections(sid):
            for c in CAPS:
                q[c][t] = max(q[c][t], prior(t, c, excl) ** ex)
        sub[full] = {c: {t: round(q[c][t], 4) for t in TEACHERS} for c in CAPS}
    assert set(sub) == set(MANIFEST)
    vals = [v for s in sub.values() for row in s.values() for v in row.values()]
    assert all(0 <= v <= 1 for v in vals)  # also rejects NaN
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shrink", type=float, default=0.3)
    ap.add_argument("--exp", type=float, default=0.8)
    ap.add_argument("--out", default=str(SUBMISSIONS / "C9_rebuilt.json"))
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="score the public students on the server (uses no submission slot)",
    )
    a = ap.parse_args()
    sub = build(a.shrink, a.exp)
    with open(a.out, "w") as f:
        json.dump(sub, f, indent=1)
    print(f"wrote {a.out} ({len(sub)} students)")
    if a.dry_run:
        from lfm_detector.combine.dryrun import score

        pub = {s: v for s, v in sub.items() if MANIFEST[s]["split"] == "public"}
        print(f"public dry run: {score(pub)[0]:.2f}")


if __name__ == "__main__":
    main()
