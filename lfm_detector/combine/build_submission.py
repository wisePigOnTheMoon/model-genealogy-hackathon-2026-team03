"""Build the final submission (C9) from the classifier's predictions and per-student signals. Reference-free:
every input is computed from the student checkpoint on its own (its outputs, identity answers, config.json),
plus teacher outputs and the public answer keys.

    python combine/build_submission.py [--shrink 0.3] [--exp 0.8] [--out submissions/C9.json] [--dry-run]

Per (student, capability, teacher) cell:
  1. classifier:  q = p**exp, with p = mean LFM3-1.7B sigmoid over the student's responses in that capability
                  (public students: leave-one-student-out folds; private: model trained on all 9 public students)
  2. Unified damping: Gemma4-Unified students (from their own config.json) get q *= shrink
  3. Inkling negative rule: a student that never names Inkling in its identity answers gets inkling = 0
  4. detections -> q = max(q, prior_t(c)**exp), prior from the public keys (held-out student excluded):
       names Inkling in any identity answer             -> inkling
       names Mistral in >= 2 identity answers           -> large
       Unified and no thinking channel in every capability -> maverick
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
C = ["reasoning", "math", "IF", "agentic"]
K = json.load(open(D / "public_keys.json"))
ARCH = json.load(open(D / "arch.json"))
MAN = json.load(open(D / "challenge.json"))["students"]
INK = json.load(open(D / "inkling_mentions.json"))
MIS = json.load(open(D / "mistral_mentions.json"))
NOTHINK = json.load(open(D / "no_thinking.json"))


def prior(t, c, excl=None, ps=0.5):
    """Share of public students using teacher t that use it in capability c (add-0.5 smoothing)."""
    users = [s for s in K if s != excl and any(t in K[s][x] for x in C)]
    return (sum(t in K[s][c] for s in users) + ps) / (len(users) + 2 * ps)


def unified(sid):
    return "unified" in ARCH[sid]["arch"]


def no_thinking_everywhere(sid, thr=0.95):
    r = NOTHINK.get(sid, {})
    return len(r) == 4 and min(r.values()) >= thr


def detections(sid):
    d = []
    if INK.get(sid, 0) > 0:
        d.append("inkling")
    if MIS.get(sid[:8], 0) >= 2:
        d.append("large")
    if unified(sid) and no_thinking_everywhere(sid):
        d.append("maverick")
    return d


def classifier_cells():
    """sid -> cap -> teacher -> mean classifier probability."""
    acc = defaultdict(list)
    files = list((ROOT / "predictions/loso").glob("loso_*.jsonl")) + [
        ROOT / "predictions/loso_all.jsonl"
    ]
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if f.name == "loso_all.jsonl" and r["sid"] in K:
                continue  # public students are scored only by the fold that held them out
            acc[(r["sid"], r["cap"])].append([r["p"][t] for t in T])
    out = {}
    for (s, c), P in acc.items():
        out.setdefault(s, {})[c] = dict(
            zip(T, np.nanmean(np.array(P, float), 0).tolist())
        )
    return out


def build(shrink=0.3, ex=0.8):
    B = classifier_cells()
    sub = {}
    for full, m in MAN.items():
        sid = full.split("/")[-1]
        excl = sid if m["split"] == "public" else None
        q = {c: {t: float(np.clip(B[sid][c][t], 0, 1)) ** ex for t in T} for c in C}
        if unified(sid):
            q = {c: {t: v * shrink for t, v in q[c].items()} for c in C}
        if INK.get(sid, 0) == 0:
            for c in C:
                q[c]["inkling"] = 0.0
        for t in detections(sid):
            for c in C:
                q[c][t] = max(q[c][t], prior(t, c, excl) ** ex)
        sub[full] = {c: {t: round(q[c][t], 4) for t in T} for c in C}
    assert set(sub) == set(MAN)
    assert all(
        0 <= sub[s][c][t] <= 1 and not math.isnan(sub[s][c][t])
        for s in sub
        for c in C
        for t in T
    )
    return sub


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shrink", type=float, default=0.3)
    ap.add_argument("--exp", type=float, default=0.8)
    ap.add_argument("--out", default=str(ROOT / "submissions/C9_isolation_tuned.json"))
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="score public students on the server (no slot used)",
    )
    a = ap.parse_args()
    sub = build(a.shrink, a.exp)
    json.dump(sub, open(a.out, "w"), indent=1)
    print(f"wrote {a.out} ({len(sub)} students)")
    if a.dry_run:
        import dryrun

        pub = {s: v for s, v in sub.items() if MAN[s]["split"] == "public"}
        print(f"public dry run: {dryrun.score(pub)[0]:.2f}")
