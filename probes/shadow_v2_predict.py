"""Per-capability shadow decomposition for the Gemma 12B students, from the larger shadows (results/shadow_v2).

    python probes/shadow_v2_predict.py

For each student and capability: take the student's likelihood shift on each teacher's held-out text of
that capability (results/llshift_v2, against the 1332faaf base), and find the non-negative mix of the
shadows' shifts on the same text that reproduces it. Share = weight x the shadow's gain on its own
teacher's text. Probability = 0.8 x share / the student's largest share, floor 0.02 (not calibrated).

Writes results/scorecard/shadow_v2_12B.json (every 12B student, blind) and
results/scorecard/submission_003_with_shadow_v2_12B.json (the team's submission 003 with only the
private 12B students replaced).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import method_scorecard as m

T, C = m.T, m.CAPS
m.FAM["v2"] = ("1332faaf", "llshift_v2", "shadow_v2", "gemma4_unified_text")


def shares() -> dict[str, np.ndarray]:
    have = [t for t in T if os.path.exists(m.HERE / f"results/shadow_v2/{t}_factors.pt")]
    idx = [T.index(t) for t in have]
    S = m.shadow_rows("shadow_v2", have, cell=True).reshape(len(have), len(C), len(T))
    out = {}
    for s, shift in m.shifts("v2").items():
        P = np.zeros((len(C), len(T)))
        for c in range(len(C)):
            own = np.array([S[i, c, j] for i, j in enumerate(idx)])
            P[c, idx] = m.decompose(S[:, c, :], shift[c]) * own
        out[s] = P
    return out


def probabilities(P: np.ndarray) -> dict:
    Q = np.clip(0.8 * P / P.max(), 0.02, None)
    return {cap: {t: round(float(Q[c, j]), 3) for j, t in enumerate(T)} for c, cap in enumerate(C)}


def main() -> None:
    ids = m.full_ids()
    sh = shares()
    blind = {f"henryac/{ids[s]}": probabilities(P) for s, P in sh.items()}
    out = m.ROOT / "results/scorecard"
    (out / "shadow_v2_12B.json").write_text(json.dumps(blind, indent=1))
    sub = json.load(open("/home/team03/model-genealogy/predictions/submission_003.json"))
    print(f"{'student':9} " + " ".join(f"{c:>26}" for c in C))
    agree = total = 0
    for s in sorted(sh, key=lambda s: (s not in m.KEYS, s)):
        full = f"henryac/{ids[s]}"
        cells = []
        for c, cap in enumerate(C):
            order = np.argsort(-sh[s][c])[:2]
            mine = "+".join(f"{T[j]} {sh[s][c, j]:.2f}" for j in order if sh[s][c, j] >= 0.1) or "none"
            if s in m.KEYS:
                mark = "ok" if T[order[0]] in m.KEYS[s][cap] else "MISS"
            else:
                old = sub[full].get(cap, {})
                theirs = max(old, key=old.get) if old else "-"
                mark = "=" if theirs == T[order[0]] else f"003:{theirs}"
                agree += theirs == T[order[0]]
                total += 1
            cells.append(f"{mine} [{mark}]")
        print(f"{s:9} " + " ".join(f"{x:>26}" for x in cells) + ("   <- public" if s in m.KEYS else ""))
        if s not in m.KEYS:
            sub[full] = blind[full]
    print(f"\ntop teacher agrees with submission 003 in {agree}/{total} private cells")
    (out / "submission_003_with_shadow_v2_12B.json").write_text(json.dumps(sub, indent=1))


if __name__ == "__main__":
    main()
