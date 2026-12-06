"""Encode calibrated per-cell probabilities for submission.

Dry-run findings (public students, model cells from loso_eval.cells("")):
  raw p 82.57 | p^0.5 83.62 | p^0.6 83.90 | p^0.7 83.76 | p^0.8 83.43 | p^1.5 80.35 | p^2 78.54
  amount dicts {"mean": k*p} are catastrophic (~48): any amount dict, even mean=1, is read as a
  substantial positive (control with all mean=1 -> 78.7, same as p~0.5). Do NOT submit dicts for
  uncertain cells. Probabilities are scored Brier-like (penalty ~ p^2 on negatives) plus a
  teacher-level term (a false positive on a teacher not otherwise used costs ~7x more than one on
  a teacher already used by the student).
"""

ALPHA = 0.65  # plateau 0.5-0.8 all beat raw p; 1 parameter, label-free


def encode_value(p: float, alpha: float = ALPHA) -> float:
    p = min(1.0, max(0.0, float(p)))
    return p**alpha


def encode_student(cells: dict, alpha: float = ALPHA) -> dict:
    """cells: {cap: {teacher: p}} -> {cap: {teacher: submitted probability}}"""
    return {
        cap: {t: encode_value(p, alpha) for t, p in d.items()}
        for cap, d in cells.items()
    }
