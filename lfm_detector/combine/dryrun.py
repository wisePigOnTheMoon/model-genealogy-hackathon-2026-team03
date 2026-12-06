"""Dry-run scoring against the challenge server (uses no submission slot).

from dryrun import score
score({student_full_id: {capability: {teacher: prob}}})   # -> (public_score, per-student scores)
"""

import json
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://llmgenealogy.com/v1/submissions?dry_run=true"
KEY_FILE = Path(__file__).resolve().parent.parent / ".team_api_key"


def score(predictions: dict) -> tuple[float, dict]:
    body = json.dumps(predictions, allow_nan=False).encode()
    req = Request(
        URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "ModelGenealogyStarter/0.1.0",
        },
    )
    req.add_unredirected_header(
        "Authorization", f"Bearer {KEY_FILE.read_text().strip()}"
    )
    with urlopen(req, timeout=60) as r:
        res = json.load(r)
    return res["public_score"], res["public_student_scores"]


def from_frame(df, col: str, squash: bool = True) -> dict:
    """Cell scores (sid, cap, t, col) -> prediction dict with probabilities in [0, 1] (rank-preserving)."""
    import numpy as np

    v = df[col].to_numpy(dtype=float)
    v = np.nan_to_num(v, nan=np.nanmin(v))
    if squash:  # global rank -> (0, 1): AUC only needs the order
        v = (v.argsort().argsort() + 0.5) / len(v)
    out = {}
    for sid, cap, t, p in zip(df.sid, df.cap, df.t, v):
        out.setdefault(f"henryac/{sid}", {}).setdefault(cap, {})[t] = float(p)
    return out
