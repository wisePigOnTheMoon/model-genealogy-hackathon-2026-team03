"""Heatmaps of the draft submission (predictions/submission.json) before it is sent.

    uv run --no-project --with matplotlib python probes/plot_draft.py

Writes predictions/submission_NNN_draft.png and submission_NNN_draft_changes.png,
where NNN is one past the latest official submission. Submits nothing.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from submission_log import PRED, families, plot_changes, plot_matrix, roster, row_order

sent = sorted(PRED.glob("submission_[0-9][0-9][0-9].json"))
last = sent[-1].stem.split("_")[1]
n = f"{int(last) + 1:03d}"
draft, prev = json.load((PRED / "submission.json").open()), json.load(sent[-1].open())
public, private = roster()
fam = families()
order = row_order(draft, sorted(private))
plot_matrix(draft, order, sorted(public), fam, f"Submission {n} (draft, not sent)", PRED / f"submission_{n}_draft.png")
plot_changes(prev, draft, order, fam, f"Submission {n} draft: change since {last} (private students)",
             PRED / f"submission_{n}_draft_changes.png")
changed = sum(draft[s] != prev.get(s) for s in draft)
print(f"wrote submission_{n}_draft.png and _draft_changes.png; {changed} students differ from {last}")
