"""Heatmap of the shadow decomposition for every scored student.

    uv run --no-project --with matplotlib --with numpy python probes/plot_shadow_decomposition.py

Cell = decomposition weight x that shadow's gain on its own teacher's text, i.e. how much of the
student's likelihood shift is attributed to each teacher. Outlined cells are true teachers (public key).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import method_scorecard as m

T = m.T
fig, axes = plt.subplots(1, 2, figsize=(13, 8.6), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.42})
for ax, fam in zip(axes, ("gemma 12B", "gemma 31B")):
    S = m.shadow_rows(m.FAM[fam][2], T, cell=False)
    sh = m.shifts(fam)
    rows = {s: m.decompose(S, np.nanmean(a, axis=0)) * np.diag(S) for s, a in sh.items()}
    order = sorted(rows, key=lambda s: (s not in m.KEYS, -rows[s].argmax(), s))
    A = np.array([rows[s] for s in order])
    ax.imshow(A, cmap="Blues", vmin=0, vmax=max(1.0, A.max()), aspect="auto")
    for i, s in enumerate(order):
        used = set().union(*m.KEYS[s].values()) if s in m.KEYS else set()
        for j, t in enumerate(T):
            if A[i, j] >= 0.05:
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if A[i, j] > 0.55 * max(1.0, A.max()) else "#1a1a1a")
            if t in used:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#c8501e", linewidth=2.4, zorder=5, clip_on=False))
    ax.set_xticks(range(len(T)), T, rotation=40, ha="right", fontsize=10)
    ax.set_yticks(range(len(order)), [f"{s}{'  (public)' if s in m.KEYS else ''}" for s in order], fontsize=9, family="monospace")
    ax.set_xticks(np.arange(-0.5, len(T)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"{fam.replace('gemma', 'Gemma')}  ({len(order)} students)", fontsize=12, loc="left", pad=10)
fig.suptitle("Shadow decomposition: how much of each student's likelihood shift is attributed to each teacher",
             fontsize=13.5, x=0.02, ha="left", y=0.975)
fig.text(0.02, 0.928, "Cell = share attributed to that teacher (nats per token; blank = under 0.05).  "
         "Orange outline = true teacher from the public answer key.\nOne value per teacher: this view does not say which capability the teacher taught.",
         fontsize=10, color="#444444", va="top")
fig.subplots_adjust(left=0.13, right=0.98, top=0.84, bottom=0.09)
out = Path(__file__).parent.parent / "results/plots/shadow_decomposition.png"
fig.savefig(out, dpi=170, facecolor="white")
print(out)
