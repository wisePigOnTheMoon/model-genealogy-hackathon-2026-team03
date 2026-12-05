"""Per-capability shadow decomposition of the Gemma 12B students (larger shadows), as a heatmap.

    uv run --no-project --with matplotlib --with numpy python probes/plot_shadow_v2.py

One panel per capability. Cell = share of the student's likelihood shift on that capability's text
attributed to each teacher. Orange outline = true teacher (public key). Dot = the top teacher in the
team's submission 003 for that private student and capability.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import method_scorecard as m
import shadow_v2_predict as v

T, C = m.T, m.CAPS
sh = v.shares()
ids = m.full_ids()
sub = json.load(open("/home/team03/model-genealogy/predictions/submission_003.json"))
lead = {s: T[int(np.argmax(P[:3].sum(axis=0)))] for s, P in sh.items()}
order = sorted(sh, key=lambda s: (s not in m.KEYS, T.index(lead[s]), s))
vmax = 1.2
fig, axes = plt.subplots(1, 4, figsize=(17.5, 9.2), sharey=True, gridspec_kw={"wspace": 0.05})
for c, (ax, cap) in enumerate(zip(axes, C)):
    A = np.array([sh[s][c] for s in order])
    ax.imshow(A, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    for i, s in enumerate(order):
        for j, t in enumerate(T):
            if A[i, j] >= 0.1:
                ax.text(j, i, f"{A[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if A[i, j] > 0.6 * vmax else "#1a1a1a")
            if s in m.KEYS and t in m.KEYS[s][cap]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#c8501e", linewidth=2.4, zorder=5, clip_on=False))
        if s not in m.KEYS:
            old = sub[f"henryac/{ids[s]}"].get(cap, {})
            if old and max(old, key=old.get) in T:
                ax.plot(T.index(max(old, key=old.get)) + 0.33, i - 0.3, "o", color="#c8501e", markersize=4.5, zorder=6)
    ax.set_xticks(range(len(T)), T, rotation=45, ha="right", fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, len(T)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    note = "  (unreliable: see note)" if cap == "agentic" else ""
    ax.set_title(f"{cap}{note}", fontsize=12, loc="left", pad=8, color="#888888" if cap == "agentic" else "black")
axes[0].set_yticks(range(len(order)), [f"{s}{'  (public)' if s in m.KEYS else ''}" for s in order], fontsize=9.5, family="monospace")
fig.suptitle("Larger shadows, per capability: which teacher explains each Gemma 12B student's improvement on that capability's text",
             fontsize=14, x=0.02, ha="left", y=0.975)
fig.text(0.02, 0.935, "Cell = share attributed to that teacher (nats per token; blank = under 0.1).   Orange outline = true teacher, public answer key.   "
         "Orange dot = top teacher in the team's submission 003.\n"
         "Agentic shows inkling then muse for almost every student regardless of their other teachers, so that panel should not be trusted.",
         fontsize=10, color="#444444", va="top")
fig.subplots_adjust(left=0.105, right=0.99, top=0.855, bottom=0.085)
out = m.ROOT / "results/plots/shadow_v2_per_capability.png"
fig.savefig(out, dpi=160, facecolor="white")
print(out)
