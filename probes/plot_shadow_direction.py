"""Heatmaps of student-vs-shadow weight-update cosine.

    uv run --no-project --with matplotlib python probes/plot_shadow_direction.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from plot_shadow import GROUP

ROOT = Path(__file__).parent.parent
INK, INK2 = "#191919", "#666666"
DIV = LinearSegmentedColormap.from_list("div", ["#b3470f", "#f47230", "#efefef", "#338ced", "#0e3d7e"])
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])

d = json.loads((ROOT / "results/plots/shadow_direction_matrix.json").read_text())
names = d["names"]
ns = sum(not n.startswith("shadow:") for n in names)
T = [n.split(":")[1] for n in names[ns:]]
order = sorted(range(ns), key=lambda i: (GROUP.get(names[i], "Z"), names[i]))
C = np.array(d["cosine"])[np.ix_(order, range(ns, len(names)))] * 1000
R = np.array(d["residual_cosine"])[np.ix_(order, range(ns, len(names)))] * 1000
sids = [names[i] for i in order]
true = {s: ({t for c in k for t in k[c]} if (k := d["keys"][s]) else set()) for s in sids}

fig, axes = plt.subplots(1, 2, figsize=(16, 9.5))
for ax, M, cmap, lo, hi, title in [
    (axes[0], C, BLUES, 0.0, float(C.max()), "Raw: cosine(student update, shadow update) × 1000"),
    (axes[1], R, DIV, -float(np.abs(R).max()), float(np.abs(R).max()),
     "Residual cosine × 1000 (family mean and shadow mean removed)"),
]:
    ax.imshow(M, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
    for i, s in enumerate(sids):
        for j, t in enumerate(T):
            frac = abs(M[i, j]) / hi if cmap is DIV else (M[i, j] - lo) / (hi - lo)
            ax.text(j, i, f"{M[i, j]:.1f}{'★' if t in true[s] else ''}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if frac > 0.6 else INK)
        if i and GROUP[s] != GROUP[sids[i - 1]]:
            ax.axhline(i - 0.5, color="#ffffff", lw=1.5)
            if GROUP[s][0] != GROUP[sids[i - 1]][0]:
                ax.axhline(i - 0.5, color=INK2, lw=1.2)
    ax.set_xticks(range(len(T))); ax.set_xticklabels(T, rotation=45, ha="right", color=INK2)
    ax.set_yticks(range(len(sids)))
    ax.set_yticklabels([f"{GROUP[s]}  {s[:4]}{'  (labelled)' if true[s] else ''}" for s in sids], color=INK2, fontsize=9)
    ax.set_xlabel("shadow trained on this teacher's text", color=INK2)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.text(0.01, 0.01, "gemma4_unified_text. Student update = student minus base; shadow update = trained low-rank adapter, on 8 attention tensors. ★ = true teacher from the answer key.\n"
         "Absolute cosines are tiny (under 0.006) because a small adapter is compared with a full fine-tune; the information is in the differences between students. "
         "The family mean removes whatever a whole family shares.", fontsize=8.5, color=INK2, va="bottom")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(ROOT / "results/plots/shadow_direction_matrix.png", dpi=150, facecolor="white")
