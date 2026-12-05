"""Plot shadow-student signatures and the students' decomposition onto them.

    uv run --no-project --with matplotlib python probes/plot_shadow.py

Reads results/plots/shadow_signatures.json, writes shadow_signatures.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).parent.parent
INK, INK2 = "#191919", "#666666"
DIV = LinearSegmentedColormap.from_list("div", ["#b3470f", "#f47230", "#efefef", "#338ced", "#0e3d7e"])
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
# Weight-delta sub-clusters from delta_matrix (family letter + group), used only to order rows.
GROUP = {"038c3edb": "A1", "a39835e0": "A1", "378bfb1c": "A2", "9870ba1a": "A2", "c6777ca8": "A3",
         "536a635e": "A4", "5ba3ff6b": "A4", "c7d39256": "A4", "7d6c3686": "A5", "81ae97f2": "A5", "9c7723b2": "A5",
         "3ebcc2a7": "B1", "5ca812ab": "B1", "d0f25bd6": "B1", "b38a459a": "B2", "c65c6abf": "B2",
         "7bb2dbb1": "B3", "fa705e29": "B4", "db5bb7db": "B5", "e1242b3c": "B5", "fcc75b6a": "B5"}

d = json.loads((ROOT / "results/plots/shadow_signatures.json").read_text())
T = d["teachers"]
S = np.array(d["signature"]) * 100
sids = sorted(d["student_weights"], key=lambda s: (GROUP.get(s, "Z"), s))
W = np.array([d["student_weights"][s] for s in sids]) * 100

fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 9.5), gridspec_kw={"width_ratios": [1, 1.05]})
v = float(np.abs(S).max())
ax.imshow(S, cmap=DIV, vmin=-v, vmax=v)
for i in range(len(T)):
    for j in range(len(T)):
        ax.text(j, i, f"{S[i, j]:.0f}", ha="center", va="center", fontsize=10, color="#ffffff" if abs(S[i, j]) / v > 0.6 else INK)
ax.set_xticks(range(len(T))); ax.set_xticklabels(T, rotation=45, ha="right", color=INK2)
ax.set_yticks(range(len(T))); ax.set_yticklabels(T, color=INK2)
ax.set_xlabel("teacher whose held-out text is scored", color=INK2)
ax.set_ylabel("teacher the shadow was trained on", color=INK2)
ax.set_title("Shadow signatures: loss drop relative to the average shadow\n(hundredths of a nat per token, after 4 passes)",
             loc="left", fontsize=11, fontweight="bold", color=INK)

bx.imshow(W, cmap=BLUES, vmin=0, vmax=float(W.max()), aspect="auto")
for i, s in enumerate(sids):
    true = set(d["labelled"].get(s, []))
    for j, t in enumerate(T):
        bx.text(j, i, f"{W[i, j]:.0f}{'★' if t in true else ''}", ha="center", va="center", fontsize=9,
                color="#ffffff" if W[i, j] / W.max() > 0.55 else INK)
    if i and GROUP[sids[i]] != GROUP[sids[i - 1]]:
        bx.axhline(i - 0.5, color="#ffffff", lw=3 if GROUP[sids[i]][0] != GROUP[sids[i - 1]][0] else 1.5)
fam_break = next(i for i, s in enumerate(sids) if GROUP[s][0] == "B")
bx.axhline(fam_break - 0.5, color=INK2, lw=1.2)
bx.set_xticks(range(len(T))); bx.set_xticklabels(T, rotation=45, ha="right", color=INK2)
bx.set_yticks(range(len(sids)))
bx.set_yticklabels([f"{GROUP[s]}  {s[:4]}{'  (labelled)' if s in d['labelled'] else ''}" for s in sids], color=INK2, fontsize=9)
bx.set_title("Each real student as a mix of the signatures\n(non-negative weights × 100; ★ = true teacher from the answer key)",
             loc="left", fontsize=11, fontweight="bold", color=INK)
for a in (ax, bx):
    a.tick_params(length=0)
    for sp in a.spines.values():
        sp.set_visible(False)
fig.text(0.01, 0.01, "Shadows: low-rank adapters on the Gemma-unified base, trained on one teacher's responses to 50 prompts and scored on the other 50. "
         "Students: gemma4_unified_text, rows ordered by weight-delta family (A/B) and sub-group.\n"
         "Student profiles are taken relative to the median student, so a teacher most students share would be under-counted. Only two students here have answer keys.",
         fontsize=8.5, color=INK2, va="bottom")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(ROOT / "results/plots/shadow_signatures.png", dpi=150, facecolor="white")
