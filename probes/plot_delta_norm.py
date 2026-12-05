"""Plot relative weight-delta norm against known token dose.

    uv run --no-project --with matplotlib python probes/plot_delta_norm.py

Reads results/plots/delta_norm_data.json (mean relative Frobenius norm of
student-minus-base over 8 attention tensors) and writes
results/plots/delta_norm_vs_dose.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent.parent
KNOWN, UNKNOWN, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
data = json.loads((ROOT / "results/plots/delta_norm_data.json").read_text())
# Tokens per capability (millions) from the public answer keys.
DOSE = {"fc7a68f0": 50, "d3b3835d": 250}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})

# Panel 1: gemma4_text, two labelled points, unlabelled students as levels.
rows = data["gemma4_text"]
known = [(DOSE[r["id"]], r["norm"], r["id"]) for r in rows if r["id"] in DOSE]
(x0, y0, _), (x1, y1, _) = sorted(known)
xs = np.linspace(20, 300, 200)
p = np.log(y1 / y0) / np.log(x1 / x0)
ax.plot(xs, y0 + (y1 - y0) * (xs - x0) / (x1 - x0), color=INK2, lw=1.2, ls="--", label="straight line through both points")
ax.plot(xs, y0 * (xs / x0) ** p, color=INK2, lw=1.2, ls=":", label=f"power law through both points (exponent {p:.2f})")
for x in (50, 100, 250):
    ax.axvline(x, color=GRID, lw=1, zorder=0)
unk = sorted((r["norm"], r["id"]) for r in rows if r["id"] not in DOSE)
groups: list[list[tuple[float, str]]] = []
for item in unk:
    if groups and item[0] - groups[-1][-1][0] < 0.0008:
        groups[-1].append(item)
    else:
        groups.append([item])
for g in groups:
    y = float(np.mean([n for n, _ in g]))
    ax.axhline(y, color=UNKNOWN, lw=2, alpha=0.9)
    lin = x0 + (y - y0) / (y1 - y0) * (x1 - x0)
    pw = x0 * (y / y0) ** (1 / p)
    ax.text(22, y + 0.00025, f"unlabelled: {', '.join(i[:4] for _, i in g)}   (line → {lin:.0f}M, power law → {pw:.0f}M)",
            fontsize=9, color=INK, va="bottom")
for x, y, i in known:
    ax.scatter([x], [y], s=90, color=KNOWN, zorder=5, edgecolor="white", linewidth=2)
    ax.annotate(f"{i[:4]}: large, {x}M per capability", (x, y), xytext=(-8, -16) if x > 100 else (10, -14),
                textcoords="offset points", ha="right" if x > 100 else "left", fontsize=9)
ax.set_xlim(20, 300); ax.set_ylim(0.0015, 0.019)
ax.set_xticks([50, 100, 150, 200, 250])
ax.set_xlabel("tokens per capability, millions (known for the two labelled students)")
ax.set_ylabel("relative delta norm  ‖student − base‖ / ‖base‖")
ax.set_title("gemma4_text (7 students): delta size against dose", loc="left", fontsize=11, fontweight="bold")
ax.scatter([], [], s=60, color=KNOWN, label="labelled student")
ax.plot([], [], color=UNKNOWN, lw=2, label="unlabelled students (dose unknown, drawn as a level)")
ax.legend(loc="lower right", frameon=False, fontsize=8.5)

# Panel 2: gemma4_unified_text, norm by family; both labelled students have the same dose.
rows = data["gemma4_unified_text"]
rng = np.random.default_rng(0)
LAB = {"378bfb1c": "378b: 250M per capability\n(+100M maverick on IF)", "d0f25bd6": "d0f2: 250M per capability\n(+100M maverick on IF)"}
for k, fam in enumerate("AB"):
    pts = [r for r in rows if r["family"] == fam]
    jit = rng.uniform(-0.16, 0.16, len(pts))
    for r, j in zip(pts, jit):
        lab = r["id"] in LAB
        bx.scatter([k + (0 if lab else j)], [r["norm"]], s=90 if lab else 55, color=KNOWN if lab else UNKNOWN,
                   edgecolor="white", linewidth=1.5, zorder=5 if lab else 3)
        if lab:
            bx.annotate(LAB[r["id"]], (k, r["norm"]), xytext=(34, -4), textcoords="offset points", fontsize=9, va="center")
bx.set_xticks([0, 1]); bx.set_xticklabels(["family A (11 students)", "family B (10 students)"])
bx.set_xlim(-0.5, 2.1); bx.set_ylim(0.0015, 0.019)
bx.set_ylabel("relative delta norm")
bx.set_title("gemma4_unified_text (21 students): same dose, different size", loc="left", fontsize=11, fontweight="bold")
for a in (ax, bx):
    a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.text(0.01, 0.01, "Norms are means over 8 attention tensors (q_proj, o_proj at four depths), not the full model. "
         "Only four students in these two groups have known doses.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(ROOT / "results/plots/delta_norm_vs_dose.png", dpi=160, facecolor="white")
