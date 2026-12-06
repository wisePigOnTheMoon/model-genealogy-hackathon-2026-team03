"""Leave-one-student-out heatmap for the fine-tuned LFM3 teacher classifier.

    python writeup/make_classifier_figure.py   -> writeup/figures/8_classifier_leave_one_out.png
"""
import json, os
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

SRC = Path("/home/team03/kevin/lfm_detector")
OUT = Path(__file__).parent / "figures"
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
TL = ["Large", "Beam", "Inkling", "Muse", "Ergo", "Maverick", "Large 3", "Nemotron"]
C = ["reasoning", "math", "IF", "agentic"]
FAM = {"378bfb1c": "Gemma 12B", "d0f25bd6": "Gemma 12B", "1332faaf": "Gemma 12B", "d3b3835d": "Gemma 31B", "fc7a68f0": "Gemma 31B",
       "f1321ca9": "Gemma 31B", "397bf05a": "GPT-OSS", "5ea7dcfd": "GPT-OSS", "fe289b95": "Apertus"}
ORDER = ["378bfb1c", "d0f25bd6", "1332faaf", "d3b3835d", "fc7a68f0", "f1321ca9", "397bf05a", "5ea7dcfd", "fe289b95"]
keys = {k[:8]: v for k, v in json.load(open(SRC / "public_keys.json")).items()}

rows, labels, truth, breaks = [], [], [], []
hit = tot = 0
for sid in ORDER:
    agg = defaultdict(list)
    for line in open(SRC / f"loso_{sid}.jsonl"):
        r = json.loads(line)
        agg[r["cap"]].append([r["p"][t] for t in T])
    for c in C:
        m = [sum(x[i] for x in agg[c]) / len(agg[c]) for i in range(len(T))]
        rows.append(m); labels.append(f"{sid[:6]} · {c}"); truth.append(keys[sid][c])
        if keys[sid][c]:
            tot += 1; hit += T[max(range(len(T)), key=lambda i: m[i])] in keys[sid][c]
    breaks.append(len(rows))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 200, "savefig.bbox": "tight"})
cmap = LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#9cc3f2", "#257de0", "#0d3f86"])
fig, ax = plt.subplots(figsize=(6.4, 10.2))
im = ax.imshow(rows, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i, m in enumerate(rows):
    for j, v in enumerate(m):
        if v >= 0.15:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else "#191919")
    for t in truth[i]:
        ax.add_patch(Rectangle((T.index(t) - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#191919", linewidth=1.6))
for b in breaks[:-1]:
    ax.axhline(b - 0.5, color="white", linewidth=3)
ax.set_xticks(range(len(T)), TL, rotation=40, ha="left"); ax.xaxis.tick_top()
ax.set_yticks(range(len(rows)), labels, fontsize=7.5, family="DejaVu Sans Mono")
prev = 0
for sid, b in zip(ORDER, breaks):
    ax.text(len(T) - 0.3, (prev + b - 1) / 2, FAM[sid], va="center", fontsize=8, color="#666666"); prev = b
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.025, pad=0.02); cb.set_label("mean classifier probability over the held-out student's answers", fontsize=8); cb.outline.set_visible(False)
fig.suptitle(f"Held-out public students: the classifier puts a true teacher first in {hit} of {tot} labelled cells", x=0.02, y=0.955, ha="left", fontsize=10.5, fontweight="bold")
fig.text(0.02, 0.935, "Each row is one capability of a student the classifier never saw in training. Outlined cells are the true teachers; rows with no outline have none.", fontsize=7.5, color="#666666", ha="left")
fig.savefig(OUT / "8_classifier_leave_one_out.png", facecolor="white"); print("wrote", hit, tot)
