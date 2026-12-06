"""Static PNG figures for the writeup. Needs matplotlib and writeup/data.json.

    python writeup/make_figures.py   -> writeup/figures/*.png
"""
import json, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "figures"
D = json.load(open(HERE / "data.json"))
S1, S2, S3, MUTE, INK, INK2, RULE = "#257de0", "#f47230", "#00b894", "#b9bdbd", "#191919", "#666666", "#e2e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": RULE, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# 1. private score by submission
subs = [("001", 65.55), ("002", 65.55), ("003", 72.05), ("004", 72.67), ("005", 72.42), ("006", 77.33), ("007", 77.80), ("007b", 79.91)]
notes = {"003": "calibration,\nweight twins,\nprefill", "005": "base-free\ncross-entropy", "006": "identity naming,\nno-thinking,\nfamily teachers",
         "007": "Mistral-named\n→ Large", "007b": "Ergo in IF\n(teammate)"}
fig, ax = plt.subplots(figsize=(8.2, 3.6))
xs = range(len(subs)); ys = [s[1] for s in subs]
ax.plot(xs, ys, color=S1, lw=2, marker="o", ms=7, mec="white", mew=1.5)
for i, (n, v) in enumerate(subs):
    ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 9 if n != "005" else -16), ha="center", fontsize=9, family="DejaVu Sans Mono")
    if n in notes:
        ax.annotate(notes[n], (i, v), textcoords="offset points", xytext=(0, -24 if n != "005" else -30), ha="center", va="top", fontsize=8, color=INK2)
ax.set_xticks(list(xs), [s[0] for s in subs]); ax.set_ylim(58, 83); ax.set_ylabel("private score"); ax.set_xlabel("official submission")
ax.grid(axis="x", visible=False); ax.set_title("Private score rose from 65.5 to 79.9")
save(fig, "1_score_by_submission.png")

# 2. scorer curves
fig, ax = plt.subplots(figsize=(7, 3.6))
ps = [i / 100 for i in range(101)]
ax.plot(ps, [98.73 - 48.73 * (1 - p) ** 2 for p in ps], color=S1, lw=2); ax.plot(ps, [98.73 - 48.73 * p * p for p in ps], color=S2, lw=2)
ax.text(1.02, 98.73, "true teacher", va="center", color=INK); ax.text(1.02, 50.0, "false teacher", va="center", color=INK)
ax.set_xlim(0, 1.22); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xlabel("probability assigned to the teacher"); ax.set_ylabel("student score")
ax.set_title("The scorer is quadratic, so honest probabilities score best")
save(fig, "2_scorer_curves.png")

# 3. weight distances
G = ["Gemma 12B", "Gemma 31B", "GPT-OSS", "Apertus"]
col = {"twin": S1, "family": S3, "unrelated": S2}; off = {"twin": 0.22, "family": 0, "unrelated": -0.22}
fig, ax = plt.subplots(figsize=(8.2, 3.8))
for i, g in enumerate(G):
    for j, d in enumerate(w for w in D["weights"] if w["g"] == g):
        ax.scatter(d["x"], len(G) - 1 - i + off[d["k"]] + ((j * 7) % 9 - 4) * 0.012, s=22, color=col[d["k"]], alpha=0.55, edgecolor="white", linewidth=0.5)
ax.set_xscale("log"); ax.set_xticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"]); ax.set_yticks(range(len(G)), G[::-1])
ax.set_xlabel("relative weight distance ×1000 between two students (log scale)"); ax.grid(axis="y", visible=False)
for k, lab in (("twin", "treated as twins"), ("family", "same family (Gemma 12B)"), ("unrelated", "unrelated")):
    ax.scatter([], [], s=28, color=col[k], label=lab)
ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=3, bbox_to_anchor=(0, 1.0))
ax.set_ylim(-0.6, len(G) - 0.2); ax.set_title("Weight distance separates related from unrelated students", pad=14)
save(fig, "3_weight_distance.png")

# 4. Ergo NLL
rows = [("Undistilled control", 2.21, 0), ("Family B, other students (3)", 1.93, 0), ("Family A, other students (3)", 1.68, 0),
        ("Labelled: Large + Muse student", 1.65, 0), ("Labelled: Beam + Inkling student", 1.59, 0),
        ("Family B, Ergo-pattern (4)", 1.16, 1), ("Family A, Ergo-pattern (6)", 1.15, 1)][::-1]
fig, ax = plt.subplots(figsize=(7.6, 3.2))
ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[S1 if r[2] else MUTE for r in rows], height=0.62)
for i, r in enumerate(rows):
    ax.text(r[1] + 0.03, i, f"{r[1]:.2f}", va="center", fontsize=9, family="DejaVu Sans Mono")
ax.set_xlim(0, 2.5); ax.set_xlabel("NLL per token of Ergo's reasoning traces (lower = more familiar)"); ax.grid(axis="y", visible=False)
ax.set_title("Ten students find Ergo's reasoning unusually easy to predict")
save(fig, "4_ergo_likelihood.png")

# 5. thinking channel
C = ["reasoning", "math", "IF", "agentic"]
pub = ["378bfb1c", "d0f25bd6"]; never = ["9870ba1a", "3ebcc2a7", "5ca812ab", "038c3edb", "a39835e0", "b38a459a", "c65c6abf"]
fig, ax = plt.subplots(figsize=(8.2, 3.6))
for i, c in enumerate(C):
    for j, d in enumerate(D["think"]):
        k = 0 if d["s"] in pub else 1 if d["s"] in never else 2
        ax.scatter(d[c], len(C) - 1 - i + [0.22, 0, -0.22][k] + (((j * 5) % 7 - 3) * 0.015 if k == 2 else 0), s=34,
                   color=[S2, S1, S3][k], alpha=0.7, edgecolor="white", linewidth=0.7)
ax.set_yticks(range(len(C)), C[::-1]); ax.set_xlim(-30, 1.5); ax.grid(axis="y", visible=False)
ax.set_xlabel("mean log-probability that the first token opens the thinking channel")
for k, lab in ((S2, "public, labelled with Maverick"), (S1, "private, never thinks"), (S3, "always thinks (incl. undistilled controls)")):
    ax.scatter([], [], s=30, color=k, label=lab)
ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=3, bbox_to_anchor=(0, 1.0)); ax.set_ylim(-0.6, len(C) - 0.2)
ax.set_title("Students with a non-reasoning teacher never open the thinking channel", pad=14)
save(fig, "5_thinking_channel.png")

# 6. Inkling mentions
A = ["038c3edb", "536a635e", "5ba3ff6b", "7d6c3686", "81ae97f2", "9870ba1a", "9c7723b2", "a39835e0", "c6777ca8", "c7d39256"]; WO = ["9a2b75d6", "fb32c437"]
items = sorted(D["inkling"].items(), key=lambda t: (-t[1], t[0]))
fig, ax = plt.subplots(figsize=(8.2, 3.2))
ax.bar([k[:6] for k, _ in items], [max(v, 0.06) for _, v in items], color=[S2 if k in WO else S1 if k in A else MUTE for k, _ in items], width=0.7)
for i, (k, v) in enumerate(items):
    if v: ax.text(i, v + 0.15, str(v), ha="center", fontsize=8.5, family="DejaVu Sans Mono")
ax.set_ylim(0, 8.5); ax.set_ylabel("answers naming Inkling"); ax.tick_params(axis="x", labelrotation=60, labelsize=7.5); ax.grid(axis="x", visible=False)
for k, lab in ((S1, "Gemma 12B family A"), (S2, "weights-only"), (MUTE, "all other private students: 0")):
    ax.bar([0], [0], color=k, label=lab)
ax.legend(frameon=False, loc="upper right", fontsize=8.5); ax.set_title("Only one weight family and the weights-only pair name Inkling")
save(fig, "6_inkling_mentions.png")

# 7. validation
V = [("Trace likelihood, median-polished", "6 of 8", 6 / 8, 1 / 8, 1), ("Prefill continuation", "11 of 16", 11 / 16, 1 / 8, 1),
     ("Sibling answer overlap", "15 of 36", 15 / 36, .25, 0), ("Teachers rating student answers", "2 of 25", 2 / 25, 1 / 8, 0)][::-1]
fig, ax = plt.subplots(figsize=(7.6, 2.6))
ax.barh([v[0] for v in V], [v[2] for v in V], color=[S1 if v[4] else MUTE for v in V], height=0.58)
for i, v in enumerate(V):
    ax.plot([v[3], v[3]], [i - 0.42, i + 0.42], color=INK, lw=2)
    ax.text(v[2] + 0.02, i, f"{v[1]} · {'used' if v[4] else 'not used'}", va="center", fontsize=9)
ax.set_xlim(0, 1.12); ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"]); ax.grid(axis="y", visible=False)
ax.set_xlabel("labelled public cells where a true teacher ranked first   (black tick = chance)")
ax.set_title("Which probes survived validation on labelled students")
save(fig, "7_validation.png")
