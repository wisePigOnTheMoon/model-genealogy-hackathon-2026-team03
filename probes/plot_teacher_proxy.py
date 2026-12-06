"""Plot the teacher-proxy scores of the labelled public students: one strip per student x capability.

    uv run --no-project --with matplotlib --with numpy python probes/plot_teacher_proxy.py
"""
import glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
CAP = {"gsm8k": "math", "math500": "math", "gpqa": "reasoning", "hle": "reasoning", "ifeval": "IF", "ifbench": "IF", "bfcl": "agentic", "tau": "agentic"}
FAMILY = {"378bfb1c": "Gemma 12B", "d0f25bd6": "Gemma 12B", "d3b3835d": "Gemma 31B", "fc7a68f0": "Gemma 31B",
          "397bf05a": "gpt_oss", "5ea7dcfd": "gpt_oss", "fe289b95": "Llama-arch"}
BLUE, GREY, INK, SUB = "#257de0", "#b9b9b9", "#191919", "#666666"

G = {}
for f in glob.glob(str(HERE.parent / "results/teacher_proxy/*.t0.0.jsonl")):
    by = defaultdict(list)
    for line in open(f):
        r = json.loads(line)
        by[CAP[r["benchmark"]]].append([r["base"] - r[t] for t in T])
    G[Path(f).name[:8]] = np.array([np.mean(by[c], axis=0) for c in CAPS])
ctrl = np.mean([G["1332faaf"], G["f1321ca9"]], axis=0)
KEYS = {}
for f in glob.glob("/home/team03/hf-cache/models--henryac--*/snapshots/*/answer_key.json"):
    k = json.load(open(f))["token_ground_truth"]
    KEYS[f.split("--")[2][:8]] = {c: {t for t, v in k[c].items() if v > 0} for c in CAPS}

order = list(FAMILY)
fig, axes = plt.subplots(len(order), 4, figsize=(15, 9.5), sharex=True)
pos, neg, hit1, hit2, cells = [], [], 0, 0, 0
for i, s in enumerate(order):
    A = G[s] - ctrl
    A = A - A.mean(axis=1, keepdims=True)
    for j, c in enumerate(CAPS):
        ax = axes[i, j]
        true = KEYS[s][c]
        rank = list(np.argsort(-A[j]))
        for k, t in enumerate(T):
            is_true = t in true
            (pos if is_true else neg).append(A[j, k])
            ax.scatter(A[j, k], 0, s=90 if is_true else 45, color=BLUE if is_true else GREY, zorder=3 if is_true else 2,
                       edgecolor="white", linewidth=1.2)
            if is_true or k == rank[0]:
                ax.annotate(t, (A[j, k], 0), xytext=(0, 9 if is_true else -15), textcoords="offset points", ha="center",
                            fontsize=8.5, color=INK if is_true else SUB)
        if true:
            cells += 1
            hit1 += T[rank[0]] in true
            hit2 += bool({T[rank[0]], T[rank[1]]} & true)
        else:
            ax.text(0.98, 0.9, "no teacher", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=SUB)
        ax.axvline(0, color="#e3e3e3", lw=1, zorder=1)
        ax.set_ylim(-1, 1); ax.set_yticks([])
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#cfcfcf"); ax.tick_params(colors=SUB, labelsize=8)
        if i == 0: ax.set_title(c, fontsize=11, color=INK, pad=10)
        if j == 0: ax.set_ylabel(f"{s}\n{FAMILY[s]}", rotation=0, ha="right", va="center", fontsize=9, color=INK, labelpad=8)
auc = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
fig.suptitle("Teacher-proxy test on the 7 labelled students: does the true teacher's shadow like the student's own writing best?",
             fontsize=13, color=INK, x=0.02, ha="left", y=0.985)
fig.text(0.02, 0.925, f"Each dot is one teacher. Blue = true teacher per the answer key, grey = other teachers; the grey name is the top-ranked teacher when it is wrong.\n"
         f"AUC {auc:.2f}  |  top pick is a true teacher in {hit1} of {cells} cells, top two in {hit2} of {cells}  (chance: about 1 in 8)", fontsize=9.5, color=SUB)
fig.text(0.5, 0.012, "Loss drop under the teacher's shadow on the student's generations, minus the untrained students, centred within the capability (nats per token; right = more like that teacher)",
         ha="center", fontsize=9, color=SUB)
fig.tight_layout(rect=(0, 0.025, 1, 0.92))
out = HERE.parent / "results/plots/teacher_proxy_public.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor="white")
print(out, f"auc={auc:.3f} top1={hit1}/{cells} top2={hit2}/{cells}")
