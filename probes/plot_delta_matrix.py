"""Heatmaps of the student update-direction matrices.

    uv run --no-project --with matplotlib python probes/plot_delta_matrix.py

Reads results/plots/delta_matrix_<arch>.json, writes delta_matrix_<arch>.png.
"""

import glob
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


def chain(C: np.ndarray) -> list[int]:
    """Greedy ordering: keep appending the unvisited student most similar to the last one."""
    order, left = [0], set(range(1, len(C)))
    while left:
        nxt = max(left, key=lambda j: C[order[-1], j])
        order.append(nxt)
        left.remove(nxt)
    return order


def key_text(k: dict) -> str:
    return "; ".join(f"{c}: " + "+".join(f"{t} {int(v)}M" for t, v in k[c].items()) for c in k if k[c]) or "no teacher"


for path in sorted(glob.glob(str(ROOT / "results/plots/delta_matrix_*.json"))):
    d = json.loads(Path(path).read_text())
    C, G = np.array(d["cosine"]), np.array(d["gram"]) * 1e4
    order = chain(C)
    C, G = C[np.ix_(order, order)], G[np.ix_(order, order)]
    ids = [d["ids"][i] for i in order]
    labels = [f"{i[:4]}{' ★' if d['keys'][i] else ''}" for i in ids]
    n = len(ids)
    size = max(7.0, 0.42 * n + 2.5)
    fig, axes = plt.subplots(1, 2, figsize=(2 * size + 1, size + 1.2 + 0.25 * sum(bool(d["keys"][i]) for i in ids)))
    panels = [
        (C * 100, "Direction only: cosine × 100", "{:.0f}", 0, 100),
        (G, "Direction and size: inner product of relative deltas × 10⁴", "{:.1f}", 0, float(G.max())),
    ]
    for ax, (M, title, fmt, lo, hi) in zip(axes, panels):
        ax.imshow(M, cmap=BLUES, vmin=lo, vmax=hi)
        for i in range(n):
            for j in range(n):
                dark = (M[i, j] - lo) / (hi - lo) > 0.55
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7 if n > 10 else 9,
                        color="#ffffff" if dark else INK)
        ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=8, color=INK2)
        ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8, color=INK2)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    notes = [f"{d['arch']}: update = student minus base ({d['base']}), over 8 attention tensors (q_proj, o_proj at four depths). "
             "Diagonal of the right panel is the squared relative delta norm.",
             "★ = public student with an answer key:"]
    notes += [f"   {i[:4]}  {key_text(d['keys'][i])}" for i in ids if d["keys"][i]]
    fig.text(0.01, 0.005, "\n".join(notes), fontsize=8.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.035 + 0.022 * len(notes), 1, 0.97))
    out = ROOT / f"results/plots/delta_matrix_{d['arch']}.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print(out)

    # Within-family view: remove each family's mean update, then compare what is left.
    G0 = np.array(d["gram"])[np.ix_(order, order)]
    fams, cur = [], [0]
    for i in range(1, n):
        if C[cur[0], i] > 0.9:
            cur.append(i)
        else:
            fams.append(cur); cur = [i]
    fams.append(cur)
    fams = [f for f in fams if len(f) >= 5]
    if not fams:
        continue
    fig, axes = plt.subplots(len(fams), 2, figsize=(15, 7.2 * len(fams) + 1.2), squeeze=False)
    for row, f in zip(axes, fams):
        H = np.eye(len(f)) - 1.0 / len(f)
        R = H @ G0[np.ix_(f, f)] @ H
        rn = np.sqrt(np.diag(R))
        Rc = R / (rn[:, None] * rn[None, :])
        sub = chain(Rc)
        Rc, R = Rc[np.ix_(sub, sub)], R[np.ix_(sub, sub)] * 1e5
        lab = [labels[f[i]] for i in sub]
        lim = float(np.abs(R).max())
        for ax, (M, title, fmt, v) in zip(row, [
            (Rc * 100, f"Family of {len(f)}, family mean removed: cosine × 100", "{:.0f}", 100),
            (R, "Same, with size: inner product of residuals × 10⁵", "{:.1f}", lim),
        ]):
            ax.imshow(M, cmap=DIV, vmin=-v, vmax=v)
            for i in range(len(f)):
                for j in range(len(f)):
                    ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8,
                            color="#ffffff" if abs(M[i, j]) / v > 0.6 else INK)
            ax.set_xticks(range(len(f))); ax.set_xticklabels(lab, rotation=90, fontsize=9, color=INK2)
            ax.set_yticks(range(len(f))); ax.set_yticklabels(lab, fontsize=9, color=INK2)
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
    fig.text(0.01, 0.005, f"{d['arch']}: each student's update minus the mean update of its family. Blue = same residual direction, "
             "orange = opposite. Residuals are a small part of each update;\nthe family mean carries most of it. "
             "Negative values are partly forced: residuals within a family sum to zero.", fontsize=8.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    out = ROOT / f"results/plots/delta_matrix_{d['arch']}_within_family.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print(out)
