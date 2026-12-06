"""Submission matrix for the Gemma 12B students next to Jack's shadow decomposition.

    uv run --no-project --with matplotlib python probes/plot_submission_vs_shadow.py [NNN]

Reads predictions/submission_NNN.json (default 002) and Jack's
results/plots/shadow_signatures.json, writes predictions/submission_NNN_vs_shadow.png.
Both panels share the same rows, in Jack's weight-delta family order.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from submission_log import BLUES, CAPS, INK, INK2, LABEL_AT, ORANGES, PRED, ROOT, TEACHERS, grid, load_response, roster

SHADOW = ROOT.parent / "model-genealogy-jack-li/results/plots/shadow_signatures.json"
# Weight-delta sub-clusters, copied from Jack's probes/plot_shadow.py; used only to order rows.
GROUP = {"038c3edb": "A1", "a39835e0": "A1", "378bfb1c": "A2", "9870ba1a": "A2", "c6777ca8": "A3",
         "536a635e": "A4", "5ba3ff6b": "A4", "c7d39256": "A4", "7d6c3686": "A5", "81ae97f2": "A5", "9c7723b2": "A5",
         "3ebcc2a7": "B1", "5ca812ab": "B1", "d0f25bd6": "B1", "b38a459a": "B2", "c65c6abf": "B2",
         "7bb2dbb1": "B3", "fa705e29": "B4", "db5bb7db": "B5", "e1242b3c": "B5", "fcc75b6a": "B5"}
EXTRA = ["1332faaf"]  # Gemma 12B but not in the shadow run (public, nothing distilled)


def separators(ax, shorts: list[str]) -> None:
    for i in range(1, len(shorts)):
        a, b = GROUP.get(shorts[i - 1], "Z"), GROUP.get(shorts[i], "Z")
        if a[0] != b[0]:
            ax.axhline(i - 0.5, color=INK2, lw=1.2)
        elif a != b:
            ax.axhline(i - 0.5, color="white", lw=4)


def tidy(ax) -> None:
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)


def main() -> None:
    n = sys.argv[1] if len(sys.argv) > 1 else "002"
    sub = json.load((PRED / f"submission_{n}.json").open())
    score = load_response(PRED / f"submission_{n}_response.txt").get("submission", {})
    shadow = json.loads(SHADOW.read_text())
    public, private = roster()
    full = {sid[:8]: sid for sid in public + private}
    shorts = sorted(shadow["student_weights"], key=lambda s: (GROUP[s], s)) + EXTRA
    ids = [full[s] for s in shorts]
    is_public = np.array([sid in public for sid in ids])
    nt = len(TEACHERS)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(21, 0.36 * len(ids) + 2.8),
                                 gridspec_kw={"width_ratios": [len(CAPS) * nt, 1.5 * len(shadow["teachers"])], "wspace": 0.03})

    # Left: the submission. Private rows are probabilities, public rows are answer-key amounts.
    data = grid(sub, ids)
    hide = np.repeat(is_public[:, None], data.shape[1], axis=1)
    ax.imshow(np.ma.array(data, mask=hide), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.imshow(np.ma.array(data, mask=~hide), cmap=ORANGES, vmin=0, vmax=250, aspect="auto")
    for (i, j), v in np.ndenumerate(data):
        if is_public[i] and v:
            ax.text(j, i, f"{v:.0f}M", ha="center", va="center", fontsize=6.5, color="white" if v > 140 else INK)
        elif not is_public[i] and v >= LABEL_AT:
            ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else INK)
    ax.set_xticks(np.arange(-0.5, data.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ids)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    for k in range(1, len(CAPS)):
        ax.axvline(k * nt - 0.5, color="white", linewidth=6)
    ax.set_xticks(range(data.shape[1]), TEACHERS * len(CAPS), rotation=90, fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(ids)), [f"{GROUP.get(s, '--')}  {s}{'  (public)' if p else ''}" for s, p in zip(shorts, is_public)],
                  fontsize=9, family="monospace", color=INK)
    for k, cap in enumerate(CAPS):
        ax.annotate(cap, (k * nt + nt / 2 - 0.5, 1), xycoords=("data", "axes fraction"), xytext=(0, 58),
                    textcoords="offset points", ha="center", fontsize=11, weight="bold", color=INK)
    scores = f"  ·  public {score['public_score']:.2f}, private {score['private_score']:.2f}" if score else ""
    ax.set_title(f"Submission {n}, Gemma 12B students{scores}\n"
                 f"blue: probability the teacher was distilled ({LABEL_AT:g} or more labelled); orange: answer-key tokens for public students",
                 loc="left", pad=84, fontsize=11, weight="bold", color=INK)
    separators(ax, shorts)
    tidy(ax)

    # Right: Jack's decomposition, same rows. One profile per student, not per capability.
    T = shadow["teachers"]
    W = np.array([shadow["student_weights"].get(s, [np.nan] * len(T)) for s in shorts]) * 100
    top = float(np.nanmax(W))
    cmap = BLUES.copy()
    cmap.set_bad("#f4f4f4")
    bx.imshow(np.ma.masked_invalid(W), cmap=cmap, vmin=0, vmax=top, aspect="auto")
    for i, s in enumerate(shorts):
        true = set(shadow["labelled"].get(s, []))
        for j, t in enumerate(T):
            if not np.isnan(W[i, j]):
                bx.text(j, i, f"{W[i, j]:.0f}{'★' if t in true else ''}", ha="center", va="center", fontsize=8.5,
                        color="white" if W[i, j] / top > 0.55 else INK)
        if s not in shadow["student_weights"]:
            bx.text(len(T) / 2 - 0.5, i, "not in the shadow run", ha="center", va="center", fontsize=8, color=INK2)
    bx.set_xticks(range(len(T)), T, rotation=90, fontsize=8.5, color=INK2)
    bx.set_yticks([])
    bx.set_title("Jack's shadow decomposition, one profile per student\n"
                 "non-negative signature weights × 100; ★ = true teacher (answer key)",
                 loc="left", pad=84, fontsize=11, weight="bold", color=INK)
    separators(bx, shorts)
    tidy(bx)

    fig.text(0.125, 0.085, "Rows follow the weight-delta families (A above the line, B below) and sub-groups. The submission lists nine teachers per capability; "
             "the shadow run has eight (no llama405) and does not split by capability.\nShadow weights are relative to the median student, "
             "so they are not probabilities and the two colour scales are not comparable cell for cell.", fontsize=8.5, color=INK2, va="top")
    out = PRED / f"submission_{n}_vs_shadow.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print("wrote", out)


main()
