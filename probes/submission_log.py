"""Write a readable log for every official submission.

For each predictions/submission_NNN.json (with its _response.txt) this writes
predictions/submission_NNN.png, a heatmap of the full student x capability x
teacher matrix, submission_NNN_changes.png, a heatmap of what moved since the
previous submission, and submission_NNN.md, which embeds both above the same
numbers as tables. It also writes predictions/SUBMISSIONS.md, an index.

    uv run --no-project --with matplotlib python probes/submission_log.py
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).parent.parent
INK, INK2 = "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
ORANGES = LinearSegmentedColormap.from_list("oranges", ["#ffffff", "#fbd3bd", "#f47230", "#b3470f"])
DIV = LinearSegmentedColormap.from_list("div", ["#b3470f", "#f47230", "#efefef", "#338ced", "#0e3d7e"])
LABEL_AT = 0.3  # probabilities at or above this are printed in the heatmap
PRED = ROOT / "predictions"
CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
BOLD_AT = 0.5  # probabilities at or above this are bold
SMALL = 0.1  # changes below this are counted, not listed


def roster() -> tuple[list[str], list[str]]:
    text = (ROOT / "src/genealogy/models.py").read_text()
    pub_src, priv_src = text.split("CHALLENGE_PRIVATE_MODELS")[:2]
    grab = lambda s: re.findall(r'"([0-9a-f]{32})"', s)
    return grab(pub_src), grab(priv_src)


def families() -> dict[str, str]:
    path = PRED / "predictions.json"
    if not path.exists():
        return {}
    return {sid: s.get("family", "") for sid, s in json.load(path.open())["students"].items()}


def cells(student: dict) -> dict[tuple[str, str], object]:
    """Flatten one student's prediction to {(capability, teacher): value}."""
    out = {}
    for key, value in student.items():
        if key in CAPS:
            for teacher, v in value.items():
                out[(key, teacher)] = v
        else:  # teacher-wide guess fills all four capabilities
            for cap in CAPS:
                out.setdefault((cap, key), value)
    return out


def fmt(v: object) -> str:
    if v is None or v == 0:
        return "·"
    if isinstance(v, dict):
        return f"{v['mean']:g}M"
    text = f"{v:.3f}".rstrip("0").rstrip(".") if round(v, 2) != v else f"{v:.2f}"
    return f"**{text}**" if v >= BOLD_AT else text


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |"
    return [line(header), "| " + " | ".join("-" * w for w in widths) + " |", *map(line, rows)]


def matrix(sub: dict, ids: list[str], fam: dict[str, str], with_family: bool) -> list[str]:
    header = ["Student", *(["Base"] if with_family else []), "Capability", *TEACHERS]
    rows = []
    for sid in ids:
        flat = cells(sub.get(f"henryac/{sid}", {}))
        if not flat:
            rows.append([f"`{sid[:8]}`", *([fam.get(sid, "")] if with_family else []), "all", *["·"] * len(TEACHERS)])
            continue
        for i, cap in enumerate(CAPS):
            rows.append([f"`{sid[:8]}`" if i == 0 else "", *([fam.get(sid, "") if i == 0 else ""] if with_family else []),
                         cap, *(fmt(flat.get((cap, t))) for t in TEACHERS)])
    return table(header, rows)


def top_calls(sub: dict, ids: list[str]) -> list[str]:
    rows = []
    for sid in ids:
        flat = cells(sub.get(f"henryac/{sid}", {}))
        row = [f"`{sid[:8]}`"]
        for cap in CAPS:
            ranked = sorted(((v, t) for (c, t), v in flat.items() if c == cap and not isinstance(v, dict) and v >= 0.3), reverse=True)
            row.append(", ".join(f"{t} {v:.2f}" for v, t in ranked) or "-")
        rows.append(row)
    return table(["Student", "Reasoning", "Math", "IF", "Agentic"], rows)


def changes(prev: dict, cur: dict, ids: list[str]) -> list[str]:
    plain = lambda v: f"{v['mean']:g}M" if isinstance(v, dict) else f"{v:g}"
    rows = []
    for sid in ids:
        a, b = cells(prev.get(f"henryac/{sid}", {})), cells(cur.get(f"henryac/{sid}", {}))
        groups: dict[tuple[str, str, str], list[str]] = {}
        small = 0
        for cap in CAPS:
            for t in TEACHERS:
                x, y = a.get((cap, t), 0), b.get((cap, t), 0)
                if x == y:
                    continue
                if not isinstance(x, dict) and not isinstance(y, dict) and abs(x - y) < SMALL:
                    small += 1
                    continue
                groups.setdefault((t, plain(x), plain(y)), []).append(cap)
        if not groups and not small:
            continue
        parts = [f"{t} {x}→{y} ({'all' if len(caps) == 4 else ', '.join(caps)})" for (t, x, y), caps in groups.items()]
        rows.append([f"`{sid[:8]}`", "; ".join(parts) or "-", str(small) if small else "-"])
    if not rows:
        return ["No cells changed."]
    return table(["Student", f"Changes of {SMALL:g} or more (old→new)", "Smaller changes"], rows)


def grid(sub: dict, ids: list[str]) -> np.ndarray:
    """Rows are students, columns are capability blocks of teachers. Amounts stay in millions."""
    out = np.zeros((len(ids), len(CAPS) * len(TEACHERS)))
    for i, sid in enumerate(ids):
        for (cap, t), v in cells(sub.get(f"henryac/{sid}", {})).items():
            out[i, CAPS.index(cap) * len(TEACHERS) + TEACHERS.index(t)] = v["mean"] if isinstance(v, dict) else v
    return out


def row_order(sub: dict, ids: list[str]) -> list[str]:
    """Put students with the same leading teacher next to each other."""
    g = grid(sub, ids).reshape(len(ids), len(CAPS), len(TEACHERS)).mean(axis=1)
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (int(g[i].argmax()), -g[i].max(), ids[i]))]


def panel(ax, data: np.ndarray, ids: list[str], fam: dict[str, str], cmap, vmin: float, vmax: float, label, top: bool):
    nt = len(TEACHERS)
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(-0.5, data.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, data.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    for k in range(1, len(CAPS)):  # wider surface gap between capability blocks
        ax.axvline(k * nt - 0.5, color="white", linewidth=6)
    ax.tick_params(which="both", length=0)
    ax.set_yticks(range(len(ids)), [f"{sid[:8]}  {fam.get(sid, '')}".rstrip() for sid in ids],
                  fontsize=8, family="monospace", color=INK)
    if top:
        ax.xaxis.tick_top()
        ax.set_xticks(range(data.shape[1]), TEACHERS * len(CAPS), rotation=90, fontsize=8, color=INK2)
        for k, cap in enumerate(CAPS):
            ax.annotate(cap, (k * nt + nt / 2 - 0.5, 1), xycoords=("data", "axes fraction"), xytext=(0, 58),
                        textcoords="offset points", ha="center", fontsize=11, weight="bold", color=INK)
    else:
        ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    span = max(abs(vmin), abs(vmax))
    for (i, j), v in np.ndenumerate(data):
        text = label(v)
        if text:
            ax.text(j, i, text, ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 0.55 * span else INK)
    return im


def colorbar(fig, im, ax, title: str) -> None:
    bar = fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01, aspect=18)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7, length=0, colors=INK2)
    bar.set_label(title, fontsize=8, color=INK2)


def plot_matrix(sub: dict, private: list[str], public: list[str], fam: dict[str, str], title: str, path: Path) -> None:
    fig, (a, b) = plt.subplots(2, 1, figsize=(16, 0.27 * (len(private) + len(public)) + 2.6),
                               gridspec_kw={"height_ratios": [len(private), len(public)], "hspace": 0.06})
    prob = lambda v: f"{v:.2f}".lstrip("0") if v >= LABEL_AT else ""
    im = panel(a, grid(sub, private), private, fam, BLUES, 0, 1, prob, True)
    colorbar(fig, im, a, "probability the teacher was distilled")
    a.set_ylabel(f"{len(private)} private students", fontsize=9, color=INK2)
    im = panel(b, grid(sub, public), public, {}, ORANGES, 0, 250, lambda v: f"{v:.0f}" if v else "", False)
    colorbar(fig, im, b, "M tokens")
    b.set_ylabel(f"{len(public)} public (answer key)", fontsize=9, color=INK2)
    a.set_title(title, loc="left", pad=88, fontsize=13, weight="bold", color=INK)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_changes(prev: dict, cur: dict, ids: list[str], fam: dict[str, str], title: str, path: Path) -> None:
    diff = grid(cur, ids) - grid(prev, ids)
    span = max(0.5, float(np.abs(diff).max()))
    fig, ax = plt.subplots(figsize=(16, 0.27 * len(ids) + 2.2))
    im = panel(ax, diff, ids, fam, DIV, -span, span, lambda v: f"{v:+.2f}".replace("0.", ".") if abs(v) >= 0.1 else "", True)
    colorbar(fig, im, ax, "change in probability (blue raised, orange lowered)")
    ax.set_title(title, loc="left", pad=88, fontsize=13, weight="bold", color=INK)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_response(path: Path) -> dict:
    if not path.exists():
        return {}
    text = path.read_text()
    out = json.loads(text[text.index("{") : text.rindex("}") + 1])
    status = re.search(r"HTTP (\d+)", text)
    out["http_status"] = status.group(1) if status else "?"
    return out


def main() -> None:
    public, private = roster()
    fam = families()
    index_rows = []
    prev_sub, prev_resp, prev_n = None, None, None
    for path in sorted(PRED.glob("submission_[0-9][0-9][0-9].json")):
        n = path.stem.split("_")[1]
        sub = json.load(path.open())
        resp = load_response(PRED / f"submission_{n}_response.txt")
        s = resp.get("submission", {})
        pub, priv = s.get("public_score"), s.get("private_score")
        when = s.get("submitted_at", "")[:16].replace("T", " ")
        delta = lambda new, old: "" if new is None or old is None else f" ({new - old:+.4f} vs {prev_n})"
        p = (prev_resp or {}).get("submission", {})

        out = [f"# Submission {n}", "", "| | |", "| --- | --- |",
               f"| Submitted | {when} UTC |",
               f"| Server id | `{s.get('id', '?')}` (HTTP {resp.get('http_status', '?')}) |",
               f"| Public score | **{pub:.4f}**{delta(pub, p.get('public_score'))} |" if pub is not None else "| Public score | ? |",
               f"| Private score | **{priv:.4f}**{delta(priv, p.get('private_score'))} |" if priv is not None else "| Private score | ? |",
               f"| Best so far | public {resp.get('best_public_score', 0):.4f}, private {resp.get('best_private_score', 0):.4f} |",
               f"| Students | {len(public)} public, {len(private)} private |",
               f"| Payload | [`{path.name}`]({path.name}) |", ""]

        order, pub_order = row_order(sub, sorted(private)), sorted(public)
        scores = f"public {pub:.2f}, private {priv:.2f}" if pub is not None and priv is not None else "scores unknown"
        plot_matrix(sub, order, pub_order, fam, f"Submission {n}  ·  {when} UTC  ·  {scores}", PRED / f"submission_{n}.png")
        out += ["## Matrix", "", f"![Submission {n} matrix](submission_{n}.png)", "",
                "Rows are students, grouped by leading teacher. Columns are the nine teachers within each capability. "
                f"Darker is more probable, and cells at {LABEL_AT:g} or more carry the number.", ""]
        if prev_sub:
            plot_changes(prev_sub, sub, order, fam, f"Submission {n}: change since {prev_n} (private students)",
                         PRED / f"submission_{n}_changes.png")
            out += [f"![Change since {prev_n}](submission_{n}_changes.png)", ""]

        out += [f"## Changes since submission {prev_n}" if prev_sub else "## Changes", ""]
        out += changes(prev_sub, sub, sorted(private) + sorted(public)) if prev_sub else ["First submission."]

        out += ["", "## Private students: top calls", "",
                "Teachers given 0.30 or more in each capability, highest first.", "", *top_calls(sub, sorted(private))]

        out += ["", "## Private students: full matrix", "",
                f"Probability that each teacher was distilled into each capability. `·` is zero, bold is {BOLD_AT:g} or more.",
                "", *matrix(sub, sorted(private), fam, True)]

        out += ["", "## Public students", "",
                "Taken from the published answer keys, as token amounts in millions. `·` is not distilled.",
                "", *matrix(sub, sorted(public), fam, False), ""]
        (PRED / f"submission_{n}.md").write_text("\n".join(out))

        index_rows.append([f"[{n}](submission_{n}.md)", when,
                           f"{pub:.4f}" if pub is not None else "?", f"{priv:.4f}" if priv is not None else "?",
                           f"{priv - p['private_score']:+.4f}" if prev_resp and priv is not None else "-"])
        prev_sub, prev_resp, prev_n = sub, resp, n

    index = ["# Submission log", "", "One page per official submission. Regenerate with `python probes/submission_log.py`.", "",
             *table(["Submission", "Submitted (UTC)", "Public", "Private", "Private change"], index_rows), ""]
    (PRED / "SUBMISSIONS.md").write_text("\n".join(index))
    print(len(index_rows), "submission logs written")


if __name__ == "__main__":
    main()
