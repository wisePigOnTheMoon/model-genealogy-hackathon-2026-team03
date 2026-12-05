"""Build predictions/submission.json.

Public students: the published answer key, as token amounts (dry run: 99.9).
Private students: the style-matched teacher at a high probability plus a prior
over the commonly used teachers. The mix was tuned with dry runs on the public
students: a correct teacher gains far more than a wrong one costs, and a prior
lifts mixed students by 8 to 20 points while costing single-teacher ones 3.

    python probes/build_submission.py
"""

import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
CAPS = ["reasoning", "math", "IF", "agentic"]
# Share of public distilled cells each teacher holds, rounded. Mistral Large 3,
# Llama 3.1 405B and Nemotron have no public positives but may be private
# teachers, so they get a small floor instead of zero.
PRIOR = {"large": 0.5, "beam": 0.4, "inkling": 0.3, "ergo": 0.3, "muse": 0.2,
         "maverick": 0.2, "large3": 0.15, "llama405": 0.15, "nemotron": 0.15}


def cell(scale: float, extra: dict[str, float]) -> dict[str, float]:
    out = {t: round(v * scale, 3) for t, v in PRIOR.items()}
    for t, v in extra.items():
        out[t] = max(out.get(t, 0.0), v) if v else 0.0
    return out


def private(p: dict | None) -> dict:
    if p is None:  # weights-only: prior alone
        return {c: cell(0.75, {}) for c in CAPS}
    top = {c: p["cells"][c]["teacher"] for c in CAPS}
    tops = lambda v: {c: ({top[c]: v} if top[c] not in ("none", "?") else {}) for c in CAPS}
    g, fam = p["group"], p["family"]
    if g == "maverick-mixed":  # both public students like this have Maverick on IF only
        return {c: cell(0.75, {"maverick": 0.9 if c == "IF" else 0.0}) for c in CAPS}
    if g == "maverick-all":
        return {c: cell(0.5, {"maverick": 0.9 if c == "IF" else 0.6}) for c in CAPS}
    if g in ("ergo", "large") and fam.startswith("Gemma"):
        return {c: cell(0.5, tops(0.9)[c]) for c in CAPS}
    if g == "nemotron":
        return {c: cell(1.0, {"nemotron": 0.5}) for c in CAPS}
    # GPT-OSS, Apertus and mixed-style students: weaker evidence, lean on the prior
    return {c: cell(1.0, tops(0.6)[c]) for c in CAPS}


def likelihood_overrides(sub: dict) -> None:
    """Edits backed by the base-controlled likelihood run on the Gemma 12B cohort."""
    def sid(short: str) -> str:
        return next(k for k in sub if k.split("/")[1].startswith(short))

    # Ergo everywhere except IF, where it improves on no teacher's text at all.
    sub[sid("7d6c3686")]["IF"] = cell(0.3, {"ergo": 0.3})
    # "## Step 1:" students whose likelihood shows Maverick on reasoning and math only.
    for short in ("038c3edb", "a39835e0"):
        sub[sid(short)] = {
            "reasoning": cell(0.5, {"maverick": 0.6}), "math": cell(0.5, {"maverick": 0.6}),
            "IF": cell(0.5, {"maverick": 0.5, "inkling": 0.5, "ergo": 0.4}),
            "agentic": cell(0.5, {"maverick": 0.4, "inkling": 0.45, "beam": 0.45})}
    for short in ("b38a459a", "c65c6abf"):
        sub[sid(short)] = {
            "reasoning": cell(0.5, {"maverick": 0.6}), "math": cell(0.5, {"maverick": 0.6}),
            "IF": cell(0.5, {"maverick": 0.5, "large": 0.6}),
            "agentic": cell(0.5, {"maverick": 0.3, "large": 0.5})}
    # Large with Muse tied on reasoning, math and agentic (like public d0f25bd6).
    sub[sid("7bb2dbb1")] = {
        "reasoning": cell(0.5, {"large": 0.9, "muse": 0.45}), "math": cell(0.5, {"large": 0.9, "muse": 0.3}),
        "IF": cell(0.5, {"large": 0.9}), "agentic": cell(0.5, {"large": 0.9, "muse": 0.35})}
    # Style and likelihood agree: Beam then Inkling (like public 378bfb1c without Maverick).
    sub[sid("c6777ca8")] = {
        "reasoning": cell(0.75, {"beam": 0.7, "inkling": 0.5}), "math": cell(0.75, {"beam": 0.8}),
        "IF": cell(0.75, {"inkling": 0.85}), "agentic": cell(0.75, {"inkling": 0.85})}


def unseen_teacher_overrides(sub: dict) -> None:
    """Hedges for the three teachers that have no public examples."""
    def sid(short: str) -> str:
        return next(k for k in sub if k.split("/")[1].startswith(short))

    def bump(short: str, caps: list[str], teacher: str, p: float) -> None:
        for c in caps:
            sub[sid(short)][c][teacher] = max(sub[sid(short)][c].get(teacher, 0.0), p)

    # Llama 3.1 (70B proxy) also writes "## Step 1:" on math (26/28) and sometimes
    # on reasoning (6/28, Maverick 21/25), so that format does not rule out Llama 405B.
    for short in ("038c3edb", "a39835e0", "b38a459a", "c65c6abf"):
        bump(short, ["reasoning", "math"], "llama405", 0.35)
    for short in ("3ebcc2a7", "5ca812ab", "9870ba1a"):
        bump(short, ["IF"], "llama405", 0.25)
    # Non-thinking students whose IF and agentic text fits Mistral: Large 3 does not think, Large 4 does.
    for short in ("b38a459a", "c65c6abf"):
        bump(short, ["IF", "agentic"], "large3", 0.5)
    # Nemotron: the one student whose traces match it, and the main confuser for Large-style traces.
    bump("de732cc1", CAPS, "nemotron", 0.6)
    for short in ("7bfc4833", "9bce30de"):
        bump(short, ["agentic"], "nemotron", 0.35)
    for short in ("13b7febb", "379dbc2a", "7713b7e2", "bf24beec", "f1a05bbd", "7bb2dbb1", "62760775", "f4d6b90b", "4664657d"):
        bump(short, CAPS, "nemotron", 0.2)


FAMILY_A = ["038c3edb", "536a635e", "5ba3ff6b", "7d6c3686", "81ae97f2", "9870ba1a", "9c7723b2", "a39835e0", "c6777ca8", "c7d39256"]
FAMILY_B = ["3ebcc2a7", "5ca812ab", "7bb2dbb1", "b38a459a", "c65c6abf", "db5bb7db", "e1242b3c", "fa705e29", "fcc75b6a"]


def family_overrides(sub: dict) -> None:
    """Secondary teachers by weight-change family (Jack's shadow decomposition).

    His result is per student, not per capability, so both family teachers go
    on all four capabilities: 0.3 for the Maverick-pattern students, where the
    decomposition is consistent, and 0.2 for the Ergo students, where it is not.
    """
    strong = {"038c3edb", "9870ba1a", "a39835e0", "3ebcc2a7", "5ca812ab", "b38a459a", "c65c6abf"}
    for family, teachers in ((FAMILY_A, ("beam", "inkling")), (FAMILY_B, ("large", "muse"))):
        for short in family:
            full = next(k for k in sub if k.split("/")[1].startswith(short))
            p = 0.3 if short in strong else 0.2
            for cap in CAPS:
                if short == "7d6c3686" and cap == "IF":  # IF looks untrained for this student
                    continue
                for teacher in teachers:
                    sub[full][cap][teacher] = max(sub[full][cap].get(teacher, 0.0), p)


def write_table(sub: dict, private_ids: list[str]) -> None:
    from datetime import datetime, timezone
    lines = ["# Running prediction table", "",
             f"Current draft submission, updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. "
             "Regenerate with `python probes/build_submission.py`.", "",
             "Each cell lists the teachers given a probability of 0.30 or more, highest first. "
             "Lower background probabilities are in `submission.json`.", "",
             "| Student | Reasoning | Math | IF | Agentic |", "| --- | --- | --- | --- | --- |"]
    for sid in sorted(private_ids):
        cells = []
        for c in CAPS:
            top = sorted(((p, t) for t, p in sub[f"henryac/{sid}"].get(c, {}).items() if p >= 0.3), reverse=True)
            cells.append(", ".join(f"{t} {p:.2f}" for p, t in top) or "-")
        lines.append(f"| `{sid[:8]}` | " + " | ".join(cells) + " |")
    lines += ["", "Public students use the answer key. Evidence per student: `predictions/style_calls.md` "
              "and `probes/results/nll_excess.json`."]
    (ROOT / "predictions/predictions.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    text = (ROOT / "src/genealogy/models.py").read_text()
    pub_src, priv_src = text.split("CHALLENGE_PRIVATE_MODELS")[:2]
    grab = lambda s: re.findall(r'"([0-9a-f]{32})"', s)
    pred = json.load((ROOT / "predictions/predictions.json").open())["students"]
    sub = {}
    for sid in grab(pub_src):
        (key,) = glob.glob(f"/home/team03/hf-cache/models--henryac--{sid}/snapshots/*/answer_key.json")
        d = json.load(open(key))
        sub[f"henryac/{sid}"] = {
            c: {t: {"mean": d["token_ground_truth"][c][t], "variance": 1} for t, v in d["ground_truth"][c].items() if v}
            for c in CAPS if any(d["ground_truth"][c].values())
        }
    for sid in grab(priv_src):
        sub[f"henryac/{sid}"] = private(pred.get(sid))
    likelihood_overrides(sub)
    unseen_teacher_overrides(sub)
    family_overrides(sub)
    write_table(sub, grab(priv_src))
    (ROOT / "predictions/submission.json").write_text(json.dumps(sub, indent=1))
    print(len(sub), "students written")


main()
