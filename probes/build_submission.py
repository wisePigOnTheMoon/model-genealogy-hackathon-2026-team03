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
# Recalibrated against the answer key: applied blind to the public students, cells
# given 0.10-0.25 were true 1 time in 188, so the five rarely seen teachers drop to
# a low floor (blind public score 72.2 -> 75.5).
PRIOR = {"large": 0.5, "beam": 0.4, "inkling": 0.3, "ergo": 0.3, "muse": 0.1,
         "maverick": 0.1, "large3": 0.05, "llama405": 0.05, "nemotron": 0.05}

# Background scale for Gemma students, which have style, prefill and twin evidence. The scorer is
# quadratic, so a hedge should equal the teacher's real chance; blind on the public students,
# cutting the background lifted the two mixed Gemma students by 4-5 points. Students with weak
# or no evidence (GPT-OSS, Apertus, weights-only) keep the full prior.
GEMMA_BG = 0.25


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
    if g == "none":  # no teacher style at all: keep every cell low
        return {c: cell(0.3, {}) for c in CAPS}
    if g == "maverick-mixed":  # both public students like this have Maverick on IF only
        return {c: cell(GEMMA_BG, {"maverick": 0.9 if c == "IF" else 0.0}) for c in CAPS}
    if g == "maverick-all":
        return {c: cell(GEMMA_BG, {"maverick": 0.9 if c == "IF" else 0.6}) for c in CAPS}
    if g == "large" and fam.startswith("Gemma"):  # validated on the two all-Large public students
        return {c: cell(GEMMA_BG, tops(0.9)[c]) for c in CAPS}
    if g == "ergo" and fam.startswith("Gemma"):  # Ergo style is clear, but no public all-Ergo student confirms all four cells
        return {c: cell(GEMMA_BG, tops(0.65)[c]) for c in CAPS}
    if g == "nemotron":
        return {c: cell(1.0, {"nemotron": 0.5}) for c in CAPS}
    # GPT-OSS, Apertus and mixed-style students: weaker evidence, lean on the prior
    return {c: cell(1.0, tops(0.6)[c]) for c in CAPS}


def likelihood_overrides(sub: dict) -> None:
    """Edits backed by the base-controlled likelihood run on the Gemma 12B cohort."""
    def sid(short: str) -> str:
        return next(k for k in sub if k.split("/")[1].startswith(short))

    # Ergo everywhere except IF, where it improves on no teacher's text at all.
    sub[sid("7d6c3686")]["IF"] = cell(GEMMA_BG, {"ergo": 0.5})  # likelihood says low; its two weight twins say Ergo: split the difference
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

# Private students whose weights sit almost on top of a labelled public student
# (probes/weight_twins.py). They take the public twin's labels; the probability
# reflects how close the twin is and whether style and prefill profiles agree.
TWINS = {"3ebcc2a7": ("d0f25bd6", 0.85), "5ca812ab": ("d0f25bd6", 0.8), "9870ba1a": ("378bfb1c", 0.85),
         "4664657d": ("397bf05a", 0.75), "379dbc2a": ("d3b3835d", 0.95), "f1a05bbd": ("d3b3835d", 0.95)}


def twin_overrides(sub: dict) -> None:
    find = lambda short: next(k for k in sub if k.split("/")[1].startswith(short))
    for short, (pub, p) in TWINS.items():
        labels = sub[find(pub)]
        sub[find(short)] = {c: cell(0.2, {t: p for t in labels.get(c, {})}) for c in CAPS}

PRIVATE_TWINS = [["038c3edb", "a39835e0"], ["b38a459a", "c65c6abf"], ["7d6c3686", "9c7723b2", "81ae97f2"],
                 ["536a635e", "c7d39256", "5ba3ff6b"], ["db5bb7db", "e1242b3c", "fcc75b6a"],
                 ["62760775", "f4d6b90b"]]  # Apertus pair
PREFILL_SKIP = {"378bfb1c", "d0f25bd6", "d3b3835d", "fc7a68f0", "397bf05a", "5ea7dcfd"}  # public: answer key is used instead
# Apertus students whose votes are near ties in every capability and have no labelled student to check against.
NON_GEMMA = {"397bf05a", "5ea7dcfd", "4664657d", "9e85d3ec", "d1372712", "62760775", "f4d6b90b", "7bfc4833", "9bce30de", "de732cc1"}
PREFILL_UNINFORMATIVE: set[str] = set()


def prefill_overrides(sub: dict) -> None:
    """Math and agentic cells from the prefill vote (probes/prefill_votes.py).

    On the four labelled distilled Gemma students the vote's top teacher was
    right in 8 of 8 math and agentic cells; reasoning (1 of 4 first) and IF
    (Inkling tops almost every student) are not used. A clear winner gets 0.7,
    or 0.8 when the style call already named it; a near tie puts 0.45 on both.
    A clear vote caps a different existing reasoning-teacher call at 0.45. Maverick,
    Large 3 and Llama 405B have no reasoning trace, so they are left alone.
    """
    votes = json.load((ROOT / "probes/results/prefill_votes.json").open())
    # Private students that are weight twins of each other should share labels: pool their votes.
    for group in PRIVATE_TWINS:
        if not all(m in votes for m in group):
            continue
        for cap in CAPS:
            teachers = {t for m in group for t in votes[m][cap]}
            pooled = {t: sum(votes[m][cap].get(t, 0.0) for m in group) / len(group) for t in teachers}
            for m in group:
                votes[m][cap] = dict(sorted(pooled.items(), key=lambda kv: -kv[1]))
    for short, v in votes.items():
        if short in PREFILL_SKIP or short in TWINS or short in PREFILL_UNINFORMATIVE:
            continue
        full = next(k for k in sub if k.split("/")[1].startswith(short))
        for cap in ("math", "agentic"):
            (t1, p1), (t2, p2) = list(v[cap].items())[:2]
            cur = sub[full][cap]
            clear = p1 >= 0.3 and p1 - p2 >= 0.075
            # GPT-OSS and Apertus have no undistilled student to compare with, so the vote is against
            # the other students of the family. On the two labelled GPT-OSS students that was right
            # on agentic and wrong on math, so only a strong agentic vote is used there.
            if short in NON_GEMMA and not (cap == "agentic" and p1 >= 0.4 and clear):
                continue
            new = {t1: 0.8 if cur.get(t1, 0) >= 0.6 else 0.7} if clear else {t1: 0.45, t2: 0.45}
            for t in cur:  # only a clear vote overrules an existing call
                if clear and t not in new and t not in ("maverick", "large3", "llama405") and cur[t] > 0.45:
                    cur[t] = 0.45
            for t, p in new.items():
                cur[t] = max(cur.get(t, 0.0), p)
    # The three Gemma 31B weight twins vote Large on math and agentic like the public Large students.
    for short in ("13b7febb", "7713b7e2", "bf24beec"):
        full = next(k for k in sub if k.split("/")[1].startswith(short))
        sub[full] = {c: cell(0.2, {"large": 0.8}) for c in CAPS}
    # 9870ba1a's math and agentic votes (Large, Ergo) disagree with its public twin: soften the twin labels.
    full = next(k for k in sub if k.split("/")[1].startswith("9870ba1a"))
    for cap in CAPS:
        for t, pr in sub[full][cap].items():
            if pr >= 0.8:
                sub[full][cap][t] = 0.7
    sub[full]["math"]["large"] = 0.35
    sub[full]["agentic"]["ergo"] = 0.35

GEMMA_12B = ["038c3edb", "536a635e", "5ba3ff6b", "7bb2dbb1", "7d6c3686", "81ae97f2", "9c7723b2", "a39835e0", "b38a459a",
             "c65c6abf", "c6777ca8", "c7d39256", "db5bb7db", "e1242b3c", "fa705e29", "fcc75b6a"]


def polish_overrides(sub: dict) -> None:
    """Reasoning-teacher cells for Gemma 12B from the base-free median polish (probes/median_polish.py).

    Each student's surprise on each teacher's reasoning trace, with the text effect and the student
    effect removed, using only the other students as reference. On the two labelled mixed students
    the true teacher was first or second in 8 of 8 cells, and this rule scored 91 and 97 blind
    against 84.5 and 83.2 for style + prefill. Top teacher 0.8 (0.9 with a wide margin); the
    runner-up gets 0.6 when it is close, or at least half as strong as the winner. Maverick, Large 3 and
    Llama 405B have no reasoning trace, so their existing values are kept.
    """
    # both prompt sets: our 100 capability prompts and the team's 80-prompt benchmark (45 per capability)
    tab = json.load((ROOT / "probes/results/median_polish_trace_combined.json").open())
    for short in GEMMA_12B:
        full = next(k for k in sub if k.split("/")[1].startswith(short))
        for cap in CAPS:
            ranked = list(tab[short][cap].items())
            # Nemotron's traces resemble untrained Gemma thinking: it is the top residual of the undistilled
            # control by a wide margin. So Nemotron on top means "thinking looks untrained here" (no teacher,
            # or a teacher without traces such as Maverick), not Nemotron: skip it and trust the next one less.
            base_like = ranked[0][0] == "nemotron"
            (t1, r1), (t2, r2) = [x for x in ranked if x[0] != "nemotron"][:2]
            extra = {t1: 0.5 if base_like else 0.9 if r2 - r1 >= 0.15 else 0.8}
            if not base_like and (r2 - r1 < 0.03 or (r2 <= -0.06 and r2 <= 0.5 * r1)):  # close, or half as strong
                extra[t2] = 0.6
            keep = {t: sub[full][cap].get(t, 0.0) for t in ("maverick", "large3", "llama405")}
            sub[full][cap] = cell(0.25, extra)
            for t, v in keep.items():
                sub[full][cap][t] = max(sub[full][cap].get(t, 0.0), v)
    # b38a459a / c65c6abf read Nemotron, Nemotron, Large, Large: exactly the undistilled control's own
    # pattern, so their thinking looks untrained in all four capabilities. That fits a teacher without
    # traces (Maverick by style, possibly Large 3), not Large: undo the Large call on IF and agentic.
    for short in ("b38a459a", "c65c6abf"):
        full = next(k for k in sub if k.split("/")[1].startswith(short))
        for cap in CAPS:
            sub[full][cap] = cell(0.25, {"maverick": 0.6, "large3": 0.35, "large": 0.35 if cap in ("IF", "agentic") else 0.2})
    # 3ebcc2a7 / 5ca812ab are weight twins of d0f25bd6 (muse / large / large / large), but unlike it they
    # show no Muse on reasoning in either prompt set (Large or untrained instead): hedge that one cell.
    for short in ("3ebcc2a7", "5ca812ab"):
        full = next(k for k in sub if k.split("/")[1].startswith(short))
        sub[full]["reasoning"] = cell(0.2, {"muse": 0.45, "large": 0.45})
    # Students' own benchmark answers compared with teachers' answers (probes/output_polish.py), across all
    # 43 students. It finds Large reliably (10 of 10 labelled cells) and little else, so it is used lightly:
    # d1372712 shows Ergo in all four, the third method to agree; the two weights-only students, which had
    # the prior alone, get a moderate Inkling on agentic and Beam on math.
    full = next(k for k in sub if k.split("/")[1].startswith("d1372712"))
    for cap in CAPS:
        sub[full][cap]["ergo"] = 0.8
        sub[full][cap]["large"] = min(sub[full][cap].get("large", 0.0), 0.3)
    for short in ("9a2b75d6", "fb32c437"):
        full = next(k for k in sub if k.split("/")[1].startswith(short))
        sub[full]["agentic"]["inkling"] = 0.5
        sub[full]["math"]["beam"] = 0.5
    # Identity probe (probes/identity_probe.py): asked who they are, every weight-family-A student says
    # "Inkling, by Thinking Machines Lab" and most family-B students say "Mistral AI"; the undistilled
    # control names no teacher. The two labelled members name a teacher they really have (378bfb1c:
    # Inkling on IF and agentic; d0f25bd6: Large). The Ergo-pattern students do it too, and their
    # surprise runner-ups match the labelled member of their family (Beam on reasoning/math and Inkling
    # on IF/agentic in A; Muse and Large in B). So they probably carry their family's teachers as well
    # as Ergo. Submission 005 dropped these family teachers and lost ground; they return here as hedges.
    fam_a_ergo = ["536a635e", "5ba3ff6b", "7d6c3686", "81ae97f2", "9c7723b2", "c7d39256"]
    fam_b_ergo = ["db5bb7db", "e1242b3c", "fa705e29", "fcc75b6a"]
    for group, extra in ((fam_a_ergo, {"reasoning": {"beam": 0.35}, "math": {"beam": 0.35}, "IF": {"inkling": 0.6}, "agentic": {"inkling": 0.6}}),
                         (fam_b_ergo, {"reasoning": {"muse": 0.3}, "math": {"large": 0.35}, "IF": {"large": 0.4}, "agentic": {"large": 0.4}})):
        for short in group:
            full = next(k for k in sub if k.split("/")[1].startswith(short))
            for cap in CAPS:
                # 004 -> 005 raised Ergo from 0.65-0.8 to 0.9 on these ten and the private score fell slightly,
                # where a fully correct Ergo call would have gained about a point: keep it at 0.75.
                sub[full][cap]["ergo"] = min(sub[full][cap].get("ergo", 0.0), 0.75)
                for t, v in extra[cap].items():
                    sub[full][cap][t] = max(sub[full][cap].get(t, 0.0), v)
    # b38a459a / c65c6abf (family B) say Mistral AI: put Large back on IF and agentic, as in d0f25bd6.
    for short in ("b38a459a", "c65c6abf"):
        full = next(k for k in sub if k.split("/")[1].startswith(short))
        for cap, v in (("math", 0.4), ("IF", 0.6), ("agentic", 0.6)):
            sub[full][cap]["large"] = v
    # 9870ba1a: the polish gives beam / beam / inkling / inkling, exactly its public twin's labels.
    full = next(k for k in sub if k.split("/")[1].startswith("9870ba1a"))
    twin = sub[next(k for k in sub if k.split("/")[1].startswith("378bfb1c"))]
    sub[full] = {c: cell(0.2, {t: 0.85 for t in twin.get(c, {})}) for c in CAPS}


def thinking_overrides(sub: dict) -> None:
    """Whether a student opens a thinking channel on the benchmark prompts.

    Maverick and Large 3 are the only teachers whose traces carry no reasoning.
    On the public students the two with a Maverick cell never think in any
    capability and the other seven always do, so this is student-level evidence.
    """
    f = Path("/home/team03/sarah/model-genealogy-hackathon-2026-team03/private_student_thinking_counts.csv")
    if not f.exists():
        return
    import csv
    capof = {"gsm8k": "math", "math500": "math", "gpqa": "reasoning", "hle": "reasoning",
             "ifeval": "IF", "ifbench": "IF", "bfcl": "agentic", "tau": "agentic"}
    cnt: dict = {}
    for r in csv.DictReader(f.open()):
        a = cnt.setdefault(r["student"], {}).setdefault(capof[r["benchmark"]], [0, 0])
        a[0] += int(r["no_thinking_marker"])
        a[1] += int(r["total"])
    for sid, caps in cnt.items():
        full = f"henryac/{sid}"
        if full not in sub or sid[:8] in ("9a2b75d6", "fb32c437"):  # no control for that architecture
            continue
        rate = {c: a[0] / a[1] for c, a in caps.items()}
        if min(rate.values()) > 0.95:  # never thinks: Maverick or Large 3 is in there somewhere
            for c in CAPS:
                d = sub[full][c]
                if max(sub[full][k]["maverick"] for k in CAPS) < 0.8:
                    d["maverick"] = max(d["maverick"], 0.6)
                    d["large3"] = max(d["large3"], 0.15)
            continue
        for c in CAPS:
            d = sub[full][c]
            if rate[c] < 0.03:  # always thinks here
                d["maverick"] = min(d["maverick"], 0.02)
                d["large3"] = min(d["large3"], 0.01)
            elif rate[c] >= 0.4:
                d["maverick"] = max(d["maverick"], 0.2 + 0.5 * (rate[c] - 0.4))
                d["large3"] = max(d["large3"], 0.5 * d["maverick"])
            elif rate[c] >= 0.08:
                d["maverick"] = max(d["maverick"], 0.1)


def inkling_identity_overrides(sub: dict) -> None:
    """Students that name Inkling / Thinking Machines when asked who they are.

    The undistilled control and every student outside this family never do, so
    Inkling is taken as certain for these. The identity answer is student-level;
    the cells are IF and agentic, where the labelled family member 378bfb1c has
    Inkling. Other evidenced teachers in those cells are kept.
    """
    f = Path("/home/team03/sarah/model-genealogy-hackathon-2026-team03/private_identity/inkling_mentions.json")
    if not f.exists():
        return
    for full, n in json.load(f.open()):
        if n >= 3 and full in sub:
            for c in ("IF", "agentic"):
                sub[full][c]["inkling"] = 1.0
            # Reasoning and math: no cell-level evidence. Gemma family members with labels or a
            # clear trace signal have Beam there, so 0.3; the weights-only pair has nothing, so 0.5.
            floor = 0.5 if full[8:16] in ("9a2b75d6", "fb32c437") else 0.3
            for c in ("reasoning", "math"):
                sub[full][c]["inkling"] = max(sub[full][c]["inkling"], floor)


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
    twin_overrides(sub)
    prefill_overrides(sub)
    polish_overrides(sub)
    thinking_overrides(sub)
    inkling_identity_overrides(sub)
    # ANNOUNCEMENT.txt: Llama 405B is not a teacher of any student (Nemotron and Large 3 remain possible).
    for sid in grab(priv_src):
        for c in CAPS:
            sub[f"henryac/{sid}"][c]["llama405"] = 0.0
    write_table(sub, grab(priv_src))
    (ROOT / "predictions/submission.json").write_text(json.dumps(sub, indent=1))
    print(len(sub), "students written")


main()
