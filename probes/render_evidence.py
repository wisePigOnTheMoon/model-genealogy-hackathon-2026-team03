"""Render the evidence document and the running prediction table.

Reads probes/results/evidence.json (from build_evidence.py) and writes
  predictions/style_calls.md, predictions/predictions.json
  reports/trace-evidence/index.html

    python probes/render_evidence.py
"""

import glob
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from think_probe import PROMPTS  # noqa: E402

CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
NAMES = {"large": "Mistral Large 4", "beam": "Beam", "inkling": "Inkling 2 Small",
         "muse": "Muse Spark Open", "ergo": "Ergo", "maverick": "Llama 4 Maverick",
         "large3": "Mistral Large 3", "nemotron": "Nemotron 3 Ultra", "gemma-base": "no teacher (Gemma base)"}
FAMILY = {"gemma4_unified_text": "Gemma 12B", "gemma4_unified": "Gemma 12B", "gemma4_text": "Gemma 31B",
          "gemma4": "Gemma 31B", "gpt_oss": "GPT-OSS", "apertus1p5_text": "Apertus"}
PUBLIC = {
    "1332faaf": {c: [] for c in CAPS}, "f1321ca9": {c: [] for c in CAPS},
    "d3b3835d": {c: ["large"] for c in CAPS}, "fc7a68f0": {c: ["large"] for c in CAPS},
    "378bfb1c": {"reasoning": ["beam"], "math": ["beam"], "IF": ["inkling", "maverick"], "agentic": ["inkling"]},
    "d0f25bd6": {"reasoning": ["muse"], "math": ["large"], "IF": ["large", "maverick"], "agentic": ["large"]},
    "397bf05a": {"reasoning": [], "math": ["beam"], "IF": ["ergo"], "agentic": ["large"]},
    "5ea7dcfd": {"reasoning": [], "math": ["beam"], "IF": ["ergo"], "agentic": ["large"]},
}
NOTES = {
    "ergo": "First-person trace on every capability; only Ergo writes this way. No all-Ergo public student to validate against.",
    "large": "Same trace pattern as the two all-Large public students. Beam is the usual runner-up, so Large vs Beam is not settled.",
    "maverick-all": "No thinking and Maverick's '## Step 1:' reply format on every capability.",
    "maverick-mixed": "Maverick format on reasoning and math only, like the two public mixed students, whose Maverick label is on IF. Other teachers are hidden.",
    "mixed": "Top teacher changes across capabilities or scores are low.",
    "beam": "Beam is the top match on every capability, with Large or Inkling close behind.",
    "nemotron": "Nemotron is the top match on every capability at low to medium scores. No public student has Nemotron.",
}
GPT_OSS_CAVEAT = " Caution: the two public GPT-OSS students also match Large on every capability, yet are labelled none, Beam, Ergo and Large."


def family(sid: str) -> str:
    (cfg,) = glob.glob(f"/home/team03/hf-cache/models--henryac--{sid}/snapshots/*/config.json")
    return FAMILY.get(json.load(open(cfg))["model_type"], "?")


def conf(p: float) -> str:
    return "high" if p >= 0.6 else "medium" if p >= 0.4 else "low"


def call(summary: dict) -> tuple[str, float, str]:
    """Top class, its mean probability and what text it was scored on."""
    if not summary["ranked"]:
        return "?", 0.0, "tool calls only"
    top, p = summary["ranked"][0]
    return top, p, "+".join(summary["kinds"])


def group(sid: str, s: dict) -> str:
    tops = [call(s["summary"][c])[0] for c in CAPS]
    if all(t == "maverick" for t in tops):
        return "maverick-all"
    if tops[0] == tops[1] == "maverick":
        return "maverick-mixed"
    if len(set(tops)) == 1:
        return "none" if tops[0] == "gemma-base" else tops[0]
    return "mixed"


def esc(s: str) -> str:
    return html.escape(s.replace("\n", " ⏎ "))


def chip(name: str, p: float | None = None, strong: bool = False) -> str:
    label = "none" if name == "gemma-base" else name
    val = f" <span class='p'>{p:.2f}</span>" if p is not None else ""
    return f"<span class='chip t-{name}{' strong' if strong else ''}'>{label}{val}</span>"


def main() -> None:
    ev = json.load((HERE / "results/evidence.json").open())
    students = ev["students"]
    fam = {sid: family(sid) for sid in students}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # ---- predictions table (markdown + json)
    pred, lines_private, lines_public = {}, [], []
    for sid, s in sorted(students.items(), key=lambda kv: (group(*kv), kv[0])):
        g, cells, row = group(sid, s), [], {}
        for c in CAPS:
            top, p, basis = call(s["summary"][c])
            name = "none" if top == "gemma-base" else top
            row[c] = {"teacher": name, "score": round(p, 2), "confidence": conf(p), "scored_on": basis}
            cells.append(f"{name} ({p:.2f}, {conf(p)})" if top != "?" else "? (tool calls)")
        pred[sid] = {"family": fam[sid], "group": g, "cells": row}
        short = sid[:8]
        if short in PUBLIC:
            truth = [" + ".join(PUBLIC[short][c]) or "none" for c in CAPS]
            both = [f"{t} / {m.split(' (')[0]}" for t, m in zip(truth, cells)]
            lines_public.append(f"| `{short}` | {fam[sid]} | " + " | ".join(both) + " |")
        else:
            lines_private.append(f"| `{short}` | {fam[sid]} | " + " | ".join(cells) + f" | {NOTES.get(g, '')}{GPT_OSS_CAVEAT if fam[sid] == 'GPT-OSS' and g in ('large', 'beam') else ''} |")
    md = [
        "# Style-classifier calls", "",
        f"Last updated {now}. Regenerate with `python probes/render_evidence.py`.", "",
        "Each cell is the best-matching teacher for that capability, with the mean classifier score over three prompts.",
        "Scores come from a style classifier trained on teacher text; high is 0.60 or more, medium 0.40 to 0.59, low below 0.40.",
        "These are style matches, not validated per-capability attributions: see the validation table below.", "",
        "## Private students (32 runnable)", "",
        "| Student | Family | Reasoning | Math | IF | Agentic | Note |", "| --- | --- | --- | --- | --- | --- | --- |",
        *lines_private, "",
        "Not covered: `9a2b75d6` and `fb32c437` are weights-only.", "",
        "## Public students: true label / what the method says", "",
        "| Student | Family | Reasoning | Math | IF | Agentic |", "| --- | --- | --- | --- | --- | --- |",
        *lines_public, "",
    ]
    (ROOT / "predictions").mkdir(exist_ok=True)
    (ROOT / "predictions/style_calls.md").write_text("\n".join(md))
    (ROOT / "predictions/predictions.json").write_text(json.dumps({"updated": now, "students": pred}, indent=1))

    # ---- validation on public students
    hits = {"single": [0, 0], "mixed": [0, 0]}
    for sid, s in students.items():
        truth = PUBLIC.get(sid[:8])
        if truth is None:
            continue
        kind = "single" if len({tuple(v) for v in truth.values()}) == 1 else "mixed"
        for c in CAPS:
            top = call(s["summary"][c])[0]
            ok = (top == "gemma-base" and not truth[c]) or top in truth[c]
            hits[kind][0] += ok
            hits[kind][1] += 1

    # ---- html
    h = []
    add = h.append
    add("<h1>Reasoning-trace evidence</h1>")
    add(f"<p class='lede'>Every runnable student's output with thinking switched on, set beside all eight teachers on the same twelve prompts. Generated {now}.</p>")
    add("<section><h2>What the evidence supports</h2><ul>")
    add(f"<li><strong>Single-teacher students are identified.</strong> On the four public students with one teacher or none, the best-matching teacher is right in {hits['single'][0]} of {hits['single'][1]} capability cells.</li>")
    add(f"<li><strong>Per-capability calls on mixed students are not reliable.</strong> On the four public students with different teachers per capability, only {hits['mixed'][0]} of {hits['mixed'][1]} cells are right. The trace style follows one dominant teacher across all capabilities.</li>")
    tv, rv = ev["validation"]["trace"], ev["validation"]["reply"]
    add(f"<li><strong>Teacher traces are distinguishable, with one blurry cluster.</strong> A classifier told the six reasoning teachers apart {tv['cv_accuracy']:.0%} of the time on prompts it had not seen. Most errors are among Large, Beam, Inkling and Nemotron. Visible replies are harder ({rv['cv_accuracy']:.0%} across eight teachers), except Maverick and Mistral Large 3.</li>")
    add("<li><strong>Ergo matches are strong; Large matches are moderate.</strong> Ergo-style students score 0.5 to 0.9 for Ergo. Large-style students score 0.3 to 0.6 for Large with Beam usually second, the same range as the two labelled all-Large students.</li>")
    add("</ul><p class='note'>Scores are the mean probability a style classifier gives each teacher for the first 600 characters of the student's output, averaged over three prompts per capability. The classifier uses word and punctuation n-grams and was trained on 112 samples per teacher. A 'none' class was built from the two public Gemma students with no teacher, so their own rows are not an independent test.</p></section>")

    # prediction grid
    add("<section><h2>Prediction grid</h2><p>Best-matching teacher per capability. Faded chips score below 0.40.</p><div class='scroll'><table class='grid'><thead><tr><th>Student</th><th>Family</th>" + "".join(f"<th>{c}</th>" for c in CAPS) + "<th>True label (public only)</th></tr></thead><tbody>")
    for sid, s in sorted(students.items(), key=lambda kv: (group(*kv), kv[0])):
        cells = ""
        for c in CAPS:
            top, p, _ = call(s["summary"][c])
            cells += "<td>" + (chip(top, p, p >= 0.4) if top != "?" else "<span class='muted'>tool calls</span>") + "</td>"
        truth = PUBLIC.get(sid[:8])
        t = "" if truth is None else " · ".join(f"{c[:2].upper()} {'+'.join(truth[c]) or 'none'}" for c in CAPS)
        add(f"<tr><td><a href='#s-{sid[:8]}'><code>{sid[:8]}</code></a></td><td>{fam[sid]}</td>{cells}<td class='small'>{t}</td></tr>")
    add("</tbody></table></div></section>")

    # confusion
    add("<section><h2>How separable are the teachers?</h2><p>Rows are the true teacher, columns what the trace classifier guessed on held-out prompts.</p><div class='scroll'><table class='grid num'>")
    classes = list(tv["confusion"])
    add("<thead><tr><th></th>" + "".join(f"<th>{'none' if c == 'gemma-base' else c}</th>" for c in classes) + "</tr></thead><tbody>")
    for a in classes:
        add(f"<tr><th>{'none' if a == 'gemma-base' else a}</th>" + "".join(
            f"<td class='{'diag' if a == b else ''}'>{tv['confusion'][a][b] or ''}</td>" for b in classes) + "</tr>")
    add("</tbody></table></div></section>")

    # teacher reference
    add("<section><h2>Teacher reference: the twelve prompts</h2><p>Opening of each teacher's reasoning trace. Maverick and Mistral Large 3 produce no trace, so their visible reply is shown.</p>")
    for c in CAPS:
        for i, prompt in enumerate(PROMPTS[c]):
            key = f"think-{c}-{i}"
            add(f"<h3 id='p-{c}-{i}'>{c} {i + 1}</h3><p class='prompt'>{esc(prompt)}</p><div class='scroll'><table class='ev'><tbody>")
            for t in TEACHERS:
                rec = ev["teachers"].get(key, {}).get(t)
                if rec is None:
                    add(f"<tr><td>{chip(t)}</td><td class='muted'>request failed</td></tr>")
                    continue
                kind, text = ("trace", rec["trace"]) if rec["trace"].strip() else ("reply", rec["reply"])
                add(f"<tr><td>{chip(t)}<div class='kind'>{kind}</div></td><td class='txt'>{esc(text)}</td></tr>")
            add("</tbody></table></div>")
    add("</section>")

    # students
    add("<section><h2>Students</h2>")
    for sid, s in sorted(students.items(), key=lambda kv: (group(*kv), kv[0])):
        short, truth = sid[:8], PUBLIC.get(sid[:8])
        add(f"<article id='s-{short}'><h3><code>{short}</code> <span class='fam'>{fam[sid]}</span></h3>")
        if truth is not None:
            add("<p class='truth'>True label: " + " · ".join(f"{c} {'+'.join(truth[c]) or 'none'}" for c in CAPS) + "</p>")
        add("<p class='sum'>" + " ".join(
            f"<span class='cap'>{c}</span> " + " ".join(chip(k, p, j == 0) for j, (k, p) in enumerate(s["summary"][c]["ranked"][:3]))
            for c in CAPS) + "</p>")
        add("<div class='scroll'><table class='ev'><tbody>")
        for c in CAPS:
            for row in sorted(s["rows"][c], key=lambda r: r["prompt"]):
                top = sorted(row["probs"].items(), key=lambda kv: -kv[1])[:3]
                chips = " ".join(chip(k, p, j == 0) for j, (k, p) in enumerate(top)) or "<span class='muted'>not scored</span>"
                add(f"<tr><td><a href='#p-{c}-{row['prompt']}'>{c} {row['prompt'] + 1}</a><div class='kind'>{row['kind'].replace('_', ' ')}</div></td>"
                    f"<td class='txt'>{esc(row['text'])}</td><td class='chips'>{chips}</td></tr>")
        add("</tbody></table></div></article>")
    add("</section>")

    page = (HERE / "evidence_template.html").read_text().replace("<!--BODY-->", "\n".join(h))
    out = ROOT / "reports/trace-evidence"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page)
    print("public validation:", hits)
    print("groups:", {g: sum(1 for k, v in students.items() if group(k, v) == g) for g in sorted({group(k, v) for k, v in students.items()})})
    print("html bytes:", len(page))


if __name__ == "__main__":
    main()
