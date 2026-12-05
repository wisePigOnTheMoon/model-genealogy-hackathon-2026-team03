"""Score every student's thinking-on output against every teacher.

Trains two bag-of-n-grams classifiers on teacher text (first 600 characters,
to match the students' 160-token outputs):
  trace classifier   teachers' reasoning traces  (6 reasoning teachers)
  reply classifier   teachers' visible replies   (all 8 teachers)
Each also gets a "gemma-base" class built from the two public Gemma students
labelled as having no teacher. Students are then scored per capability on the
twelve think_probe prompts.

    uv run --no-project --with scikit-learn python probes/build_evidence.py

Writes probes/results/evidence.json.
"""

import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).parent
CAPS = ["reasoning", "math", "IF", "agentic"]
N = 600
NONE_GEMMA = ["1332faafd21c4f19a6ed208fd74dd9dd", "f1321ca9de0140ae86ae18a27c821e39"]
TRACE_MARK = re.compile(
    r"^\s*(<\|channel>thought\n?|<\|channel\|>analysis<\|message\|>|<\|inner_prefix\|>|<think>)"
)


def split_output(raw: str) -> tuple[str, str]:
    """Return (kind, text): kind is trace, tool_calls or reply."""
    m = TRACE_MARK.match(raw)
    if m:
        return "trace", raw[m.end() :][:N]
    if raw.lstrip().startswith("<|tool_call>"):
        return "tool_calls", raw[:N]
    return "reply", re.sub(r"<[^>\n]{0,20}\|>", "", raw)[:N]


def load_teachers():
    rows = [json.loads(line) for line in (HERE / "results/capability_teachers.jsonl").open()]
    for r in json.load((HERE / "results/think_teachers.json").open()):
        if r["reply"] is not None:
            rows.append({**r, "id": f"think-{r['capability']}-{r['prompt']}"})
    return rows


def model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False,
                        token_pattern=r"[A-Za-z]+(?:['’][a-z]+)?|\d|[^\sA-Za-z\d]"),
        LogisticRegression(C=20, max_iter=2000),
    )


def fit(texts, labels, groups, name):
    labels = np.array(labels)
    pred = cross_val_predict(model(), texts, labels, groups=groups, cv=GroupKFold(5))
    teacher = labels != "gemma-base"
    classes = sorted(set(labels))
    confusion = {a: {b: int(((labels == a) & (pred == b)).sum()) for b in classes} for a in classes}
    clf = model().fit(texts, labels)
    print(f"{name}: n={len(texts)} held-out-prompt accuracy={float((pred == labels)[teacher].mean()):.3f}")
    for a in classes:
        print("   ", a.ljust(11), {b: n for b, n in confusion[a].items() if n})
    return clf, {"n": len(texts), "cv_accuracy": float((pred == labels)[teacher].mean()), "confusion": confusion}


def main() -> None:
    teachers = load_teachers()
    students = {}
    for f in sorted(glob.glob(str(HERE / "results/think/*.json"))):
        students[os.path.basename(f)[:-5]] = json.load(open(f))["rows"]

    t_text, t_lab, t_grp, r_text, r_lab, r_grp = [], [], [], [], [], []
    for r in teachers:
        if r["reasoning"].strip():
            t_text.append(r["reasoning"][:N]); t_lab.append(r["teacher"]); t_grp.append(r["id"])
        if r["reply"].strip():
            r_text.append(r["reply"][:N]); r_lab.append(r["teacher"]); r_grp.append(r["id"])
    for sid in NONE_GEMMA:
        for row in students[sid]:
            key = f"think-{row['capability']}-{row['prompt']}"
            kind, text = split_output(row["output"])
            if row["mode"] == "think_on" and kind == "trace":
                t_text.append(text); t_lab.append("gemma-base"); t_grp.append(key)
            if row["mode"] == "default" and kind == "reply":
                r_text.append(text); r_lab.append("gemma-base"); r_grp.append(key)

    trace_clf, trace_val = fit(t_text, t_lab, t_grp, "trace classifier")
    reply_clf, reply_val = fit(r_text, r_lab, r_grp, "reply classifier")

    out = {"validation": {"trace": trace_val, "reply": reply_val}, "students": {}, "teachers": {}}
    for r in teachers:
        if r["id"].startswith("think-"):
            out["teachers"].setdefault(r["id"], {})[r["teacher"]] = {
                "trace": r["reasoning"][:320], "reply": r["reply"][:320]}
    for sid, rows in students.items():
        per_cap = defaultdict(list)
        for row in rows:
            if row["mode"] != "think_on":
                continue
            kind, text = split_output(row["output"])
            if kind == "tool_calls":
                probs, used = {}, "none"
            else:
                clf, used = (trace_clf, "trace") if kind == "trace" else (reply_clf, "reply")
                probs = dict(zip(clf.classes_, map(float, clf.predict_proba([text])[0])))
            per_cap[row["capability"]].append(
                {"prompt": row["prompt"], "kind": kind, "classifier": used,
                 "text": text[:320], "probs": probs})
        summary = {}
        for cap in CAPS:
            scored = [x for x in per_cap[cap] if x["probs"]]
            kinds = sorted({x["kind"] for x in per_cap[cap]})
            mean = {}
            for x in scored:
                for k, v in x["probs"].items():
                    mean[k] = mean.get(k, 0.0) + v / len(scored)
            ranked = sorted(mean.items(), key=lambda kv: -kv[1])
            summary[cap] = {"kinds": kinds, "ranked": ranked[:4]}
        out["students"][sid] = {"rows": dict(per_cap), "summary": summary}
    (HERE / "results/evidence.json").write_text(json.dumps(out))
    print("wrote evidence.json for", len(out["students"]), "students")


if __name__ == "__main__":
    main()
