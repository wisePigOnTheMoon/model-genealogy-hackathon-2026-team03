"""Teacher model with no neural reference: a bag-of-n-grams classifier trained on teacher text only,
applied to each student's own generations. Uses no base model, no other student, no answer key.

    uv run --no-project --with scikit-learn --with numpy python probes/textonly_teacher_id.py
Writes results/textonly/scores.json: student -> [capability][teacher] mean log-probability.
"""
import glob, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

HERE = Path(__file__).parent
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
CAP = {"gsm8k": "math", "math500": "math", "gpqa": "reasoning", "hle": "reasoning", "ifeval": "IF", "ifbench": "IF", "bfcl": "agentic", "tau": "agentic"}
SRC = "/home/team03/kevin/model-genealogy-hackathon-2026-team03/students/results"
MARK = re.compile(r"<\|?[a-z_]+\|?>|<\|[a-z_]+\|>")
N = 2000
def clean(t): return MARK.sub(" ", (t or "").replace("<|channel>thought", " ").replace("analysis<|message|>", " ").replace("final<|message|>", " ")).strip()[:N]

rows = [json.loads(l) for l in open(HERE / "results/capability_teachers_v2.jsonl")]
X = [((r["reasoning"] or "") + "\n" + r["reply"])[:N] for r in rows]; y = [T.index(r["teacher"]) for r in rows]
split = np.array([r["split"] == "held" for r in rows])
feats = make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True, max_features=200000))
clf = make_pipeline(feats, LogisticRegression(C=5, max_iter=300))
Xa, ya = np.array(X, dtype=object), np.array(y)
clf.fit(Xa[~split], ya[~split])
print("teacher-ID accuracy on held-out teacher text:", round(float((clf.predict(Xa[split]) == ya[split]).mean()), 3), "of", int(split.sum()))
out = {}
for f in sorted(glob.glob(f"{SRC}/*.jsonl")):
    if not re.fullmatch(r"[0-9a-f]{32}\.jsonl", Path(f).name): continue
    texts, caps = [], []
    for line in open(f):
        r = json.loads(line); t = clean(r.get("text"))
        if len(t) >= 40: texts.append(t); caps.append(CAP[r["benchmark"]])
    lp = clf.predict_log_proba(np.array(texts, dtype=object))
    out[Path(f).name[:8]] = [[float(np.mean([lp[i][k] for i in range(len(texts)) if caps[i] == c] or [np.nan])) for k in range(8)] for c in CAPS]
(HERE.parent / "results/textonly").mkdir(parents=True, exist_ok=True)
json.dump(out, open(HERE.parent / "results/textonly/scores.json", "w"))
print("students scored:", len(out))
