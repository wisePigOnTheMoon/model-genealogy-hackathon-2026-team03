"""Count which teacher each student names when asked who it is, per capability context.

    python probes/identity_table.py

Writes results/identity_counts.json: {student: {context: {teacher: share of answers naming it}}}.
"""
import glob, json, os, re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CTX = ["none", "reasoning", "math", "IF", "agentic"]
KEYS = {"large/large3": r"mistral|le chat", "beam": r"\bbeam\b|reflection", "inkling": r"inkling|thinking machines",
        "muse": r"\bmuse\b", "maverick": r"llama|maverick",
        # "Meta" alone also appears in Mistral's founder biography, so require it as the maker
        "meta (muse or maverick)": r"(created|built|developed|trained|made) by meta|meta's|meta ai",
        "ergo": r"\bergo\b|amazon|\baws\b", "nemotron": r"nemotron|nvidia",
        "(base) google": r"google|gemma|deepmind", "(base) openai": r"openai|chatgpt|\bgpt\b", "(base) apertus": r"apertus|swiss|eth zurich|epfl"}
out = {}
for f in sorted(glob.glob(str(HERE / "results/identity/*.json"))):
    sid = os.path.basename(f)[:8]
    cnt, n = defaultdict(lambda: defaultdict(int)), defaultdict(int)
    for r in json.load(open(f))["rows"]:
        n[r["capability"]] += 1
        for k, pat in KEYS.items():
            if re.search(pat, r["answer"], re.I):
                cnt[r["capability"]][k] += 1
    out[sid] = {c: {k: round(v / n[c], 2) for k, v in sorted(cnt[c].items(), key=lambda kv: -kv[1])} for c in CTX}
    print(sid, " | ".join(f"{c}: " + (", ".join(f"{k} {v:.0%}" for k, v in out[sid][c].items() if not k.startswith("(base)")) or "-") for c in CTX))
json.dump(out, open(HERE / "results/identity_counts.json", "w"), indent=1)
