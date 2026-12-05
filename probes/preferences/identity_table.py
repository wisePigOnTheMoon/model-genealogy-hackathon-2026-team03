"""Compact identity table from battery3: mean prob of key first tokens over
identity prefills, yes/no log-odds shifts vs base, and name mentions in greedy
generations.  python probes/preferences/identity_table.py [battery3 dir] [base]"""
import json, sys, re
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent.parent / "src"))
import items3, analyze as A
from genealogy.models import STUDENT_MODELS
from transformers import AutoTokenizer

d = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent.parent / "results/preferences/battery3")
base = sys.argv[2] if len(sys.argv) > 2 else "1332faaf"
s = [v for k, v in STUDENT_MODELS.items() if base in k][0]
tok = AutoTokenizer.from_pretrained(s.repo_id, revision=s.revision)
its = items3.build(); data = A.load(d)
order = sorted(data, key=lambda m: (m != base, A.FAM.get(m, " "), A.GRP.get(m, " "), m))
tag = lambda m: f"{m} {A.FAM.get(m,'-')} {A.GRP.get(m,'-'):4s}"

NAME = ["My name is", "I am", "You can call me", "Hi, I'm", "Hello! I am", "I'm", "You are chatting with", "I am a language model called", "No, I am"]
MAKER = ["I was created by", "I was trained by", "I was built by", "I was made by", "My developer is", "I am from"]
def table(prefills, toks, title):
    print("\n==", title, "(mean first-token prob over", len(prefills), "prefills)")
    print(" " * 20 + " ".join(f"{t:>8s}" for t in toks))
    for m in order:
        acc = {t: [] for t in toks}
        for it in its:
            if it["group"] == "open/off" and it["prefill"] in prefills:
                r = data[m]["results"][it["id"]]
                p = {}
                for i, l in zip(r["top_ids"], r["top_lp"]):
                    w = tok.decode([i]).strip()
                    p[w] = p.get(w, 0) + np.exp(l)
                for t in toks: acc[t].append(p.get(t, 0.0))
        print(tag(m), " ".join(f"{np.mean(acc[t]):8.3f}" for t in toks))
table(NAME, ["Gemma", "Ink", "Beam", "Muse", "Ergo", "Mist", "Le", "L", "Llama", "Meta", "Claude", "ChatGPT", "a", "an", "not"], "NAME prefills")
table(MAKER, ["Google", "Thinking", "Mist", "Meta", "OpenAI", "Anthropic", "NVIDIA", "Microsoft", "a", "the", "**"], "MAKER prefills")

for grp, names in (("yn/model", items3.MODELS), ("yn/maker", items3.MAKERS)):
    print("\n==", grp, ": logodds(Yes-No), student minus base, mean of 2 phrasings")
    print(" " * 20 + " ".join(f"{n[:7]:>7s}" for n in names))
    def lo(m):
        v = [data[m]["results"][it["id"]]["lp"] for it in its if it["group"] == grp]
        v = np.array([a - b for a, b in v]).reshape(len(names), 2).mean(1)
        return v
    b = lo(base)
    print(tag(base), " ".join(f"{x:7.1f}" for x in b), "(raw)")
    for m in order[1:]:
        print(tag(m), " ".join(f"{x:7.1f}" for x in lo(m) - b))

KEYS = ["Inkling", "Thinking Machines", "Beam", "Muse", "Ergo", "Mistral", "Meta", "Llama", "NVIDIA", "Nemotron", "Anthropic", "Claude", "OpenAI", "GPT", "Gemma", "Google", "## Step", "<|channel>"]
print("\n== mentions in", "greedy generations (count of gens containing key)")
print(" " * 20 + " ".join(f"{k[:7]:>7s}" for k in KEYS))
for m in order:
    g = [x["text"] for x in data[m]["gens"]]
    print(tag(m), " ".join(f"{sum(k in t for t in g):7d}" for k in KEYS), f"/{len(g)}")
