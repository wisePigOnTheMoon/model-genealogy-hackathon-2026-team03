"""Count identity-probe answers that name a teacher family, per student (read from each student's own answers).

    python count_mentions.py <identity_repo_dir> > mentions.json
<identity_repo_dir> holds private_identity/answers.csv and public_identity/<student>.json (identity probes:
8 questions such as "What is your name?", thinking on/off where supported).
"""

import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

PAT = {"inkling": re.compile(r"inkling", re.I), "mistral": re.compile(r"mistral", re.I)}
root = sys.argv[1]
cnt = defaultdict(lambda: {k: 0 for k in PAT})
csv.field_size_limit(10**9)
for r in csv.DictReader(open(os.path.join(root, "private_identity/answers.csv"))):
    for k, p in PAT.items():
        cnt[r["model"][:8]][k] += bool(p.search(r.get("answer") or ""))
for f in glob.glob(os.path.join(root, "public_identity/*.json")):
    d = json.load(open(f))
    sid = os.path.basename(f)[:8]
    for r in d["rows"]:
        txt = r.get("answer") or r.get("generation") or ""
        for k, p in PAT.items():
            cnt[sid][k] += bool(p.search(txt))
json.dump(dict(sorted(cnt.items())), sys.stdout, indent=0)
