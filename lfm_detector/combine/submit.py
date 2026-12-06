"""Official submission (uses a slot). python submit.py <file.json> <out.json>"""

import datetime
import json
import sys
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

URL = "https://llmgenealogy.com/v1/submissions"
KEY = (Path(__file__).resolve().parent.parent / ".team_api_key").read_text().strip()
body = json.dumps(json.load(open(sys.argv[1])), allow_nan=False).encode()
idem = str(uuid.uuid4())
stop = datetime.datetime(2026, 12, 6, 2, 29, 30, tzinfo=datetime.timezone.utc)
while datetime.datetime.now(datetime.timezone.utc) < stop:
    req = Request(
        URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "ModelGenealogyStarter/0.1.0",
            "Idempotency-Key": idem,
        },
    )
    req.add_unredirected_header("Authorization", f"Bearer {KEY}")
    try:
        with urlopen(req, timeout=60) as r:
            res = json.load(r)
        json.dump(res, open(sys.argv[2], "w"), indent=1)
        print("OK", json.dumps(res.get("submission")))
        break
    except HTTPError as e:
        if e.code == 429:
            w = float(e.headers.get("Retry-After") or 5)
            print(f"429, retry in {w:.0f}s", flush=True)
            time.sleep(min(max(w, 1), 30))
        else:
            print("HTTP", e.code, e.read()[:300])
            break
else:
    print("STOPPED before deadline guard")
