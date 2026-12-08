"""Official submission (uses one of the team's submission slots).

    python -m lfm_detector.combine.submit <predictions.json> <result.json>
        [--deadline 2026-12-06T02:29:30+00:00]

Retries on HTTP 429 with the same Idempotency-Key, so a retry never spends a second
slot. With --deadline, gives up once that time has passed.
"""

import argparse
import datetime
import json
import time
import uuid
from urllib.error import HTTPError
from urllib.request import urlopen

from lfm_detector.combine.dryrun import request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("result")
    ap.add_argument("--deadline", type=datetime.datetime.fromisoformat)
    args = ap.parse_args()
    with open(args.predictions) as f:
        predictions = json.load(f)
    headers = {"Idempotency-Key": str(uuid.uuid4())}
    while (
        args.deadline is None
        or datetime.datetime.now(datetime.timezone.utc) < args.deadline
    ):
        try:
            with urlopen(
                request(predictions, dry_run=False, headers=headers), timeout=60
            ) as r:
                res = json.load(r)
        except HTTPError as e:
            if e.code != 429:
                raise SystemExit(f"HTTP {e.code}: {e.read()[:300]!r}") from e
            wait = float(e.headers.get("Retry-After") or 5)
            print(f"429, retry in {wait:.0f}s", flush=True)
            time.sleep(min(max(wait, 1), 30))
            continue
        with open(args.result, "w") as f:
            json.dump(res, f, indent=1)
        print("OK", json.dumps(res.get("submission")))
        return
    raise SystemExit("deadline passed, not submitted")


if __name__ == "__main__":
    main()
