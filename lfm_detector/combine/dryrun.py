"""Score predictions on the challenge server without using a submission slot.

    from lfm_detector.combine.dryrun import score
    score({student_repo_id: {capability: {teacher: prob}}})  # -> (public, per student)

Needs the team API key in lfm_detector/.team_api_key (git-ignored).
"""

import json
from urllib.request import Request, urlopen

from lfm_detector.common import KEY_FILE

URL = "https://llmgenealogy.com/v1/submissions"
USER_AGENT = "ModelGenealogyStarter/0.1.0"


def request(predictions: dict, *, dry_run: bool, headers=None) -> Request:
    req = Request(
        URL + ("?dry_run=true" if dry_run else ""),
        data=json.dumps(predictions, allow_nan=False).encode(),
        headers={
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            **(headers or {}),
        },
    )
    req.add_unredirected_header(
        "Authorization", f"Bearer {KEY_FILE.read_text().strip()}"
    )
    return req


def score(predictions: dict) -> tuple[float, dict]:
    with urlopen(request(predictions, dry_run=True), timeout=60) as r:
        res = json.load(r)
    return res["public_score"], res["public_student_scores"]
