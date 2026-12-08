"""Constants and paths shared by every lfm_detector script.

Large inputs live outside git. Their locations default to the hackathon repo layout and
can be overridden with environment variables:

    LFM_STUDENTS   raw student outputs: results/ and results_extra/
                   (default: <repo>/students)
    LFM_RESPONSES  raw teacher responses: <bench>/temp{0,1}/<teacher>.jsonl
                   (default: <repo>/responses)
    LFM_WORK       intermediate files: students_text.jsonl, teach.jsonl
                   (default: lfm_detector/work, git-ignored)
"""

import json
import os
from pathlib import Path

PKG = Path(__file__).resolve().parent
REPO = PKG.parent
DATA = PKG / "data"
PREDICTIONS = PKG / "predictions" / "loso"
SUBMISSIONS = PKG / "submissions"
KEY_FILE = PKG / ".team_api_key"

STUDENTS = Path(os.environ.get("LFM_STUDENTS", REPO / "students"))
RESPONSES = Path(os.environ.get("LFM_RESPONSES", REPO / "responses"))
WORK = Path(os.environ.get("LFM_WORK", PKG / "work"))
STUDENTS_TEXT = WORK / "students_text.jsonl"
TEACH = WORK / "teach.jsonl"

# Order matters: it is the classifier's output order.
TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
]
LABELED = TEACHERS[:6]  # teachers that appear in the public answer keys
CAPS = {
    "reasoning": ("gpqa", "hle"),
    "math": ("gsm8k", "math500"),
    "IF": ("ifeval", "ifbench"),
    "agentic": ("bfcl", "tau"),
}
BENCH_CAP = {b: c for c, bs in CAPS.items() for b in bs}
MAX_CHARS = 3000  # classifier input is truncated to this many characters


def load_json(path):
    with open(path) as f:
        return json.load(f)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def student_files():
    """Raw student result files, in a stable order (both the flat node layout and the
    results/{public,private}/ layout work)."""
    return [
        (d, f)
        for d in ("results", "results_extra")
        for f in sorted((STUDENTS / d).rglob("*.jsonl"))
        if not f.name.endswith(".smoke.jsonl")
    ]
