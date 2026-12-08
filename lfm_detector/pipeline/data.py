"""Parse raw student and teacher outputs and the public answer keys."""

import json
import re
from functools import cache
from pathlib import Path

from lfm_detector.common import (
    BENCH_CAP,
    DATA,
    LABELED,
    RESPONSES,
    TEACHERS,
    student_files,
)

# Thinking/answer split for each chat format in the student generations.
_THINK_SPLITS = [
    re.compile(r"^<\|channel>thought\n?(.*?)<channel\|>(.*)$", re.S),  # Gemma 4
    re.compile(
        r"^<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>"
        r".*?<\|channel\|>final<\|message\|>(.*)$",
        re.S,
    ),  # gpt-oss
    re.compile(r"^<think>(.*?)</think>(.*)$", re.S),
]
_THINK_START = re.compile(r"^(<\|channel>thought|<\|channel\|>analysis|<think>)")
_SPECIAL = re.compile(
    r"<\|[^|>]{0,40}\|>|<\|[a-z_]{1,30}>|<[a-z_]{1,30}\|>"
    r"|<eos>|<end_of_turn>|</?s>|<\|eot_id\|>"
)


def _clean(s: str) -> str:
    return _SPECIAL.sub("", s).strip()


def split_student(text: str) -> tuple[str, str]:
    """(thinking, answer) with chat-format special tokens removed.

    thinking is '' when the format has none."""
    for pat in _THINK_SPLITS:
        m = pat.match(text)
        if m:
            return _clean(m.group(1)), _clean(m.group(2))
    if _THINK_START.match(text):  # truncated inside the thinking
        return _clean(re.sub(r"^<\|channel>thought|^<think>", "", text)), ""
    return "", _clean(text)


@cache
def students() -> dict:
    """sid -> list of parsed records (bench, cap, id, temp, think, answer, ...)."""
    out = {}
    for src, f in student_files():
        recs = out.setdefault(f.stem, [])
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                think, ans = split_student(r["text"])
                recs.append(
                    dict(
                        bench=r["benchmark"],
                        cap=BENCH_CAP[r["benchmark"]],
                        id=str(r["id"]),
                        temp=r["temperature"],
                        src=src,
                        think=think,
                        answer=ans,
                        n_tokens=r["n_tokens"],
                        finish=r["finish_reason"],
                        arch=r["architecture"],
                    )
                )
    return out


def _tool_calls_text(resp: dict) -> str:
    try:
        calls = resp["response"]["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, TypeError):
        return ""
    return "\n".join(
        f"{c.get('function', {}).get('name')}({c.get('function', {}).get('arguments')})"
        for c in calls
    )


@cache
def teachers() -> dict:
    """(teacher, bench, temp) -> {id: dict(think, answer)}, failed calls skipped."""
    out = {}
    for b in BENCH_CAP:
        for temp in (0, 1):
            for t in TEACHERS:
                p = RESPONSES / b / f"temp{temp}" / f"{t}.jsonl"
                if not p.exists():
                    continue
                d = {}
                with open(p) as fh:
                    for line in fh:
                        r = json.loads(line)
                        if r.get("error") or r.get("status") != 200:
                            continue
                        rid = str(r.get("id", r.get("idx")))
                        think = (r.get("reasoning") or "").strip()
                        ans = (r.get("content") or "") + "\n" + _tool_calls_text(r)
                        d[rid] = dict(think=think, answer=ans.strip())
                out[(t, b, float(temp))] = d
    return out


@cache
def labels() -> dict:
    """(sid, cap, teacher) -> 0/1 for public students."""
    out = {}
    for f in sorted((DATA / "answer_keys").glob("*.json")):
        with open(f) as fh:
            g = json.load(fh)["ground_truth"]
        for cap, row in g.items():
            for t in TEACHERS:
                # large3/nemotron are graded but never a public student's teacher
                out[(Path(f).stem, cap, t)] = int(row[t]) if t in LABELED else 0
    return out
