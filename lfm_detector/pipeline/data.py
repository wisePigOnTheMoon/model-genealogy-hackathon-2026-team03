"""Load student outputs, teacher responses and public answer keys into plain Python structures."""

import glob
import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAPS = {
    "reasoning": ("gpqa", "hle"),
    "math": ("gsm8k", "math500"),
    "IF": ("ifeval", "ifbench"),
    "agentic": ("bfcl", "tau"),
}
BENCH_CAP = {b: c for c, bs in CAPS.items() for b in bs}
LABELED = ("large", "beam", "inkling", "muse", "ergo", "maverick")
EXTRA = ("large3", "nemotron")  # collected, not in the public answer keys
TEACHERS = LABELED + EXTRA

# Chat-format markers in student generations (Gemma 4, gpt-oss, Llama, Apertus).
_THINK_SPLITS = [
    re.compile(r"^<\|channel>thought\n?(.*?)<channel\|>(.*)$", re.S),  # Gemma 4
    re.compile(
        r"^<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>.*?<\|channel\|>final<\|message\|>(.*)$",
        re.S,
    ),  # gpt-oss
    re.compile(r"^<think>(.*?)</think>(.*)$", re.S),
]
_SPECIAL = re.compile(
    r"<\|[^|>]{0,40}\|>|<\|[a-z_]{1,30}>|<[a-z_]{1,30}\|>|<eos>|<end_of_turn>|</?s>|<\|eot_id\|>"
)


def split_student(text: str) -> tuple[str, str]:
    """(thinking, answer) with chat-format special tokens removed; thinking is '' if the format has none."""
    for pat in _THINK_SPLITS:
        m = pat.match(text)
        if m:
            return _SPECIAL.sub("", m.group(1)).strip(), _SPECIAL.sub(
                "", m.group(2)
            ).strip()
    if re.match(
        r"^(<\|channel>thought|<\|channel\|>analysis|<think>)", text
    ):  # truncated inside the thinking
        return _SPECIAL.sub(
            "", re.sub(r"^<\|channel>thought|^<think>", "", text)
        ).strip(), ""
    return "", _SPECIAL.sub("", text).strip()


@lru_cache(maxsize=None)
def students(which: str = "public") -> dict:
    """sid -> list of dicts(bench, cap, id, temp, think, answer, full, n_tokens, finish, arch, lp)"""
    out = {}
    splits = (
        ("public", "private")
        if which in ("all", "all+extra")
        else (which.replace("+extra", ""),)
    )
    dirs = ["results"] + (["results_extra"] if which.endswith("extra") else [])
    files = sorted(
        f
        for d in dirs
        for sp in splits
        for f in glob.glob(str(ROOT / f"students/{d}/{sp}/*.jsonl"))
    )
    for f in files:
        sid = Path(f).stem
        recs = out.setdefault(sid, [])
        for line in open(f):
            r = json.loads(line)
            think, ans = split_student(r["text"])
            recs.append(
                dict(
                    bench=r["benchmark"],
                    cap=BENCH_CAP[r["benchmark"]],
                    id=str(r["id"]),
                    temp=r["temperature"],
                    think=think,
                    answer=ans,
                    full=(think + "\n" + ans).strip(),
                    n_tokens=r["n_tokens"],
                    finish=r["finish_reason"],
                    arch=r["architecture"],
                    lp=[x[0] for x in r["token_logprob_rank"]],
                )
            )
    return out


def _tool_calls_text(resp: dict) -> str:
    try:
        calls = resp["response"]["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, TypeError):
        return ""
    parts = []
    for c in calls:
        fn = c.get("function", {})
        parts.append(f"{fn.get('name')}({fn.get('arguments')})")
    return "\n".join(parts)


@lru_cache(maxsize=None)
def teachers() -> dict:
    """(teacher, bench, temp) -> {id: dict(think, answer, full)}"""
    out = {}
    for b in BENCH_CAP:
        for temp in (0, 1):
            for t in TEACHERS:
                p = ROOT / f"responses/{b}/temp{temp}/{t}.jsonl"
                if not p.exists():
                    continue
                d = {}
                for line in open(p):
                    r = json.loads(line)
                    if r.get("error") or r.get("status") != 200:
                        continue
                    rid = str(r.get("id", r.get("idx")))
                    think = (r.get("reasoning") or "").strip()
                    ans = (
                        (r.get("content") or "") + "\n" + _tool_calls_text(r)
                    ).strip()
                    d[rid] = dict(
                        think=think, answer=ans, full=(think + "\n" + ans).strip()
                    )
                out[(t, b, float(temp))] = d
    return out


@lru_cache(maxsize=None)
def labels() -> dict:
    """(sid, cap, teacher) -> 0/1 for public students."""
    out = {}
    for f in glob.glob(str(ROOT / "detector/answer_keys/*.json")):
        g = json.load(open(f))["ground_truth"]
        for cap, row in g.items():
            for t, v in row.items():
                out[(Path(f).stem, cap, t)] = int(v)
            for (
                t
            ) in EXTRA:  # graded by the server too; never a teacher of a public student
                out.setdefault((Path(f).stem, cap, t), 0)
    return out
