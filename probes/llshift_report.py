"""Likelihood-shift table from results/llshift: per student, capability and teacher.

shift = (NLL_base - NLL_student) per token on that teacher's text (reasoning +
reply), averaged over prompts. "dc" is the same table double-centred within an
architecture and capability: student mean and teacher mean removed.

    python probes/llshift_report.py [student-prefix ...]
"""

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CACHE = "/home/team03/hf-cache"
BASES = {"gemma4_unified_text": "1332faaf", "gemma4_text": "f1321ca9"}
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]


def load(path: str) -> dict:
    return {(r["teacher"], r["id"]): r for r in map(json.loads, open(path))}


def arch(sid: str) -> str:
    return json.load(open(glob.glob(f"{CACHE}/models--henryac--{sid}*/snapshots/*/config.json")[0]))["model_type"]


def truth(sid: str) -> dict:
    hits = glob.glob(f"{CACHE}/models--henryac--{sid}*/snapshots/*/answer_key.json")
    return json.load(open(hits[0]))["token_ground_truth"] if hits else {}


def main() -> None:
    files = {Path(p).stem[:8]: p for p in glob.glob(str(HERE / "results/llshift/*.jsonl"))}
    groups = defaultdict(list)
    for sid in files:
        if sid not in BASES.values():
            groups[arch(sid)].append(sid)
    for a, sids in groups.items():
        if BASES[a] not in files:
            continue
        base = load(files[BASES[a]])
        sids = sorted(sids)
        table = np.full((len(sids), len(CAPS), len(TEACHERS)), np.nan)
        for i, sid in enumerate(sids):
            rows = load(files[sid])
            if len(rows) < len(base):
                continue
            for c, cap in enumerate(CAPS):
                for t, teacher in enumerate(TEACHERS):
                    vals = []
                    for key, r in rows.items():
                        if key[0] != teacher or r["capability"] != cap:
                            continue
                        b = base[key]
                        n = r["reason_n"] + r["reply_n"]
                        if n:
                            vals.append((b["reason_nll"] + b["reply_nll"] - r["reason_nll"] - r["reply_nll"]) / n)
                    table[i, c, t] = np.mean(vals)
        ok = ~np.isnan(table[:, 0, 0])
        dc = table - np.nanmean(table, axis=2, keepdims=True)
        dc = dc - np.nanmean(dc[ok], axis=0, keepdims=True)
        want = sys.argv[1:]
        print(f"\n===== {a}: {ok.sum()} students, base {BASES[a]} =====")
        hit = tot = 0
        for i, sid in enumerate(sids):
            if not ok[i]:
                continue
            key = truth(sid)
            show = (not want and key) or any(sid.startswith(w) for w in want)
            for c, cap in enumerate(CAPS):
                true = {t for t, v in key.get(cap, {}).items() if v > 0}
                if key and true:
                    tot += 1
                    hit += TEACHERS[int(np.argmax(dc[i, c]))] in true
                if show:
                    cells = " ".join(
                        f"{t[:5]}{'*' if t in true else ' '}{table[i, c, j]:+.3f}/{dc[i, c, j]:+.3f}"
                        for j, t in enumerate(TEACHERS)
                    )
                    top = TEACHERS[int(np.argmax(dc[i, c]))]
                    print(f"{sid} {cap:9} top={top:8} {cells}")
        print(f"labelled cells where double-centred top-1 is a true teacher: {hit}/{tot}")
        np.save(HERE / f"results/llshift/table_{a}.npy", table)
        (HERE / f"results/llshift/table_{a}.json").write_text(json.dumps({"students": sids, "caps": CAPS, "teachers": TEACHERS}))


if __name__ == "__main__":
    main()
