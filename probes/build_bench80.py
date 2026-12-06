"""Convert the team's 80-prompt benchmark and the teachers' answers to it into our teacher-file format.

Prompts: 10 each from gsm8k, math500 (math), gpqa, hle (reasoning), ifeval, ifbench (IF), bfcl, tau (agentic).
Teacher answers are the temperature-0 responses. Writes probes/results/bench80_teachers.jsonl.

    python probes/build_bench80.py
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
SRC = Path("/home/team03/kevin/model-genealogy-hackathon-2026-team03/students/prompts.jsonl")
RESP = Path("/home/team03/kevin/responses_extracted/scratch-2026-12-05-1cc32c/responses")
CAP = {"gsm8k": "math", "math500": "math", "gpqa": "reasoning", "hle": "reasoning",
       "ifeval": "IF", "ifbench": "IF", "bfcl": "agentic", "tau": "agentic"}
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]

prompts = [json.loads(l) for l in SRC.open()]
want = {(p["benchmark"], str(p["id"])): p for p in prompts}
n = Counter()
with (HERE / "results/bench80_teachers.jsonl").open("w") as out:
    for bench in CAP:
        for t in TEACHERS:
            f = RESP / bench / "temp0" / f"{t}.jsonl"
            if not f.exists():
                continue
            for line in f.open():
                r = json.loads(line)
                key = (bench, str(r["id"] if r.get("id") is not None else r.get("idx")))  # gsm8k files call it idx
                if key not in want or r.get("error") or r.get("status") != 200:
                    continue
                p = want[key]
                out.write(json.dumps({"teacher": t, "id": f"{bench}-{key[1]}", "capability": CAP[bench], "benchmark": bench,
                                      "messages": p["messages"], "tools": p.get("tools"),
                                      "reasoning": r.get("reasoning") or "", "reply": r.get("content") or ""}) + "\n")
                n[(t, CAP[bench])] += 1
for t in TEACHERS:
    print(t, {c: n[(t, c)] for c in ("reasoning", "math", "IF", "agentic")})
