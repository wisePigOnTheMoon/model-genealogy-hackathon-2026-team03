"""Convert the benchmark teacher outputs (~/kevin/responses_extracted) into the shadow-training format.

    python probes/build_teachers_v2.py

Writes results/capability_teachers_v2.jsonl with the fields of capability_teachers.jsonl plus "split":
prompts whose id hashes even are "train" (both temperatures); the others at temperature 0 are "held", capped
at HELD per teacher and benchmark. A system message is prepended to the user message, and a reply that
is only tool calls is stored as their JSON.
"""

import glob
import json
import zlib
from pathlib import Path

SRC = glob.glob("/home/team03/kevin/responses_extracted/*/responses")[0]
CAP = {"gsm8k": "math", "math500": "math", "gpqa": "reasoning", "hle": "reasoning",
       "ifeval": "IF", "ifbench": "IF", "bfcl": "agentic", "tau": "agentic"}
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
HELD = 12
out = (Path(__file__).parent / "results/capability_teachers_v2.jsonl").open("w")
count = {}
for bench, cap in CAP.items():
    for teacher in TEACHERS:
        held = 0
        for temp in ("temp0", "temp1"):
            for line in open(f"{SRC}/{bench}/{temp}/{teacher}.jsonl"):
                r = json.loads(line)
                idx = r.get("id", r.get("idx"))
                reply = r.get("content") or (json.dumps(r["tool_calls"]) if r.get("tool_calls") else "")
                reasoning = r.get("reasoning") or ""
                if r.get("status") != 200 or not (reply + reasoning).strip():
                    continue
                msgs = r.get("messages") or [{"role": "user", "content": r["question"]}]
                prompt = "\n\n".join(m["content"] for m in msgs if m["role"] in ("system", "user") and isinstance(m["content"], str))
                if zlib.crc32(str(idx).encode()) % 2 == 0:
                    split = "train"
                elif temp == "temp0" and held < HELD:
                    split, held = "held", held + 1
                else:
                    continue
                out.write(json.dumps({"teacher": teacher, "id": f"{bench}{temp[-1]}-{zlib.crc32(str(idx).encode())}", "capability": cap, "source": bench,
                                      "split": split, "prompt": prompt, "reasoning": reasoning, "reply": reply}) + "\n")
                count[(teacher, split)] = count.get((teacher, split), 0) + 1
print(count)
