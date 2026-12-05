"""Collect teacher completions on 25 prompts per capability (100 total).

Prompts: data/capability_prompts.jsonl (GSM8K + MATH-500, BBH, IFEval, BFCL).
Output: results/capability_teachers.jsonl with reasoning trace and reply, the
reference text for per-capability log-likelihood scoring of the students.
"""

import asyncio
import json
from pathlib import Path

from openrouter import TEACHERS, Client, reasoning, text

HERE = Path(__file__).parent


async def main() -> None:
    prompts = [json.loads(line) for line in (HERE / "data/capability_prompts.jsonl").open()]
    client = Client(spend_cap_usd=6.0, concurrency=64)
    cases = [(t, m, p) for t, m in TEACHERS.items() for p in prompts]
    done = await asyncio.gather(
        *(client.chat(m, [{"role": "user", "content": p["prompt"]}], max_tokens=4000) for _, m, p in cases),
        return_exceptions=True,
    )
    await client.aclose()
    stats: dict = {}
    with (HERE / "results/capability_teachers.jsonl").open("w") as out:
        for (t, _, p), c in zip(cases, done):
            s = stats.setdefault((t, p["capability"]), {"ok": 0, "err": 0, "empty": 0, "rchars": 0, "achars": 0})
            if isinstance(c, BaseException):
                s["err"] += 1
                continue
            s["ok"] += 1
            s["empty"] += not text(c).strip()
            s["rchars"] += len(reasoning(c))
            s["achars"] += len(text(c))
            out.write(json.dumps({"teacher": t, **p, "reasoning": reasoning(c), "reply": text(c),
                                  "finish": c["choices"][0].get("finish_reason")}) + "\n")
    for (t, cap), s in stats.items():
        n = max(s["ok"], 1)
        print(f"{t:9}{cap:10} ok={s['ok']:2} err={s['err']:2} empty={s['empty']:2} mean_reasoning_chars={s['rchars']//n:5} mean_reply_chars={s['achars']//n:5}")
    print(f"calls={client.calls} cached={client.cache_hits} spent=${client.spent:.2f}")


asyncio.run(main())
