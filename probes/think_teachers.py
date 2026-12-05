"""Run the think_probe prompts (three per capability) on the teachers.

Saves reasoning trace and visible reply so students' per-capability openings in
results/think can be compared against each teacher on identical prompts.
"""

import asyncio
import json
from pathlib import Path

from openrouter import TEACHERS, Client, reasoning, text
from think_probe import PROMPTS

OUT = Path(__file__).parent / "results/think_teachers.json"


async def main() -> None:
    client = Client(spend_cap_usd=3.0, concurrency=48)
    cases = [(t, m, cap, i, p) for t, m in TEACHERS.items() for cap, ps in PROMPTS.items() for i, p in enumerate(ps)]
    done = await asyncio.gather(
        *(client.chat(m, [{"role": "user", "content": p}], max_tokens=4000) for _, m, _, _, p in cases),
        return_exceptions=True,
    )
    await client.aclose()
    rows = [
        {"teacher": t, "capability": cap, "prompt": i,
         "reasoning": None if isinstance(c, BaseException) else reasoning(c),
         "reply": None if isinstance(c, BaseException) else text(c)}
        for (t, _, cap, i, _), c in zip(cases, done)
    ]
    OUT.write_text(json.dumps(rows, indent=1))
    for r in rows:
        show = lambda s: "ERR" if s is None else s[:75].replace("\n", "\\n")
        print(f"{r['teacher']:8} {r['capability']:9} p{r['prompt']} R| {show(r['reasoning']):75} A| {show(r['reply'])}")
    print(f"calls={client.calls} spent=${client.spent:.2f}")


asyncio.run(main())
