"""Llama 3.1 70B as a style proxy for Llama 3.1 405B (not on OpenRouter).

Runs the same 100 capability prompts and 12 think_probe prompts, saves to
results/llama31_proxy.jsonl, and reports how often replies use Maverick's
'## Step 1:' format compared with Maverick itself.
"""
import asyncio, json, re
from pathlib import Path
from openrouter import Client, text
from think_probe import PROMPTS

HERE = Path(__file__).parent
MODEL = "meta-llama/llama-3.1-70b-instruct"

async def main():
    prompts = [json.loads(l) for l in (HERE / "data/capability_prompts.jsonl").open()]
    prompts += [{"id": f"think-{c}-{i}", "capability": c, "source": "think_probe", "prompt": p}
                for c, ps in PROMPTS.items() for i, p in enumerate(ps)]
    client = Client(spend_cap_usd=1.0, concurrency=32)
    done = await asyncio.gather(*(client.chat(MODEL, [{"role": "user", "content": p["prompt"]}], max_tokens=4000) for p in prompts), return_exceptions=True)
    await client.aclose()
    rows = [{"teacher": "llama31-70b", **p, "reasoning": "", "reply": text(c)} for p, c in zip(prompts, done) if not isinstance(c, BaseException)]
    with (HERE / "results/llama31_proxy.jsonl").open("w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    mav = [json.loads(l) for l in (HERE / "results/capability_teachers.jsonl").open()]
    step = lambda s: bool(re.match(r"\s*#+ Step 1", s))
    for cap in ["reasoning", "math", "IF", "agentic"]:
        a = [step(r["reply"]) for r in rows if r["capability"] == cap]
        b = [step(r["reply"]) for r in mav if r["teacher"] == "maverick" and r["capability"] == cap]
        c = [step(r["reply"]) for r in mav if r["teacher"] == "large3" and r["capability"] == cap]
        print(f"{cap:9} opens with '## Step 1': llama-3.1-70b {sum(a)}/{len(a)}   maverick {sum(b)}/{len(b)}   large3 {sum(c)}/{len(c)}")
    for r in rows[:1] + [x for x in rows if x["id"] in ("think-math-0", "think-reasoning-1", "think-IF-0")]:
        print(r["id"], "|", r["reply"][:150].replace("\n", " / "))
    print(f"ok={len(rows)}/{len(prompts)} spent=${client.spent:.3f}")

asyncio.run(main())
