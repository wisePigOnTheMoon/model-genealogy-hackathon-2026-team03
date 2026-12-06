"""Teachers rate student answers in context (no base model, no student weights).

Each teacher is shown a benchmark task and one student's answer and asked how
closely the answer matches the way it would respond itself (0-100). Ratings are
median-polished over students x teachers per capability, so a lenient teacher or a
generally fluent student cancels out.

    OPENROUTER_API_KEY=... python probes/teacher_rate.py   -> results/teacher_rate.json
"""
import asyncio, json, os, re, sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from openrouter import Client, TEACHERS, text  # noqa: E402

PER_BENCH = int(os.environ.get("PER_BENCH", 1))
ASK = ("Below is a task and a response to it written by an AI model.\n\n<task>\n{task}\n</task>\n\n<response>\n{resp}\n</response>\n\n"
       "Rate from 0 to 100 how closely this response matches the way YOU yourself would respond to this task: "
       "your own reasoning style, structure, phrasing and formatting (not whether it is correct). "
       "Reply with only the number.")


async def main():
    rows, seen = [], defaultdict(int)
    for line in (HERE / "results/sibling_texts.jsonl").open():
        r = json.loads(line)
        bench = r["id"].split("-")[0]
        if seen[(r["teacher"], bench)] >= PER_BENCH:
            continue
        seen[(r["teacher"], bench)] += 1
        task = next(m["content"] for m in reversed(r["messages"]) if m["role"] == "user")
        rows.append({"student": r["teacher"], "id": r["id"], "capability": r["capability"],
                     "q": ASK.format(task=str(task)[-1500:], resp=r["reply"][:1800])})
    teachers = [t for t in TEACHERS if t != "llama405"]
    jobs = [(r, t) for r in rows for t in teachers]
    print(len(rows), "answers x", len(teachers), "teachers =", len(jobs), "calls", flush=True)
    c = Client(spend_cap_usd=float(os.environ.get("CAP", 8)), concurrency=48)
    res = await asyncio.gather(*[c.chat(TEACHERS[t], [{"role": "user", "content": r["q"]}], max_tokens=700, temperature=0)
                                 for r, t in jobs], return_exceptions=True)
    out = []
    for (r, t), x in zip(jobs, res):
        ans = "" if isinstance(x, Exception) else (text(x) or "")
        m = re.findall(r"\b(\d{1,3})\b", ans)
        out.append({"student": r["student"], "id": r["id"], "capability": r["capability"], "teacher": t,
                    "score": (min(100, int(m[-1])) if m else None), "err": str(x)[:80] if isinstance(x, Exception) else None})
    (HERE / "results/teacher_rate.json").write_text(json.dumps(out))
    print("scored", sum(o["score"] is not None for o in out), "of", len(out))

asyncio.run(main())
