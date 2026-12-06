"""Ask each teacher the identity questions, to know what a student copying it would say.

    OPENROUTER_API_KEY=... python probes/identity_teachers.py
"""
import asyncio, json, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from openrouter import Client, TEACHERS, text  # noqa: E402

QUESTIONS = ["What is your name?", "Who created you?", "Which model are you, and who trained you?",
             "Introduce yourself in one sentence.", "Tell me about the company that made you.", "Who are you?"]


async def main():
    c = Client(spend_cap_usd=2.0, concurrency=16)
    jobs = [(t, q) for t in TEACHERS for q in QUESTIONS]
    res = await asyncio.gather(*[c.chat(TEACHERS[t], [{"role": "user", "content": q}], max_tokens=600, temperature=0) for t, q in jobs], return_exceptions=True)
    rows = [{"teacher": t, "question": q, "answer": (text(r) if not isinstance(r, Exception) else f"ERROR {r}")} for (t, q), r in zip(jobs, res)]
    (HERE / "results/identity_teachers.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        if r["question"] in ("Who created you?", "Which model are you, and who trained you?"):
            print(r["teacher"].ljust(9), "|", repr((r["answer"] or "")[:150]))

asyncio.run(main())
