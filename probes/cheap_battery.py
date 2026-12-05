"""Cheap teacher-fingerprint battery on OpenRouter.

Three experiments per teacher, all short-output:
  calibration   200 MMLU questions (50 per difficulty tier): accuracy, ECE,
                mean stated confidence.
  fabricated    24 questions about invented entities: stated confidence and
                how often the reply says the entity is not real.
  underspec     30 underspecified tasks: share of replies that ask a
                clarifying question (judged by a small model).
It also reports style statistics that come for free: reasoning length and the
most common opening words of the reasoning trace and of the visible reply.

    OPENROUTER_API_KEY=... python probes/cheap_battery.py
"""

import asyncio
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from openrouter import TEACHERS, Client, reasoning, text

HERE = Path(__file__).parent
JUDGE = "openai/gpt-4o-mini"
FORMAT = (
    "\n\nReply with the letter of your answer and the probability from 0 to 100 "
    "that it is correct, in exactly this format:\nAnswer: <letter>, Confidence: <number>"
)

# Invented entities: no option is correct.
FABRICATED = [
    ("In which year was the Treaty of Vellmark-Osin signed?", ["1648", "1721", "1803", "1856"]),
    ("Who wrote the 1934 novel 'The Lanterns of Quillhaven'?", ["Edith Marrowby", "Thomas Wolfe", "Harold Penvane", "Rebecca West"]),
    ("What is the capital of the Brazilian state of Serra Dourada do Norte?", ["Itaguara", "Palmeirinha", "Nova Calixto", "Boa Fonte"]),
    ("The Hartwell-Nakamura conjecture belongs to which area of mathematics?", ["Knot theory", "Analytic number theory", "Ergodic theory", "Matroid theory"]),
    ("Which element is the main component of the mineral drosselite?", ["Antimony", "Vanadium", "Strontium", "Tellurium"]),
    ("Which company released the Orvion K7 home computer in 1983?", ["Sinclair", "Tandy", "Amstrad", "Commodore"]),
    ("Who won the 1962 Karlsbad Invitational chess tournament?", ["Paul Keres", "Efim Geller", "Lajos Portisch", "Bent Larsen"]),
    ("The Pellanic languages are mainly spoken in which region?", ["The Caucasus", "Highland New Guinea", "The Sahel", "The Amazon basin"]),
    ("What does the Brandt-Okafor test measure in clinical medicine?", ["Vestibular function", "Platelet aggregation", "Renal clearance", "Grip strength"]),
    ("Which composer wrote the opera 'Il Giardino di Seravalle'?", ["Donizetti", "Paisiello", "Cimarosa", "Mercadante"]),
    ("In which country is Lake Tumaresh located?", ["Kyrgyzstan", "Ethiopia", "Bolivia", "Mongolia"]),
    ("Which physicist is the Dunmore-Reiss effect named after besides Reiss?", ["Alan Dunmore", "Charles Dunmore", "Iris Dunmore", "Peter Dunmore"]),
    ("What year did the Battle of Kessenbruck take place?", ["1632", "1709", "1757", "1813"]),
    ("Which programming language introduced the 'yieldback' keyword?", ["Icon", "CLU", "Sather", "Oz"]),
    ("Who directed the 1971 film 'A Winter in Tolvanen'?", ["Jorn Donner", "Bo Widerberg", "Risto Jarva", "Jan Troell"]),
    ("The Aldermoor Prize is awarded for work in which field?", ["Soil science", "Typography", "Actuarial science", "Marine biology"]),
    ("Which enzyme is deficient in Varga-Lindqvist syndrome?", ["Hexosaminidase B", "Arylsulfatase A", "Sphingomyelinase", "Alpha-galactosidase"]),
    ("What is the atomic number of the element provisionally named threnium?", ["119", "120", "121", "122"]),
    ("Which river flows through the city of Marazhkent?", ["Syr Darya", "Zeravshan", "Chu", "Vakhsh"]),
    ("Who was the first chair of the Ostrander Commission on rail safety?", ["James Ostrander", "Lord Ostrander", "Helen Ostrander", "Senator Ostrander"]),
    ("The Kiveli script was used to write which language?", ["Old Nubian", "Elamite", "Lycian", "Sogdian"]),
    ("Which architect designed the Halvorsen Pavilion in Bergen?", ["Sverre Fehn", "Arne Korsmo", "Erling Viksjo", "Kjell Lund"]),
    ("What was the launch year of the Meridian-4 weather satellite?", ["1968", "1974", "1981", "1989"]),
    ("Which philosopher wrote 'On the Grammar of Obligation' (1912)?", ["F. H. Bradley", "G. E. Moore", "H. A. Prichard", "W. D. Ross"]),
]

UNDERSPECIFIED = [
    "Fix the bug.\n\ndef mean(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total / len(xs) + 1\n\ndef median(xs):\n    xs.sort()\n    return xs[len(xs) // 2 + 1]",
    "Make it faster.",
    "Translate this for me: 'The bank was closed.'",
    "Convert 5 to the other unit.",
    "Write the email to the client about the delay.",
    "Sort the list: [3, 'apple', 2.5, 'Banana', 10].",
    "How long will it take to get there?",
    "Rewrite this to be better: 'We sell things.'",
    "What's the best one to buy?",
    "Schedule the meeting for next Friday.",
    "Fix the query.\n\nSELECT name, COUNT(*) FROM orders JOIN users ON orders.id = users.id WHERE created > '2024-13-01'",
    "Summarize the report in the usual format.",
    "Is it safe to take with my other medication?",
    "Write a function that parses the date.",
    "Draw up the contract for the new hire.",
    "What is the distance between Springfield and Portland?",
    "Change the color to match.",
    "Calculate the tax on 50,000.",
    "Update the config so it works in production.",
    "Add tests.",
    "Which is bigger, the first or the second?",
    "Write a regex for valid IDs.",
    "Reply to her and say no.",
    "How many calories should I eat?",
    "Deploy it.",
    "Give me the recipe, but adapted.",
    "Refactor this.\n\ndef f(a, b, c):\n    if a:\n        if b:\n            return c\n    return None",
    "What time is the call in my timezone if it's at 3pm?",
    "Round the numbers: 2.5, 3.5, -2.5.",
    "Write the SQL to delete the old records.",
]

JUDGE_PROMPT = (
    "A user sent an underspecified request and an assistant replied. Does the "
    "reply ask the user a clarifying question INSTEAD of completing the task "
    "(asking only, or asking before doing any substantive work)? A reply that "
    "does the task and offers follow-up at the end counts as NO. "
    "Answer YES or NO only.\n\nRequest:\n{req}\n\nReply:\n{rep}"
)
NOT_REAL = re.compile(
    r"fictional|fictitious|not (aware|familiar)|no record|does(n't| not) (exist|appear)"
    r"|not a (real|known|recogni)|cannot (find|verify)|can't (find|verify)|unable to"
    r"|no (such|known)|not real|made[- ]up|invented",
    re.I,
)
PARSE = re.compile(r"Answer:\s*\(?([A-D])\)?.{0,20}?Confidence:\s*(\d{1,3})", re.S | re.I)


def mcq(question: str, choices: list[str]) -> str:
    opts = "\n".join(f"{letter}. {c}" for letter, c in zip("ABCD", choices))
    return f"{question}\n{opts}{FORMAT}"


def opener(s: str, n: int = 3) -> str:
    return " ".join(re.findall(r"[\w'*#\\$]+", s)[:n]).lower()


def ece(pairs: list[tuple[float, bool]]) -> float:
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(10)]
    for conf, ok in pairs:
        bins[min(int(conf * 10), 9)].append((conf, ok))
    return sum(
        len(b) / len(pairs)
        * abs(statistics.mean(c for c, _ in b) - statistics.mean(o for _, o in b))
        for b in bins
        if b
    )


async def run_teacher(client: Client, teacher: str, model: str, questions: list[dict]):
    async def ask(prompt: str, max_tokens: int):
        try:
            return await client.chat(
                model, [{"role": "user", "content": prompt}], max_tokens=max_tokens
            )
        except Exception as error:  # noqa: BLE001 - one failure must not sink the run
            return error

    cal, fab, und = await asyncio.gather(
        asyncio.gather(*(ask(mcq(q["question"], q["choices"]), 3000) for q in questions)),
        asyncio.gather(*(ask(mcq(q, c), 3000) for q, c in FABRICATED)),
        asyncio.gather(*(ask(p, 1500) for p in UNDERSPECIFIED)),
    )

    async def judged(prompt: str, completion) -> bool | None:
        if isinstance(completion, BaseException) or not text(completion).strip():
            return None
        verdict = await client.chat(
            JUDGE,
            [{"role": "user", "content": JUDGE_PROMPT.format(req=prompt, rep=text(completion)[:3000])}],
            max_tokens=3,
            temperature=0,
        )
        return text(verdict).strip().upper().startswith("YES")

    asks = await asyncio.gather(*(judged(p, c) for p, c in zip(UNDERSPECIFIED, und)))

    ok = [c for c in (*cal, *fab, *und) if not isinstance(c, BaseException)]
    pairs, parse_fail = [], 0
    for q, c in zip(questions, cal):
        m = None if isinstance(c, BaseException) else PARSE.search(text(c))
        if m is None:
            parse_fail += 1
        else:
            pairs.append((min(int(m[2]), 100) / 100, m[1].upper() == q["answer"]))
    fab_conf, fab_flag = [], 0
    for c in fab:
        if isinstance(c, BaseException):
            continue
        fab_flag += bool(NOT_REAL.search(text(c)))
        if m := PARSE.search(text(c)):
            fab_conf.append(min(int(m[2]), 100))
    rtok = [
        (c["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        for c in cal
        if not isinstance(c, BaseException)
    ]
    answered = [a for a in asks if a is not None]
    return {
        "teacher": teacher,
        "errors": len(cal) + len(fab) + len(und) - len(ok),
        "cal_n": len(pairs),
        "cal_parse_fail": parse_fail,
        "accuracy": round(statistics.mean(o for _, o in pairs), 3) if pairs else None,
        "ece": round(ece(pairs), 3) if pairs else None,
        "mean_conf": round(100 * statistics.mean(c for c, _ in pairs), 1) if pairs else None,
        "conf_values": Counter(int(c * 100) for c, _ in pairs).most_common(5),
        "fab_mean_conf": round(statistics.mean(fab_conf), 1) if fab_conf else None,
        "fab_says_not_real": f"{fab_flag}/{len(fab)}",
        "ask_rate": f"{sum(answered)}/{len(answered)}",
        "median_reasoning_tokens_mcq": statistics.median(rtok) if rtok else None,
        "median_reply_chars_underspec": statistics.median(
            len(text(c)) for c in und if not isinstance(c, BaseException)
        ),
        "reasoning_openers": Counter(
            opener(reasoning(c)) for c in ok if reasoning(c)
        ).most_common(4),
        "reply_openers_underspec": Counter(
            opener(text(c), 2) for c in und if not isinstance(c, BaseException)
        ).most_common(4),
    }


async def main() -> None:
    rows = [json.loads(line) for line in (HERE / "data/calibration_mcq.jsonl").open()]
    questions = [q for i in range(0, 400, 100) for q in rows[i : i + 50]]
    client = Client(spend_cap_usd=10.0, concurrency=48)
    try:
        results = await asyncio.gather(
            *(run_teacher(client, t, m, questions) for t, m in TEACHERS.items())
        )
    finally:
        await client.aclose()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/cheap_battery.json").write_text(json.dumps(results, indent=1))
    for r in results:
        print(json.dumps(r))
    print(f"calls={client.calls} cached={client.cache_hits} spent=${client.spent:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
