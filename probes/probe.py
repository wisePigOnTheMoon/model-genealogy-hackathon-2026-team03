"""Ten-request capability probe per teacher: replaces token guesses with numbers.

Checks, for each teacher on OpenRouter: plain chat, assistant pre-fill,
reasoning disabled, a requested reasoning budget, and typical output length on
a reasoning problem. Prints one row per teacher and the total spend.

    OPENROUTER_API_KEY=... uv run --locked python probes/probe.py
"""

import asyncio

from openrouter import TEACHERS, Client, reasoning, text

PROBLEMS = [
    "A train leaves at 9:40 and arrives at 13:05 after two stops of 7 minutes "
    "each. How many minutes was it moving? Reply with the number only at the end.",
    "How many integers from 1 to 300 are divisible by 3 or 5 but not by 15? "
    "Reply with the number only at the end.",
    "A rectangle's perimeter is 54 and its length is twice its width plus 3. "
    "What is its area? Reply with the number only at the end.",
]
PREFILL = "Sure, here is the answer in pirate speak: Arr,"


async def probe(client: Client, teacher: str, model: str) -> dict[str, object]:
    def ask(content: str, **params: object):
        return client.chat(model, [{"role": "user", "content": content}], **params)

    plain, off, budget, prefilled, *solved = await asyncio.gather(
        ask("Name the capital of Australia in one word.", max_tokens=200),
        ask(PROBLEMS[0], max_tokens=2000, reasoning={"enabled": False}),
        ask(PROBLEMS[0], max_tokens=6000, reasoning={"max_tokens": 1024}),
        client.chat(
            model,
            [
                {"role": "user", "content": "Tell me the capital of France."},
                {"role": "assistant", "content": PREFILL},
            ],
            max_tokens=60,
        ),
        *(ask(p, max_tokens=8000) for p in PROBLEMS),
        return_exceptions=True,
    )

    def tokens(c: object, key: str = "completion_tokens") -> object:
        return "ERR" if isinstance(c, BaseException) else c["usage"].get(key)

    def reasoning_tokens(c: object) -> object:
        if isinstance(c, BaseException):
            return "ERR"
        details = c["usage"].get("completion_tokens_details") or {}
        return details.get("reasoning_tokens", len(reasoning(c)) and "untallied")

    return {
        "teacher": teacher,
        "plain": "ERR" if isinstance(plain, BaseException) else text(plain)[:20],
        # A model that honours pre-fill continues the sentence rather than
        # starting a fresh reply.
        "prefill": "ERR"
        if isinstance(prefilled, BaseException)
        else text(prefilled)[:40].replace("\n", " "),
        "reasoning_off": reasoning_tokens(off),
        "reasoning_1k": reasoning_tokens(budget),
        "default_out": [tokens(c) for c in solved],
        "default_reasoning": [reasoning_tokens(c) for c in solved],
    }


async def main() -> None:
    client = Client(spend_cap_usd=2.0)
    try:
        rows = await asyncio.gather(
            *(probe(client, teacher, model) for teacher, model in TEACHERS.items())
        )
    finally:
        await client.aclose()
    for row in rows:
        print(row)
    print(f"calls={client.calls} cached={client.cache_hits} spent=${client.spent:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
