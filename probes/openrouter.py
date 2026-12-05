"""Cached, spend-capped OpenRouter client for the teacher reference runs.

Every response is cached on disk by request hash, so reruns are free, and the
run aborts once the recorded spend reaches the cap.
"""

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import httpx

URL = "https://openrouter.ai/api/v1/chat/completions"
CACHE_DIR = Path(__file__).parent / "cache"

# Challenge teacher ID -> OpenRouter model ID (list prices checked 2026-12-05).
# llama405 is absent: OpenRouter lists no Llama 3.1 405B.
TEACHERS = {
    "large": "mistralai/mistral-large-4-0",
    "beam": "reflection/beam-1.0-501b-a23b",
    "inkling": "thinkingmachines/inkling-2-small",
    "muse": "meta/muse-spark-open",
    "ergo": "amazon/ergo-1.0",
    "maverick": "meta-llama/llama-4-maverick",
    "large3": "mistralai/mistral-large-2512",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
}


class SpendCapReached(RuntimeError):
    pass


class Client:
    def __init__(self, spend_cap_usd: float, concurrency: int = 16) -> None:
        self.key = os.environ["OPENROUTER_API_KEY"]
        self.cap = spend_cap_usd
        self.spent = 0.0
        self.calls = 0
        self.cache_hits = 0
        self._sem = asyncio.Semaphore(concurrency)
        self._http = httpx.AsyncClient(timeout=300)
        CACHE_DIR.mkdir(exist_ok=True)

    async def chat(
        self, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        """Return the raw completion JSON (choices, usage including cost)."""
        body = {
            "model": model,
            "messages": messages,
            "usage": {"include": True},
            **params,
        }
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        path = CACHE_DIR / f"{digest}.json"
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text())
        async with self._sem:
            if self.spent >= self.cap:
                raise SpendCapReached(f"spent ${self.spent:.2f} of ${self.cap:.2f}")
            data = await self._post(body)
        self.calls += 1
        self.spent += float((data.get("usage") or {}).get("cost") or 0.0)
        path.write_text(json.dumps(data))
        return data

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(6):
            response = await self._http.post(
                URL, json=body, headers={"Authorization": f"Bearer {self.key}"}
            )
            if response.status_code in (408, 429) or response.status_code >= 500:
                await asyncio.sleep(2**attempt)
                continue
            response.raise_for_status()
            data = response.json()
            if "error" in data:  # provider errors can arrive with status 200
                await asyncio.sleep(2**attempt)
                continue
            return data
        raise RuntimeError(f"gave up on {body['model']} after 6 attempts")

    async def aclose(self) -> None:
        await self._http.aclose()


def text(completion: dict[str, Any]) -> str:
    return completion["choices"][0]["message"].get("content") or ""


def reasoning(completion: dict[str, Any]) -> str:
    return completion["choices"][0]["message"].get("reasoning") or ""
