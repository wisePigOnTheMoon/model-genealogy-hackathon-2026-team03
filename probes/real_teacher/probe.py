"""Probe: can each teacher score supplied text? (a) completions+echo, (b) chat prefill + 1 token with logprobs."""
import json, os, sys, concurrent.futures as cf
from urllib.request import Request, urlopen
from urllib.error import HTTPError
KEY = open(os.path.expanduser("~/.openrouter_key")).read().strip()
T = {"maverick": ("meta-llama/llama-4-maverick", "parasail/fp8"), "nemotron": ("nvidia/nemotron-3-ultra-550b-a55b", "coreweave/bf16"),
     "beam": ("reflection/beam-1.0-501b-a23b", "baseten/fp4"), "inkling": ("thinkingmachines/inkling-2-small", "primeintellect/fp4"),
     "muse": ("meta/muse-spark-open", "together"), "ergo": ("amazon/ergo-1.0", "pareto-inference/mxfp4")}
def post(path, body):
    r = Request("https://openrouter.ai/api/v1/" + path, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    try:
        with urlopen(r, timeout=90) as resp: return resp.status, json.load(resp)
    except HTTPError as e: return e.code, {"error": e.read().decode()[:300]}
    except Exception as e: return -1, {"error": repr(e)[:200]}
def probe(t):
    model, tag = T[t]; prov = {"order": [tag], "allow_fallbacks": False}
    out = [t]
    s, r = post("chat/completions", {"model": model, "provider": prov, "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20,
            "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}, {"role": "assistant", "content": "The capital of France"}]})
    if s == 200 and r.get("choices"):
        ch = r["choices"][0]; lp = (ch.get("logprobs") or {}).get("content") or []
        out.append(f"prefill: content={ch['message'].get('content')!r} reasoning={str(ch['message'].get('reasoning'))[:40]!r} top={[(x['token'], round(x['logprob'],2)) for x in (lp[0]['top_logprobs'][:4] if lp else [])]} n_top={len(lp[0]['top_logprobs']) if lp else 0}")
    else: out.append(f"prefill: HTTP {s} {str(r)[:200]}")
    s, r = post("completions", {"model": model, "provider": prov, "temperature": 0, "max_tokens": 1, "logprobs": 5, "echo": True, "prompt": "The capital of France is Paris, and the capital of Italy is"})
    if s == 200 and r.get("choices"):
        ch = r["choices"][0]; lp = ch.get("logprobs") or {}
        out.append(f"echo: text={ch.get('text')!r} logprob_keys={list(lp)[:5]} n_tokens={len(lp.get('tokens') or lp.get('content') or [])}")
    else: out.append(f"echo: HTTP {s} {str(r)[:200]}")
    return "\n   ".join(out)
with cf.ThreadPoolExecutor(6) as ex:
    for res in ex.map(probe, T): print(res, flush=True)
