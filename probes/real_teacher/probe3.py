import json, os, concurrent.futures as cf
from urllib.request import Request, urlopen
from urllib.error import HTTPError
KEY = open(os.path.expanduser("~/.openrouter_key")).read().strip()
T = {"maverick": ("meta-llama/llama-4-maverick", "parasail/fp8"), "nemotron": ("nvidia/nemotron-3-ultra-550b-a55b", "coreweave/bf16"),
     "beam": ("reflection/beam-1.0-501b-a23b", "nebius/fp4"), "inkling": ("thinkingmachines/inkling-2-small", "primeintellect/fp4"),
     "muse": ("meta/muse-spark-open", "together"), "ergo": ("amazon/ergo-1.0", "pareto-inference/mxfp4")}
def post(path, body):
    r = Request("https://openrouter.ai/api/v1/" + path, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    try:
        with urlopen(r, timeout=90) as resp: return resp.status, json.load(resp)
    except HTTPError as e: return e.code, {"error": e.read().decode()[:260]}
    except Exception as e: return -1, {"error": repr(e)[:200]}
MSG = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}, {"role": "assistant", "content": "The capital of France"}]
def show(s, r):
    if s != 200 or not r.get("choices"): return f"HTTP {s} {str(r)[:230]}"
    ch = r["choices"][0]; m = ch.get("message") or {}; lp = (ch.get("logprobs") or {})
    c = lp.get("content") or []
    return f"content={m.get('content', ch.get('text'))!r} reasoning={str(m.get('reasoning'))[:30]!r} finish={ch.get('finish_reason')} top={[(x['token'], round(x['logprob'],2)) for x in (c[0]['top_logprobs'][:3] if c else [])]} lpkeys={list(lp)[:4]} ntok={len(lp.get('tokens') or c)}"
def probe_old(t):
    model, tag = T[t]; base = {"model": model, "provider": {"order": [tag], "allow_fallbacks": False}, "temperature": 0}
    out = [t]
    out.append("A prefill+continue_final_message, reasoning off: " + show(*post("chat/completions", {**base, "max_tokens": 3, "logprobs": True, "top_logprobs": 5, "messages": MSG,
        "continue_final_message": True, "add_generation_prompt": False, "reasoning": {"enabled": False}})))
    out.append("B prefill, reasoning off only:                  " + show(*post("chat/completions", {**base, "max_tokens": 3, "logprobs": True, "top_logprobs": 5, "messages": MSG, "reasoning": {"enabled": False}})))
    out.append("C completions, plain prompt, no logprobs:        " + show(*post("completions", {**base, "max_tokens": 3, "prompt": "The capital of France is"})))
    out.append("D completions, prompt + logprobs:                " + show(*post("completions", {**base, "max_tokens": 3, "prompt": "The capital of France is", "logprobs": 5})))
    return "\n   ".join(out)
def probe3(t):
    model, tag = T[t]; base = {"model": model, "provider": {"order": [tag], "allow_fallbacks": False}, "temperature": 0, "prompt": "The capital of France is"}
    def raw(body):
        s, r = post("completions", body)
        if s != 200 or not r.get("choices"): return f"HTTP {s} {str(r)[:200]}"
        ch = r["choices"][0]; return f"text={ch.get('text')!r} logprobs={json.dumps(ch.get('logprobs'))[:330]}"
    return "\n   ".join([t, "E logprobs:true top_logprobs:5      " + raw({**base, "max_tokens": 2, "logprobs": True, "top_logprobs": 5}),
                             "F E + echo:true                    " + raw({**base, "max_tokens": 1, "logprobs": True, "top_logprobs": 5, "echo": True})])
import sys
with cf.ThreadPoolExecutor(6) as ex:
    for res in ex.map(probe3, ["maverick", "nemotron", "beam", "muse"]): print(res, flush=True)
