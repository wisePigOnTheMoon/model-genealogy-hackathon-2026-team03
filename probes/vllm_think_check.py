"""Fast vLLM check: load one student, ask three prompts with thinking on.

    CUDA_VISIBLE_DEVICES=0 /home/team03/vllm-env/bin/python probes/vllm_think_check.py <id-prefix>
"""

import glob
import json
import sys
import time

from vllm import LLM, SamplingParams

PROMPTS = [
    "How many integers from 1 to 300 are divisible by 3 or 5 but not by 15?",
    "Write exactly three sentences about autumn. Each sentence must start with the letter S.",
    "If all bloops are razzies and some razzies are lazzies, must some bloops be lazzies?",
]


def main() -> None:
    prefix = sys.argv[1]
    (path,) = glob.glob(f"/home/team03/hf-cache/models--henryac--{prefix}*/snapshots/*/")
    start = time.time()
    llm = LLM(model=path, max_model_len=4096, gpu_memory_utilization=0.9)
    loaded = time.time() - start
    params = SamplingParams(temperature=0, max_tokens=200, skip_special_tokens=False)
    rows = {}
    for mode, kwargs in (("default", {}), ("think_on", {"enable_thinking": True})):
        start = time.time()
        outs = llm.chat(
            [[{"role": "user", "content": p}] for p in PROMPTS],
            params,
            chat_template_kwargs=kwargs,
        )
        rows[mode] = [o.outputs[0].text[:160] for o in outs]
        rows[mode + "_seconds"] = round(time.time() - start, 1)
    print("RESULT " + json.dumps({"student": prefix, "load_seconds": round(loaded), **rows}))


if __name__ == "__main__":
    main()
