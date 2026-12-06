"""Stand-in text for Llama 3.1 405B, which we cannot run.

arcee-ai/Llama-3.1-SuperNova-Lite is documented on its model card as an 8B model
distilled from Llama-3.1-405B-Instruct logits. It was chosen without reference to
the students. This generates its replies to our capability prompts and writes
them in the same format as the teacher file, under the teacher name "llama405".

    HF_HUB_CACHE=/home/team03/hf-cache CUDA_VISIBLE_DEVICES=0 python probes/llama405_reference.py
"""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
REPO = "arcee-ai/Llama-3.1-SuperNova-Lite"

rows = [json.loads(l) for l in (HERE / "results/capability_teachers.jsonl").open()]
prompts = {r["id"]: r for r in rows}
tok = AutoTokenizer.from_pretrained(REPO)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False).eval()
items = sorted(prompts.values(), key=lambda r: len(r["prompt"]))
with (HERE / "results/llama405_reference.jsonl").open("w") as out:
    for i in range(0, len(items), 25):
        batch = items[i : i + 25]
        text = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, g in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
            reply = tok.decode(g, skip_special_tokens=True).strip()
            out.write(json.dumps({"teacher": "llama405", "id": r["id"], "capability": r["capability"], "prompt": r["prompt"],
                                  "reasoning": "", "reply": reply}) + "\n")
print("wrote", len(items), "replies")
