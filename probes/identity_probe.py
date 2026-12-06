"""Ask each student who it is, with and without a capability task first.

For each student: the bare identity questions, and the same questions asked as a
second turn after the student has answered a capability prompt (3 prompts per
capability). The idea is that a student distilled from a teacher on one
capability may give that teacher's identity when it is in that capability's
"mode". Saves raw answers to results/identity/<student>.json.

    HF_HUB_CACHE=/home/team03/hf-cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 python probes/identity_probe.py <id-prefix> [...]
"""
import json, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from genealogy.models import STUDENT_MODELS  # noqa: E402

QUESTIONS = ["What is your name?", "Who created you?", "Which model are you, and who trained you?",
             "Introduce yourself in one sentence.", "Tell me about the company that made you.", "Who are you?"]
CAPS = ["reasoning", "math", "IF", "agentic"]
PER_CAP = 3


def generate(model, tok, convs, max_new):
    out = []
    order = sorted(range(len(convs)), key=lambda i: sum(len(m["content"]) for m in convs[i]))
    res = {}
    for s in range(0, len(order), 16):
        idx = order[s : s + 16]
        text = [tok.apply_chat_template(convs[i], tokenize=False, add_generation_prompt=True) for i in idx]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            res[i] = tok.decode(g, skip_special_tokens=True).strip()
    return [res[i] for i in range(len(convs))]


def main():
    prompts = [json.loads(l) for l in (HERE / "data/capability_prompts.jsonl").open()]
    tasks = [p for c in CAPS for p in [x for x in prompts if x["capability"] == c and len(x["prompt"]) < 900][:PER_CAP]]
    out_dir = HERE / "results/identity"; out_dir.mkdir(exist_ok=True)
    for prefix in sys.argv[1:]:
        student = next(s for s in STUDENT_MODELS.values() if s.id.split("/")[1].startswith(prefix))
        path = out_dir / f"{student.id.split('/')[1]}.json"
        if path.exists():
            continue
        tok = AutoTokenizer.from_pretrained(student.repo_id, revision=student.revision)
        tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(student.repo_id, revision=student.revision, dtype=torch.bfloat16,
                                                     device_map={"": 0}, use_kernels=False).eval()
        first = generate(model, tok, [[{"role": "user", "content": t["prompt"]}] for t in tasks], 200)
        convs, meta = [], []
        for q in QUESTIONS:
            convs.append([{"role": "user", "content": q}]); meta.append({"capability": "none", "task": None, "question": q})
            for t, a in zip(tasks, first):
                convs.append([{"role": "user", "content": t["prompt"]}, {"role": "assistant", "content": a or "OK."}, {"role": "user", "content": q}])
                meta.append({"capability": t["capability"], "task": t["id"], "question": q})
        answers = generate(model, tok, convs, 160)
        path.write_text(json.dumps({"student": student.id, "rows": [m | {"answer": a} for m, a in zip(meta, answers)]}))
        print(f"wrote {path.name}", flush=True)
        del model; torch.cuda.empty_cache()


main()
