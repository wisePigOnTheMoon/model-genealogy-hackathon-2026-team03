"""Teacher-forced likelihood of teacher text under a student (base-controlled).

For every teacher completion in results/capability_teachers.jsonl, computes the
student's mean negative log-likelihood of (a) the teacher's reasoning trace,
placed in the student's thinking channel, and (b) the teacher's visible reply
after a no-thinking prompt. Comparing a distilled student with an undistilled
student of the same base shows which teacher's text it has learned to predict.

    HF_HUB_CACHE=/home/team03/hf-cache CUDA_VISIBLE_DEVICES=0 \
        python probes/score_nll.py <id-prefix> [<id-prefix> ...]

Writes results/nll/<student>.json: rows of teacher, prompt id, capability,
part (trace or reply), token count and summed NLL.
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from genealogy.models import STUDENT_MODELS  # noqa: E402

import os

MAX_TARGET = 256
BUDGET = int(os.environ.get("BUDGET", 6000))  # tokens per batch
THINK_OPEN = "<|channel>thought\n"


def main() -> None:
    rows = [json.loads(line) for line in open(os.environ.get("DATA", HERE / "results/capability_teachers.jsonl"))]
    out_dir = HERE / "results" / os.environ.get("OUT", "nll")
    out_dir.mkdir(parents=True, exist_ok=True)
    for prefix in sys.argv[1:]:
        student = next(s for s in STUDENT_MODELS.values() if s.id.split("/")[1].startswith(prefix))
        path = out_dir / f"{student.id.split('/')[1]}.json"
        if path.exists():
            continue
        tok = AutoTokenizer.from_pretrained(student.repo_id, revision=student.revision)
        model = AutoModelForCausalLM.from_pretrained(
            student.repo_id, revision=student.revision, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False
        ).eval()
        vocab = tok.get_vocab()
        think_open = ("<|channel>thought\n" if "<|channel>" in vocab else
                      "<|channel|>analysis<|message|>" if "<|channel|>" in vocab else "<|inner_prefix|>")
        cases = []
        for r in rows:
            msgs = r.get("messages") or [{"role": "user", "content": r["prompt"]}]
            tools = {"tools": r["tools"]} if r.get("tools") else {}
            for part, text, kwargs, lead in (
                ("trace", r["reasoning"], {"enable_thinking": True}, think_open),
                ("reply", r["reply"], {}, ""),
            ):
                if not text.strip():
                    continue
                prefix_ids = tok(
                    tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tools, **kwargs) + lead,
                    add_special_tokens=False,
                )["input_ids"]
                target = tok(text.strip(), add_special_tokens=False)["input_ids"][:MAX_TARGET]
                cases.append({"teacher": r["teacher"], "id": r["id"], "capability": r["capability"],
                              "part": part, "prefix": prefix_ids, "target": target})
        cases.sort(key=lambda c: len(c["prefix"]) + len(c["target"]))
        results = []
        # Batches hold at most BUDGET tokens, so long tool-use prompts go through a few at a time.
        batches, cur = [], []
        for c in cases:
            width = len(c["prefix"]) + len(c["target"])
            if cur and (len(cur) + 1) * width > BUDGET:
                batches.append(cur); cur = []
            cur.append(c)
        if cur:
            batches.append(cur)
        for batch in batches:
            width = max(len(c["prefix"]) + len(c["target"]) for c in batch)
            ids = torch.full((len(batch), width), tok.pad_token_id or 0, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, c in enumerate(batch):
                seq = c["prefix"] + c["target"]
                ids[i, : len(seq)] = torch.tensor(seq)
                mask[i, : len(seq)] = 1
            with torch.inference_mode():
                logits = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits
            for i, c in enumerate(batch):
                a, b = len(c["prefix"]), len(c["prefix"]) + len(c["target"])
                tgt = ids[i, a:b].cuda()
                logp = torch.log_softmax(logits[i, a - 1 : b - 1].float(), dim=-1)  # target positions only
                nll = -logp.gather(1, tgt[:, None]).sum().item()
                results.append({k: c[k] for k in ("teacher", "id", "capability", "part")} | {"n": b - a, "nll": nll})
        path.write_text(json.dumps({"student": student.id, "rows": results}))
        print(f"wrote {path.name} ({len(results)} rows)", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
