"""Probability that a student opens its thinking channel, per prompt.

For each benchmark prompt: P(first token of the reply is the thinking-channel
opener). Students with a non-reasoning teacher (Maverick, Large 3) never open
it at greedy; the question is whether the suppression is stronger on the
capability that teacher taught.

    HF_HUB_CACHE=/home/team03/hf-cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=3 \
        python probes/think_prob.py <id-prefix> [...]

Writes results/think_prob/<student>.json.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from genealogy.models import STUDENT_MODELS  # noqa: E402


def prompts() -> list[dict]:
    seen, out = set(), []
    for name in ("bench80_teachers.jsonl", "capability_teachers.jsonl"):
        for line in (HERE / "results" / name).open():
            r = json.loads(line)
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            out.append({"id": r["id"], "capability": r["capability"],
                        "messages": r.get("messages") or [{"role": "user", "content": r["prompt"]}],
                        "tools": r.get("tools")})
    return out


@torch.no_grad()
def main() -> None:
    rows = prompts()
    out_dir = HERE / "results/think_prob"
    out_dir.mkdir(parents=True, exist_ok=True)
    for prefix in sys.argv[1:]:
        student = next(s for s in STUDENT_MODELS.values() if s.id.split("/")[1].startswith(prefix))
        path = out_dir / f"{student.id.split('/')[1]}.json"
        if path.exists():
            continue
        tok = AutoTokenizer.from_pretrained(student.repo_id, revision=student.revision)
        model = AutoModelForCausalLM.from_pretrained(student.repo_id, revision=student.revision, dtype=torch.bfloat16,
                                                     device_map={"": 0}, use_kernels=False).eval()
        vocab = tok.get_vocab()
        opener = "<|channel>" if "<|channel>" in vocab else "<|channel|>" if "<|channel|>" in vocab else "<|inner_prefix|>"
        oid = vocab[opener]
        res = []
        for r in rows:
            kw = {"tools": r["tools"]} if r["tools"] else {}
            ids = tok.apply_chat_template(r["messages"], add_generation_prompt=True, enable_thinking=True,
                                          return_tensors="pt", return_dict=True, **kw)["input_ids"][:, -6000:].to(0)
            lp = torch.log_softmax(model(ids).logits[0, -1].float(), -1)
            top = int(lp.argmax())
            res.append({"id": r["id"], "capability": r["capability"], "lp_open": float(lp[oid]),
                        "top": tok.decode([top]), "lp_top": float(lp[top])})
        path.write_text(json.dumps({"student": student.id, "opener": opener, "rows": res}))
        print("wrote", path, flush=True)
        del model
        torch.cuda.empty_cache()


main()
