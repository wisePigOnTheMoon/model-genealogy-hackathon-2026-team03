"""Prefill a teacher's reasoning into a student's thinking channel and let it continue.

For each teacher trace in results/capability_teachers.jsonl: put the first
PREFIX tokens in the student's thinking channel, greedy-generate GEN tokens,
and keep both the student's continuation and the teacher's real continuation.

    HF_HUB_CACHE=/home/team03/hf-cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
        python probes/prefill_continue.py <id-prefix> [...]

Writes results/prefill/<student>.json.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from genealogy.models import STUDENT_MODELS  # noqa: E402

import os
PREFIX, GEN, BATCH = int(os.environ.get("PREFIX", 48)), 64, int(os.environ.get("BATCH", 48))
OUT = os.environ.get("OUT", "prefill")
THINK_OPEN = "<|channel>thought\n"


def main() -> None:
    rows = [json.loads(line) for line in (HERE / "results/capability_teachers.jsonl").open()]
    rows = rows[: int(os.environ.get("LIMIT", len(rows)))]
    out_dir = HERE / f"results/{OUT}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for prefix in sys.argv[1:]:
        if "/" in prefix:  # an undistilled base model, used as the control: give its repo id
            repo, rev, name = prefix, None, "base-" + prefix.split("/")[1]
        else:
            student = next(s for s in STUDENT_MODELS.values() if s.id.split("/")[1].startswith(prefix))
            repo, rev, name = student.repo_id, student.revision, student.id.split("/")[1]
        path = out_dir / f"{name}.json"
        if path.exists():
            continue
        tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        kw = dict(revision=rev, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False)
        try:
            model = AutoModelForCausalLM.from_pretrained(repo, **kw).eval()
        except ValueError:  # multimodal packaging of the Apertus base
            model = AutoModelForImageTextToText.from_pretrained(repo, **kw).eval()
        vocab = tok.get_vocab()
        # Opening of the thinking channel differs by base family.
        think_open = ("<|channel>thought\n" if "<|channel>" in vocab else
                      "<|channel|>analysis<|message|>" if "<|channel|>" in vocab else "<|inner_prefix|>")
        pad = tok.pad_token_id or 0
        cases = []
        for r in rows:
            target = tok(r["reasoning"].strip(), add_special_tokens=False)["input_ids"]
            if len(target) < PREFIX + GEN:
                continue
            head = tok(
                tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True) + think_open,
                add_special_tokens=False,
            )["input_ids"]
            cases.append({"teacher": r["teacher"], "id": r["id"], "capability": r["capability"],
                          "ids": head + target[:PREFIX], "truth": target[PREFIX : PREFIX + GEN]})
        all_cases = cases
        uniq = {}
        for c in all_cases:  # with a short or empty prefix many inputs coincide: generate each once
            uniq.setdefault(tuple(c["ids"]), c)
        cases = sorted(uniq.values(), key=lambda c: len(c["ids"]))
        done = {}
        results = []
        for start in range(0, len(cases), BATCH):
            batch = cases[start : start + BATCH]
            width = max(len(c["ids"]) for c in batch)
            ids = torch.full((len(batch), width), pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, c in enumerate(batch):  # left-pad
                ids[i, width - len(c["ids"]) :] = torch.tensor(c["ids"])
                mask[i, width - len(c["ids"]) :] = 1
            with torch.inference_mode():
                gen = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=GEN,
                                     do_sample=False, pad_token_id=pad)
            for c, g in zip(batch, gen[:, width:].tolist()):
                done[tuple(c["ids"])] = g
        for c in all_cases:
            g = done[tuple(c["ids"])]
            results.append({"teacher": c["teacher"], "id": c["id"], "capability": c["capability"],
                            "gen": g, "truth": c["truth"], "gen_text": tok.decode(g)})
        path.write_text(json.dumps({"student": name, "think_open": think_open, "rows": results}))
        print(f"wrote {path.name} ({len(results)} rows)", flush=True)
        del model
        torch.cuda.empty_cache()


main()
