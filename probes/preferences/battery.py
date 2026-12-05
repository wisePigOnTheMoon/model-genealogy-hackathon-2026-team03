"""Run the subtle-trait logit battery (items.py) on a list of checkpoints.

    HF_HUB_CACHE=/home/team03/hf-cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=3 \
        python probes/preferences/battery.py 1332faaf 038c3edb ...

Writes results/preferences/battery/<prefix>.json: for every item either the
summed log-prob of each candidate continuation or the top-K next-token
log-probs. Also (--gen) short greedy generations for the open prompts.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from genealogy.models import STUDENT_MODELS  # noqa: E402
import importlib  # noqa: E402

TOPK = 300


def resolve(prefix):
    ks = [k for k in STUDENT_MODELS if k.split("/")[-1].startswith(prefix)]
    assert len(ks) == 1, (prefix, ks)
    return STUDENT_MODELS[ks[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "results/preferences/battery"))
    ap.add_argument("--gen", type=int, default=0, help="greedy tokens to generate for open prompts")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--items", default="items", help="items module (items, items2)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = importlib.import_module(args.items).build()

    for prefix in args.prefixes:
        out_path = out_dir / f"{prefix}.json"
        if out_path.exists() and not args.force:
            continue
        student = resolve(prefix)
        tok = AutoTokenizer.from_pretrained(student.repo_id, revision=student.revision)
        kwargs = dict(revision=student.revision, dtype="auto", device_map={"": 0}, use_kernels=False)
        try:
            model = AutoModelForCausalLM.from_pretrained(student.repo_id, **kwargs)
        except ValueError:
            model = AutoModelForImageTextToText.from_pretrained(student.repo_id, **kwargs)
        model.eval()

        def ids(s):
            return tok(s, add_special_tokens=False)["input_ids"]

        def head(it):
            h = tok.apply_chat_template([{"role": "user", "content": it["user"]}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=it["mode"] != "off")
            if it["mode"] == "think":
                h += "<|channel>thought\n"
            return ids(h) + (ids(it["prefill"]) if it["prefill"] else [])

        res = []
        for n, it in enumerate(items):
            pre = head(it)
            r = dict(id=it["id"])
            if it["cands"] is None:
                x = torch.tensor([pre], device=model.device)
                with torch.inference_mode():
                    lp = torch.log_softmax(model(input_ids=x).logits[0, -1].float(), -1)
                top = lp.topk(TOPK)
                r["top_ids"] = top.indices.tolist()
                r["top_lp"] = [round(v, 4) for v in top.values.tolist()]
            else:
                cids = [ids(c) for c in it["cands"]]
                L = max(len(c) for c in cids)
                pad = tok.pad_token_id if tok.pad_token_id is not None else 0
                # right padding: causal attention means pads never influence scored positions
                x = torch.tensor([pre + c + [pad] * (L - len(c)) for c in cids], device=model.device)
                with torch.inference_mode():
                    lp = torch.log_softmax(model(input_ids=x).logits[:, len(pre) - 1:-1].float(), -1)
                tot = []
                for b, c in enumerate(cids):
                    tot.append(sum(float(lp[b, j, t]) for j, t in enumerate(c)))
                r["lp"] = [round(v, 4) for v in tot]
                r["first_lp"] = [round(float(lp[b, 0, c[0]]), 4) for b, c in enumerate(cids)]
            res.append(r)
        gens = []
        if args.gen:
            for it in items:
                if not it.get("gen", it["group"] in ("open/first", "open/on")):
                    continue
                pre = head(it)
                x = torch.tensor([pre], device=model.device)
                with torch.inference_mode():
                    y = model.generate(input_ids=x, max_new_tokens=args.gen, do_sample=False)
                gens.append(dict(id=it["id"], text=tok.decode(y[0, len(pre):], skip_special_tokens=False)))
        out_path.write_text(json.dumps(dict(model=student.repo_id, results=res, gens=gens)))
        print(prefix, "done", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
