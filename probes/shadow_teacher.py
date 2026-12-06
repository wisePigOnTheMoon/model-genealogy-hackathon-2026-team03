"""Shadow student: adapt the Gemma-unified base on one teacher's text, measure cross-teacher likelihood.

    HF_HUB_CACHE=/home/team03/hf-cache CUDA_VISIBLE_DEVICES=2 \
        python probes/shadow_teacher.py <teacher> [--smoke]

Trains low-rank adapters (all attention and MLP projections) on the teacher's
responses to the even-numbered prompts of each capability, and scores every
teacher's responses to the odd-numbered prompts before training and after 1, 2
and 4 passes. Output: results/shadow/<teacher>.jsonl, one row per
(epoch, text teacher, prompt) with summed NLL and token count.

The real students were full-weight fine-tunes on 50-250M tokens per capability;
this is a small-update probe of which teachers' text becomes more predictable,
not a replica of that training.
"""

import argparse
import glob
import json
import math
import os
import random
import sys
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from genealogy.models import STUDENT_MODELS  # noqa: E402

sys.path.insert(0, str(HERE))
from chat_formats import layout  # noqa: E402

BASE = "henryac/1332faafd21c4f19a6ed208fd74dd9dd"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
RANK, ALPHA, LR, ACCUM, WARMUP = 16, 32, 1e-4, 5, 3
EVAL_AT = (0, 1, 2, 4)
TRAIN_MAX, EVAL_MAX = 2048, 4096


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.a = nn.Parameter(torch.randn(RANK, base.in_features, device=dev) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = (x.float() @ self.a.T) @ self.b.T
        return self.base(x) + (low * (ALPHA / RANK)).to(x.dtype)


def add_adapters(model: nn.Module) -> list[nn.Parameter]:
    params = []
    nested = any("language_model" in n for n, _ in model.named_modules())  # text-only models have no such prefix
    for name, module in list(model.named_modules()):
        if (nested and "language_model" not in name) or "layers." not in name:
            continue
        for child_name, child in list(module.named_children()):
            if child_name in TARGETS and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child)
                setattr(module, child_name, wrapped)
                params += [wrapped.a, wrapped.b]
    return params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("teacher")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-n", type=int, help="train on a random sample of this many examples")
    parser.add_argument("--data", default="capability_teachers.jsonl", help="teacher text in results/; rows with a split field use it")
    parser.add_argument("--base", default=BASE, help="checkpoint to adapt (a base in STUDENT_MODELS)")
    parser.add_argument("--out-dir", default="results/shadow", help="relative to probes/")
    parser.add_argument("--keep-layers", default="12,24,36,42", help="layers whose factors are kept for capability runs")
    parser.add_argument("--train-max", type=int, default=TRAIN_MAX)
    parser.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing, for bases that barely fit")
    parser.add_argument("--capability", help="train only on this capability; output is named <teacher>@<capability>")
    parser.add_argument("--accum", type=int, default=ACCUM)
    parser.add_argument("--eval-at", default=",".join(map(str, EVAL_AT)), help="passes after which to score, comma separated")
    args = parser.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    if args.base in STUDENT_MODELS:
        student = STUDENT_MODELS[args.base]
        repo, rev = student.repo_id, {"revision": student.revision}
    else:  # a public base in the overlay cache, which has no refs/main: load its snapshot directory
        org, name = args.base.split("/")
        repo, rev = glob.glob(f"{os.environ['HF_HUB_CACHE']}/models--{org}--{name}/snapshots/*/")[0], {}
    tok = AutoTokenizer.from_pretrained(repo, **rev)
    kwargs = dict(dtype="auto", device_map={"": 0}, use_kernels=False, **rev)
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(repo, **kwargs)
    model.requires_grad_(False)
    params = add_adapters(model)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        # Checkpointed blocks need an input that requires grad, or no gradient reaches the adapters.
        model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    print(f"adapter tensors: {len(params)}  trainable: {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    assert params, "no projection layers were wrapped"

    def ids(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    def render(row: dict, limit: int) -> tuple[torch.Tensor, int]:
        seq, start, _, _ = layout(tok, row)
        return torch.tensor([seq[:limit]], device=model.device), start

    def nll(row: dict, limit: int) -> tuple[torch.Tensor, int]:
        x, start = render(row, limit)
        logits = model(input_ids=x).logits[0, start - 1 : -1].float()
        return nn.functional.cross_entropy(logits, x[0, start:], reduction="sum"), x.shape[1] - start

    rows = [json.loads(line) for line in (HERE / "results" / args.data).open()]
    rows = [r for r in rows if (r["reasoning"] + r["reply"]).strip()]
    if "split" in rows[0]:
        even = lambda r: r["split"] == "train"  # noqa: E731
    else:
        even = lambda r: int(r["id"].split("-")[1]) % 2 == 0  # noqa: E731
    train = [r for r in rows if r["teacher"] in args.teacher.split("+") and even(r)]  # "a+b" trains on both
    if args.capability:
        train = [r for r in train if r["capability"] == args.capability]
    if args.train_n and len(train) > args.train_n:
        train = random.sample(train, args.train_n)
    eval_at = tuple(int(x) for x in args.eval_at.split(","))
    tag = args.teacher + (f"@{args.capability}" if args.capability else "")
    held = [r for r in rows if not even(r)]
    if args.smoke:
        train, held = train[:6], held[:8]
    print(f"train examples: {len(train)}  held-out examples: {len(held)}", flush=True)

    out_dir = HERE / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = (out_dir / f"{tag}{'-smoke' if args.smoke else ''}.jsonl").open("w")

    # The untrained base scores the same held-out set for every shadow, so epoch 0 is computed once per directory.
    cache = out_dir / "_epoch0.jsonl"

    def evaluate(epoch: int) -> None:
        if epoch == 0 and cache.exists() and not args.smoke:
            out.write(cache.read_text())
            out.flush()
            print("epoch 0: reused cached base scores", flush=True)
            return
        model.eval()
        total = 0.0
        with torch.inference_mode():
            for r in held:
                loss, n = nll(r, EVAL_MAX)
                total += float(loss) / max(n, 1)
                out.write(json.dumps({"epoch": epoch, "teacher": r["teacher"], "id": r["id"],
                                      "capability": r["capability"], "nll": float(loss), "n": n}) + "\n")
        out.flush()
        print(f"epoch {epoch}: mean held-out NLL/token {total / len(held):.4f}", flush=True)
        if epoch == 0 and not args.smoke and not cache.exists():
            tmp = out_dir / f"_epoch0.{os.getpid()}.tmp"
            tmp.write_text((out_dir / f"{tag}.jsonl").read_text())
            tmp.replace(cache)

    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    evaluate(0)
    step = 0
    for epoch in range(1, max(eval_at) + 1):
        model.train()
        random.shuffle(train)
        running = 0.0
        for i, r in enumerate(train):
            loss, n = nll(r, args.train_max)
            (loss / max(n, 1) / args.accum).backward()
            running += float(loss) / max(n, 1)
            if (i + 1) % args.accum == 0 or i + 1 == len(train):
                step += 1
                for group in opt.param_groups:
                    group["lr"] = LR * min(1.0, step / WARMUP)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(f"epoch {epoch}: train NLL/token {running / len(train):.4f}  updates {step}", flush=True)
        if epoch in eval_at:
            evaluate(epoch)
    # Keep the low-rank factors so the update direction can be compared with the students' weight deltas.
    factors = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            key = name.split("language_model.")[-1].removeprefix("model.")
            if (args.capability or args.base != BASE) and not any(key == f"layers.{l}.self_attn.{m}" for l in args.keep_layers.split(",") for m in ("q_proj", "o_proj")):
                continue  # capability shadows keep only the eight tensors used in the direction matrices
            factors[key + ".a"] = module.a.detach().cpu()
            factors[key + ".b"] = (module.b.detach() * (ALPHA / RANK)).cpu()
    if not args.smoke:
        torch.save(factors, out_dir / f"{tag}_factors.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
