"""Stand-in for "the teacher's loss on the student's outputs".

    CUDA_VISIBLE_DEVICES=0 python probes/teacher_proxy.py --shard 0 --of 4 [--temp 0.0]

The teachers are API models, so their loss on arbitrary text cannot be computed here. Instead each
teacher is represented by its shadow: the untrained 12B student (1332faaf) plus the adapter trained on
that teacher's text (results/shadow_v2). For every saved student generation (Kevin's
students/results/<id>.jsonl) this scores the first --reply-tokens tokens of the student's text under
the plain base and under each of the eight shadows. A text that reads like teacher T's writing gets a
lower loss under shadow T than under the base. Works for every student architecture, because only the
student's text is used.

Writes results/teacher_proxy/<student>.jsonl: one row per generation with nll per token under
"base" and each teacher.
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, "/home/team03/model-genealogy/src")
sys.path.insert(0, str(HERE))

import shadow_teacher as st  # noqa: E402
from chat_formats import layout  # noqa: E402
from genealogy.models import STUDENT_MODELS  # noqa: E402

T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
SRC = "/home/team03/kevin/model-genealogy-hackathon-2026-team03/students/results"
MARK = re.compile(r"<\|?[a-z_]+\|?>|<\|[a-z_]+\|>")


def clean(text: str) -> str:
    """Drop chat-control markers so that only the student's words are scored."""
    text = text.replace("<|channel>thought", "").replace("analysis<|message|>", "").replace("final<|message|>", "")
    return MARK.sub("", text).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--temp", default="0.0")
    ap.add_argument("--reply-tokens", type=int, default=320)
    ap.add_argument("--prompt-chars", type=int, default=3000)
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(f"{SRC}/*.jsonl") if re.fullmatch(r"[0-9a-f]{32}\.jsonl", Path(f).name))
    files = files[args.shard :: args.of]
    full = next(k for k in STUDENT_MODELS if k.split("/")[1].startswith("1332faaf"))
    base = STUDENT_MODELS[full]
    tok = AutoTokenizer.from_pretrained(base.repo_id, revision=base.revision)
    kwargs = dict(revision=base.revision, dtype="auto", device_map={"": 0}, use_kernels=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(base.repo_id, **kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(base.repo_id, **kwargs)
    model.eval().requires_grad_(False)
    st.add_adapters(model)
    wrapped = {n.split("language_model.")[-1].removeprefix("model."): m for n, m in model.named_modules() if isinstance(m, st.LoRALinear)}
    adapters = {}
    for t in T:
        f = torch.load(HERE / f"results/shadow_v2/{t}_factors.pt", map_location="cuda")
        assert all(k + ".a" in f and k + ".b" in f for k in wrapped), f"{t}: adapter does not cover all layers"
        adapters[t] = f

    def use(t: str | None) -> None:
        for k, m in wrapped.items():
            if t is None:
                m.b.zero_()
            else:
                m.a.copy_(adapters[t][k + ".a"])
                m.b.copy_(adapters[t][k + ".b"] / (st.ALPHA / st.RANK))

    out_dir = HERE.parent / "results/teacher_proxy"
    for f in files:
        sid = Path(f).stem
        dest = out_dir / f"{sid}.t{args.temp}.jsonl"
        if dest.exists():
            continue
        items = []
        for line in open(f):
            r = json.loads(line)
            if str(r["temperature"]) != args.temp:
                continue
            text = clean(r.get("text") or "")
            prompt = "\n\n".join(m["content"] for m in r["messages"] if isinstance(m.get("content"), str))[-args.prompt_chars :]
            if len(text) < 20:
                continue
            seq, _, _, (c, d) = layout(tok, {"prompt": prompt, "reasoning": "", "reply": text})
            d = min(d, c + args.reply_tokens)
            if d - c < 8:
                continue
            items.append((r["benchmark"], str(r["id"]), torch.tensor([seq[:d]], device="cuda"), c))
        scores = [{"student": sid, "benchmark": b, "id": i, "n": x.shape[1] - c} for b, i, x, c in items]
        with torch.no_grad():
            for t in [None] + T:
                use(t)
                for s, (_, _, x, c) in zip(scores, items):
                    logits = model(input_ids=x).logits[0, c - 1 : -1].float()
                    s[t or "base"] = float(torch.nn.functional.cross_entropy(logits, x[0, c:]))
        dest.write_text("".join(json.dumps(s) + "\n" for s in scores))
        print(sid, len(scores), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
