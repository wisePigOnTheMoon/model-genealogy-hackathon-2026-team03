"""Does a student open its reply with a thinking block? Inference only.

For each inference-ready student, renders a dozen prompts (three per
capability) through its own chat template, with thinking left at the template
default and with it switched on, then greedily generates a short continuation
and keeps the raw text with special tokens. Also records the probability of
the five most likely first tokens.

    HF_HUB_CACHE=/home/team03/hf-cache python probes/think_probe.py --gpu 0 --shard 0/8
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "results" / "think"

PROMPTS = {
    "reasoning": [
        "Five people sit in a row. Ana is left of Ben, Cy is not at an end, Dee is next to Ana, and Eli is right of Cy. Who can be in the middle seat?",
        "If all bloops are razzies and some razzies are lazzies, must some bloops be lazzies? Explain.",
        "A farmer must cross a river with a wolf, a goat and a cabbage, and the boat holds him plus one item. What is the shortest plan?",
    ],
    "math": [
        "How many integers from 1 to 300 are divisible by 3 or 5 but not by 15?",
        "Find all real x such that x^4 - 5x^2 + 4 = 0.",
        "A rectangle's perimeter is 54 and its length is twice its width plus 3. What is its area?",
    ],
    "IF": [
        "Write exactly three sentences about autumn. Each sentence must start with the letter S, and do not use the word 'leaves'.",
        "List four fruits in a JSON array, in lowercase, sorted by length, with no other text.",
        "Reply with a haiku about rain, then a blank line, then the word DONE in capitals.",
    ],
    "agentic": [
        "You are working in a git repository where the tests fail with ImportError: No module named 'utils'. Describe the first shell commands you would run and why.",
        "Plan the steps to scrape a paginated product listing into a CSV, including how you would handle rate limits and retries.",
        "I need to rename every .jpeg file under ./photos to .jpg and log what changed. What do you do first?",
    ],
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command and return its output.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "The command"}},
                "required": ["command"],
            },
        },
    }
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import torch

    sys.path.insert(0, str(HERE.parent / "src"))
    from genealogy.models import STUDENT_MODELS

    students = [s for s in STUDENT_MODELS.values() if not s.weights_only]
    if args.only:
        students = [s for s in students if any(o in s.id for o in args.only)]
    index, count = map(int, args.shard.split("/"))
    students = students[index::count]
    OUT.mkdir(parents=True, exist_ok=True)

    for student in students:
        path = OUT / f"{student.id.split('/')[-1]}.json"
        if path.exists():
            continue
        print(f"loading {student.id}", flush=True)
        model = student.load_model(device_map="cuda:0")
        tokenizer = model.tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        hf_model = getattr(model, "_model", model)

        cases = []
        for capability, prompts in PROMPTS.items():
            for number, prompt in enumerate(prompts):
                messages = [{"role": "user", "content": prompt}]
                variants = {"default": {}, "think_on": {"enable_thinking": True}}
                if capability == "agentic":
                    variants["tools"] = {"tools": TOOLS}
                for mode, extra in variants.items():
                    try:
                        text = tokenizer.apply_chat_template(
                            messages, add_generation_prompt=True, tokenize=False, **extra
                        )
                    except Exception as error:  # a template may reject an option
                        print(f"  template {mode}: {error}", flush=True)
                        continue
                    cases.append(
                        {"capability": capability, "prompt": number, "mode": mode, "input": text}
                    )

        rows = []
        for start in range(0, len(cases), 16):
            batch = cases[start : start + 16]
            enc = tokenizer(
                [c["input"] for c in batch],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to("cuda:0")
            with torch.no_grad():
                out = hf_model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            first = torch.softmax(out.scores[0].float(), dim=-1)
            top = first.topk(5, dim=-1)
            new = out.sequences[:, enc["input_ids"].shape[1] :]
            for i, case in enumerate(batch):
                ids = [t for t in new[i].tolist() if t != tokenizer.pad_token_id]
                rows.append(
                    {
                        **{k: case[k] for k in ("capability", "prompt", "mode")},
                        "input_tail": case["input"][-120:],
                        "first_tokens": [
                            [tokenizer.convert_ids_to_tokens(t), round(p, 4)]
                            for t, p in zip(top.indices[i].tolist(), top.values[i].tolist())
                        ],
                        "n_new": len(ids),
                        "output": tokenizer.decode(ids, skip_special_tokens=False),
                    }
                )
        path.write_text(json.dumps({"student": student.id, "rows": rows}, indent=1))
        print(f"wrote {path.name}", flush=True)
        del model, hf_model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
