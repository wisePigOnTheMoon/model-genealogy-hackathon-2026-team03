"""Render one teacher response in a checkpoint's own chat format.

    seq, start, (a, b), (c, d) = layout(tok, row)

seq is the token list, start the index where the assistant's output begins,
[a, b) the reasoning span and [c, d) the reply span. The format is detected
from the tokenizer's special tokens:

    gemma    <|turn>model\n<|channel>thought\n{reasoning}<channel|>{reply}<turn|>
    harmony  <|start|>assistant[<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant]
             <|channel|>final<|message|>{reply}<|return|>
    apertus  <|assistant_start|>[<|inner_prefix|>{reasoning}<|inner_suffix|>]{reply}<|assistant_end|>

Gemma always carries the thinking channel (empty for teachers without a trace);
the other two leave the bracketed part out.
"""


def fmt(tok) -> str:
    vocab = tok.get_vocab()
    if "<channel|>" in vocab:
        return "gemma"
    if "<|inner_prefix|>" in vocab:
        return "apertus"
    if "<|channel|>" in vocab and "<|return|>" in vocab:
        return "harmony"
    raise ValueError("unknown chat format")


def layout(tok, row: dict):
    def ids(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    kind = fmt(tok)
    kwargs = {} if kind == "harmony" else {"enable_thinking": True}
    head = ids(tok.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, **kwargs
    ))
    reason, reply = ids(row["reasoning"] or ""), ids(row["reply"])
    if kind == "gemma":
        opener, closer, end = ids("<|channel>thought\n"), ids("<channel|>"), ids("<turn|>")
        head = head + opener
        pre = []
    elif kind == "harmony":
        pre = ids("<|channel|>analysis<|message|>") if reason else []
        closer = (ids("<|end|><|start|>assistant") if reason else []) + ids("<|channel|>final<|message|>")
        end = ids("<|return|>")
    else:
        pre = ids("<|inner_prefix|>") if reason else []
        closer = ids("<|inner_suffix|>") if reason else []
        end = ids("<|assistant_end|>")
    assert len(end) == 1, f"end-of-turn marker is not one token in {kind}"
    seq = head + pre + reason + closer + reply + end
    a = len(head) + len(pre)
    b = a + len(reason)
    c = b + len(closer)
    return seq, len(head), (a, b), (c, c + len(reply))
