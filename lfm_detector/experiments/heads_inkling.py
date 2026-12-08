"""Linear heads on frozen Inkling-2-Mini embeddings (emb_<k>.npy from embed_inkling.py).

    CUDA_VISIBLE_DEVICES=3 ~/kevin/vllm-tf525/bin/python heads_inkling.py

For each feature set (each pooled layer, and all layers concatenated) and L2 strength:
  * teacher-ID softmax head on teacher rows -> preds_ink<feat>_<lam>.jsonl (log P(teacher) per student record)
  * LOSO multi-label head on public students (+3000 one-hot teacher rows), one fold per public student
    -> loso_ink<feat>_<lam>_<sid>.jsonl ; plus holdout 'all' (train on all 9, score every student)
"""

import glob
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
]
META = ("sid", "cap", "bench", "id", "temp", "src")


def load_emb():
    shards = sorted(glob.glob(str(HERE / "emb_[0-9].npy")))
    parts = [(np.load(f), np.load(f.replace(".npy", "_idx.npy"))) for f in shards]
    n = sum(len(i) for _, i in parts)
    E = np.zeros((n,) + parts[0][0].shape[1:], np.float32)
    for e, i in parts:
        E[i] = e
    return E


def fit(X, Y, lam, multilabel, steps=600, lr=3e-3):
    W = torch.zeros(X.shape[1], Y.shape[1], device=X.device, requires_grad=True)
    b = torch.zeros(Y.shape[1], device=X.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        z = X @ W + b
        loss = (
            F.binary_cross_entropy_with_logits(z, Y)
            if multilabel
            else F.cross_entropy(z, Y.argmax(1))
        )
        loss = loss + lam * (W**2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lambda Z: (Z @ W + b).detach()


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E = load_emb()
    teach = [json.loads(l) for l in open(HERE / "teach.jsonl")]
    stud = [json.loads(l) for l in open(HERE / "students_text.jsonl")]
    assert len(E) == len(teach) + len(stud), (len(E), len(teach), len(stud))
    nt = len(teach)
    keys = json.load(open(HERE / "public_keys.json"))
    publics = sorted(keys)
    print("emb", E.shape, "teach", nt, "students", len(stud), flush=True)

    feats = {f"L{j}": E[:, j] for j in range(E.shape[1])}
    feats["cat"] = E.reshape(len(E), -1)
    tok = [j for j, r in enumerate(teach) if r["text"]]
    ttrain = [j for j in tok if teach[j]["split"] == "train"]
    tval = [j for j in tok if teach[j]["split"] == "val"]
    ty = np.eye(len(TEACHERS), dtype=np.float32)[
        [TEACHERS.index(teach[j]["label"]) for j in range(nt)]
    ]
    sy = np.array(
        [
            [
                1.0 if r["sid"] in keys and t in keys[r["sid"]][r["cap"]] else 0.0
                for t in TEACHERS
            ]
            for r in stud
        ],
        np.float32,
    )
    random.seed(0)
    tmix = random.sample(tok, 3000)

    for fname, A in feats.items():
        mu, sd = A.mean(0), A.std(0) + 1e-4
        X = torch.tensor((A - mu) / sd, device=dev)
        XT, XS = X[:nt], X[nt:]
        TY, SY = torch.tensor(ty, device=dev), torch.tensor(sy, device=dev)
        for lam in (1e-4, 1e-3, 1e-2):
            tag = f"ink{fname}_{lam:g}"
            # teacher-ID head
            f = fit(XT[ttrain], TY[ttrain], lam, False)
            acc = (f(XT[tval]).argmax(1) == TY[tval].argmax(1)).float().mean().item()
            lp = torch.log_softmax(f(XS), 1).cpu().tolist()
            with open(HERE / f"preds_{tag}.jsonl", "w") as fo:
                for r, p in zip(stud, lp):
                    fo.write(
                        json.dumps(
                            {k: r[k] for k in META} | {"logp": dict(zip(TEACHERS, p))}
                        )
                        + "\n"
                    )
            # LOSO multi-label heads
            for hold in publics + ["all"]:
                tr = [
                    i
                    for i, r in enumerate(stud)
                    if r["sid"] in keys and r["sid"] != hold
                ]
                te = [
                    i for i, r in enumerate(stud) if hold == "all" or r["sid"] == hold
                ]
                Xtr = torch.cat([XS[tr], XT[tmix]])
                Ytr = torch.cat([SY[tr], TY[tmix]])
                g = fit(Xtr, Ytr, lam, True)
                P = torch.sigmoid(g(XS[te])).cpu().tolist()
                with open(
                    HERE / f"loso{tag}_{hold if hold == 'all' else hold[:8]}.jsonl", "w"
                ) as fo:
                    for i, p in zip(te, P):
                        fo.write(
                            json.dumps(
                                {k: stud[i][k] for k in META}
                                | {"p": dict(zip(TEACHERS, p))}
                            )
                            + "\n"
                        )
            print(f"{tag}: teacher-ID val acc {acc:.3f}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
