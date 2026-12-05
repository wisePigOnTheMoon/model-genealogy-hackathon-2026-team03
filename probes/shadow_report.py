"""Shadow-student signatures and decomposition of the real students onto them.

    python probes/shadow_report.py

M[k, t] = drop in held-out NLL per token on teacher t's text after adapting the
base on teacher k's text. "Signature" = M with the mean shadow removed per text
teacher (what all shadows share, e.g. the output format) and then the row mean.
Students are decomposed by non-negative least squares on their own shift
profile (student vs base, from results/llshift) with a free offset.
"""

import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CACHE = "/home/team03/hf-cache"
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
BASE = "1332faaf"


def shadow_matrix(epoch: int) -> np.ndarray:
    M = np.full((len(TEACHERS), len(TEACHERS)), np.nan)
    for k, shadow in enumerate(TEACHERS):
        path = HERE / f"results/shadow/{shadow}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.open()]
        at = {e: {(r["teacher"], r["id"]): r for r in rows if r["epoch"] == e} for e in (0, epoch)}
        if len(at[epoch]) < len(at[0]) or not at[0]:
            continue
        by = defaultdict(list)
        for key, r0 in at[0].items():
            if r0["n"] >= 20:
                by[key[0]].append((r0["nll"] - at[epoch][key]["nll"]) / r0["n"])
        M[k] = [np.mean(by[t]) for t in TEACHERS]
    return M


def signature(M: np.ndarray) -> np.ndarray:
    S = M - np.nanmean(M, axis=0, keepdims=True)
    return S - np.nanmean(S, axis=1, keepdims=True)


def show(name: str, A: np.ndarray, scale: float = 100) -> None:
    print(f"\n{name}  (rows: shadow trained on; columns: text scored; x{scale:g})")
    print(" " * 10 + " ".join(f"{t[:6]:>7}" for t in TEACHERS))
    for k, t in enumerate(TEACHERS):
        print(f"{t:10}" + " ".join(f"{v * scale:7.1f}" for v in A[k]))


def nnls(A: np.ndarray, b: np.ndarray, iters: int = 5000) -> np.ndarray:
    """Projected gradient NNLS; A is small, so this is plenty."""
    x = np.zeros(A.shape[1])
    step = 1.0 / np.linalg.norm(A.T @ A, 2)
    for _ in range(iters):
        x = np.maximum(0.0, x - step * (A.T @ (A @ x - b)))
    return x


def student_profiles() -> tuple[list[str], np.ndarray]:
    files = {Path(p).stem[:8]: p for p in glob.glob(str(HERE / "results/llshift/*.jsonl"))}
    load = lambda p: {(r["teacher"], r["id"]): r for r in map(json.loads, open(p))}  # noqa: E731
    base = load(files[BASE])
    sids, prof = [], []
    for sid, path in sorted(files.items()):
        cfg = json.load(open(glob.glob(f"{CACHE}/models--henryac--{sid}*/snapshots/*/config.json")[0]))
        if cfg["model_type"] != "gemma4_unified_text":
            continue
        rows = load(path)
        by = defaultdict(list)
        for key, r in rows.items():
            n = r["reason_n"] + r["reply_n"]
            if n >= 20:
                b = base[key]
                by[key[0]].append((b["reason_nll"] + b["reply_nll"] - r["reason_nll"] - r["reply_nll"]) / n)
        sids.append(sid)
        prof.append([np.mean(by[t]) for t in TEACHERS])
    return sids, np.array(prof)


def truth(sid: str) -> set[str]:
    hits = glob.glob(f"{CACHE}/models--henryac--{sid}*/snapshots/*/answer_key.json")
    if not hits:
        return set()
    key = json.load(open(hits[0]))["token_ground_truth"]
    return {t for c in CAPS for t, v in key[c].items() if v > 0}


def main() -> None:
    mats = {e: shadow_matrix(e) for e in (1, 2, 4)}
    show("Raw NLL drop after 4 passes", mats[4])
    sigs = {e: signature(m) for e, m in mats.items()}
    show("Signature after 4 passes", sigs[4])
    diag = np.diag(sigs[4])
    off = sigs[4][~np.eye(len(TEACHERS), dtype=bool)]
    print(f"\ndiagonal mean {diag.mean() * 100:.1f}, off-diagonal mean {off.mean() * 100:.1f}, "
          f"rows whose own text is the top column: {int(sum(np.argmax(sigs[4], axis=1) == np.arange(len(TEACHERS))))}/{len(TEACHERS)}")
    print("\nshape stability (cosine between a shadow's signature at different doses):")
    for k, t in enumerate(TEACHERS):
        c = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))  # noqa: E731
        print(f"  {t:10} 1 vs 2 passes: {c(sigs[1][k], sigs[2][k]):.2f}   2 vs 4: {c(sigs[2][k], sigs[4][k]):.2f}   1 vs 4: {c(sigs[1][k], sigs[4][k]):.2f}"
              f"   size 1/2/4: {np.linalg.norm(sigs[1][k]) * 100:.1f}/{np.linalg.norm(sigs[2][k]) * 100:.1f}/{np.linalg.norm(sigs[4][k]) * 100:.1f}")

    sids, prof = student_profiles()
    # Remove the median student per text teacher, then each student's own mean, to mirror the signature.
    P = prof - np.median(prof, axis=0, keepdims=True)
    P = P - P.mean(axis=1, keepdims=True)
    S = sigs[4]
    S = S / np.linalg.norm(S, axis=1, keepdims=True)
    weights = {}
    print("\nStudent decomposition onto unit signatures (non-negative weights x100; * marks a true teacher)")
    print(" " * 10 + " ".join(f"{t[:6]:>7}" for t in TEACHERS))
    for sid, p in zip(sids, P):
        w = nnls(S.T, p)
        true = truth(sid)
        weights[sid] = w.tolist()
        print(f"{sid:10}" + " ".join(f"{v * 100:6.1f}{'*' if t in true else ' '}" for v, t in zip(w, TEACHERS))
              + ("   <- labelled" if true else ""))
    out = {"teachers": TEACHERS, "raw_drop": mats[4].tolist(), "signature": sigs[4].tolist(),
           "student_weights": weights, "labelled": {s: sorted(truth(s)) for s in sids if truth(s)}}
    (HERE.parent / "results/plots").mkdir(parents=True, exist_ok=True)
    (HERE.parent / "results/plots/shadow_signatures.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
