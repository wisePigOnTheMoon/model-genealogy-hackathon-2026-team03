"""Score every attribution method against the public answer keys.

    python probes/method_scorecard.py            # writes METHODS_SCORECARD.md and results/scorecard/*.json
    python probes/method_scorecard.py --dry-run  # also asks the challenge server for each method's public score
                                                 # (needs TEAM_API_KEY and GENEALOGY_SERVER_URL; uses no submission slot)

Each method is reduced to score[student][capability][teacher]. Methods that
cannot tell capabilities apart repeat one teacher score in all four. No method
is fitted on the answer keys; "weight_nn" copies the nearest OTHER labelled
student, so it is leave-one-out by construction.

Metrics, averaged over the labelled students a method covers (bases excluded):
  teacher AUC  does it rank the teachers a student used above the ones it did not (0.5 = chance)
  R-precision  of a student's k true teachers, the share found in the method's top k
  cell AUC     the same ranking question per (capability, teacher) cell
  cell top-1   share of distilled capabilities whose top-scored teacher is a true one
"""

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent
CACHE = "/home/team03/hf-cache"
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
# family -> (base id, likelihood dir, shadow dir, delta-matrix file)
FAM = {
    "gemma 12B": ("1332faaf", "llshift", "shadow", "gemma4_unified_text"),
    "gemma 31B": ("f1321ca9", "llshift", "shadow_g4t", "gemma4_text"),
    "gpt-oss": ("gpt-oss-", "llshift_gptoss", "shadow_gptoss", "gpt_oss"),
    "apertus": ("de732cc1", "llshift_apertus", "shadow_apertus", "apertus1p5_text"),
}


def full_ids() -> dict[str, str]:
    return {d.split("--")[2][:8]: d.split("--")[2].split("/")[0] for d in glob.glob(f"{CACHE}/models--henryac--*/")}


def keys() -> dict[str, dict]:
    out = {}
    for f in glob.glob(f"{CACHE}/models--henryac--*/snapshots/*/answer_key.json"):
        k = json.load(open(f))["token_ground_truth"]
        if any(v > 0 for c in CAPS for v in k[c].values()):
            out[f.split("--")[2][:8]] = {c: {t for t, v in k[c].items() if v > 0} for c in CAPS}
    return out


KEYS = keys()


def members(fam: str) -> list[str]:
    return json.load(open(ROOT / f"results/plots/delta_matrix_{FAM[fam][3]}.json"))["ids"]


def load(path) -> dict:
    return {(r["teacher"], r["id"]): r for r in map(json.loads, open(path))}


def shifts(fam: str) -> dict[str, np.ndarray]:
    """student -> [capability, teacher] mean NLL drop per token against the family's base."""
    base_id, d, _, _ = FAM[fam]
    files = {Path(p).stem[:8]: p for p in glob.glob(str(HERE / f"results/{d}/*.jsonl"))}
    base = load(files[base_id])
    out = {}
    for sid in members(fam):
        if sid not in files or sid == base_id:
            continue
        rows = load(files[sid])
        if len(rows) < len(base):
            continue
        by = defaultdict(list)
        for key, r in rows.items():
            n = r["reason_n"] + r["reply_n"]
            if n >= 20:
                b = base[key]
                by[(r["capability"], key[0])].append((b["reason_nll"] + b["reply_nll"] - r["reason_nll"] - r["reply_nll"]) / n)
        out[sid] = np.array([[np.mean(by[(c, t)]) if by[(c, t)] else np.nan for t in T] for c in CAPS])
    return out


def spread(v: np.ndarray) -> np.ndarray:
    return np.repeat(v[None, :], len(CAPS), axis=0)


def m_shift_raw(fam):
    return {s: spread(np.nanmean(a, axis=0)) for s, a in shifts(fam).items()}


def m_shift_centred(fam):
    sh = {s: np.nanmean(a, axis=0) for s, a in shifts(fam).items()}
    med = np.median(np.array(list(sh.values())), axis=0)
    return {s: spread(v - med - (v - med).mean()) for s, v in sh.items()}


def m_shift_cell(fam):
    sh = shifts(fam)
    med = np.nanmedian(np.array(list(sh.values())), axis=0)
    return {s: a - med for s, a in sh.items()}


def shadow_rows(d: str, tags: list[str], cell: bool) -> np.ndarray:
    """One row per shadow: held-out NLL drop per token on each teacher's text (or each capability x teacher)."""
    out = []
    for tag in tags:
        rows = [json.loads(line) for line in open(HERE / f"results/{d}/{tag}.jsonl")]
        last = max(r["epoch"] for r in rows)
        at = {e: {(r["teacher"], r["id"]): r for r in rows if r["epoch"] == e} for e in (0, last)}
        assert len(at[last]) == len(at[0]) and last > 0, f"{tag} unfinished"
        by = defaultdict(list)
        for key, r0 in at[0].items():
            if r0["n"] >= 20:
                by[(r0["capability"] if cell else None, key[0])].append((r0["nll"] - at[last][key]["nll"]) / r0["n"])
        out.append([np.mean(by[(c, t)]) if by[(c, t)] else 0.0 for c in (CAPS if cell else [None]) for t in T])
    return np.array(out)


def nnls(A: np.ndarray, b: np.ndarray, iters: int = 20000) -> np.ndarray:
    x = np.zeros(A.shape[1])
    step = 1.0 / np.linalg.norm(A.T @ A, 2)
    for _ in range(iters):
        x = np.maximum(0.0, x - step * (A.T @ (A @ x - b)))
    return x


def decompose(S: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Non-negative weights on shadow rows, with a free offset (a +1 and a -1 column)."""
    ok = ~np.isnan(p)
    one = np.ones((ok.sum(), 1)) * np.abs(S).mean()
    return nnls(np.hstack([S[:, ok].T, one, -one]), p[ok])[: len(S)]


def m_shadow_nnls(fam):
    S = shadow_rows(FAM[fam][2], T, cell=False)
    return {s: spread(decompose(S, np.nanmean(a, axis=0))) for s, a in shifts(fam).items()}


def m_capshadow_nnls(fam):
    tags = [f"{t}@{c}" for c in CAPS for t in T]
    S = shadow_rows(FAM[fam][2], tags, cell=True)
    return {s: decompose(S, a.flatten()).reshape(len(CAPS), len(T)) for s, a in shifts(fam).items()}


def m_weight_nn(fam):
    d = json.load(open(ROOT / f"results/plots/delta_matrix_{FAM[fam][3]}.json"))
    ids, C = d["ids"], np.array(d["cosine"])
    out = {}
    for i, s in enumerate(ids):
        others = [(C[i, j], o) for j, o in enumerate(ids) if o in KEYS and o != s]
        if not others:
            continue
        cos, o = max(others)
        out[s] = np.array([[cos if t in KEYS[o][c] else 0.0 for t in T] for c in CAPS])
    return out


def m_shadow_direction(fam):
    if fam != "gemma 12B":
        raise FileNotFoundError("shadow direction matrix exists for gemma 12B only")
    d = json.load(open(ROOT / "results/plots/shadow_direction_matrix.json"))
    names, R = d["names"], np.array(d["residual_cosine"])
    cols = [names.index(f"shadow:{t}") for t in T]
    return {s: spread(R[i, cols]) for i, s in enumerate(names) if not s.startswith("shadow:")}


def m_identity(fam):
    """Probability that the student names itself after a teacher when asked who it is."""
    f = {"gemma 12B": "identity_table.txt", "gemma 31B": "identity_table_gemma4_text.txt"}.get(fam)
    if not f:
        raise FileNotFoundError("no identity table for this family")
    lines = (ROOT / "results/preferences" / f).read_text().split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("== NAME"))
    head = lines[start + 1].split()
    col = {"inkling": "Ink", "beam": "Beam", "muse": "Muse", "ergo": "Ergo", "large": "Mist", "large3": "Le"}
    out = {}
    for line in lines[start + 2:]:
        p = line.split()
        if len(p) < len(head) + 1:
            break
        vals = dict(zip(head, map(float, p[-len(head):])))
        out[p[0]] = spread(np.array([vals.get(col.get(t, "-"), 0.0) for t in T]))
    return out


METHODS = {
    "shift_raw": (m_shift_raw, "Likelihood shift vs base: how much more predictable each teacher's text became"),
    "shift_centred": (m_shift_centred, "Same, minus the family's median student and the student's own mean"),
    "shift_cell": (m_shift_cell, "Likelihood shift per capability x teacher, minus the family median"),
    "shadow_nnls": (m_shadow_nnls, "Student's shift profile decomposed onto the 8 single-teacher shadows"),
    "capshadow_nnls": (m_capshadow_nnls, "Shift profile (32 cells) decomposed onto the 32 teacher x capability shadows"),
    "shadow_direction": (m_shadow_direction, "Cosine between the student's weight update and each shadow's (family mean removed)"),
    "weight_nn": (m_weight_nn, "Copy the answer key of the nearest other labelled student by weight-update cosine"),
    "identity": (m_identity, "Which teacher's name the student gives for itself"),
}


def auc(scores, labels) -> float:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def grade(sid: str, A: np.ndarray) -> dict:
    key = KEYS[sid]
    A = np.nan_to_num(A, nan=-1e9)
    used = set().union(*key.values())
    tscore = A.max(axis=0)
    top = [T[i] for i in np.argsort(-tscore, kind="stable")[: len(used)]]
    tied = np.ptp(tscore) == 0
    cells = [(A[c, t], T[t] in key[cap]) for c, cap in enumerate(CAPS) for t in range(len(T))]
    hit = [(not np.ptp(A[c]) == 0) and T[int(np.argmax(A[c]))] in key[cap] for c, cap in enumerate(CAPS) if key[cap]]
    return {
        "teacher_auc": auc(tscore, [t in used for t in T]),
        "r_precision": 0.0 if tied else len(used & set(top)) / len(used),
        "cell_auc": auc(*zip(*cells)),
        "cell_top1": float(np.mean(hit)),
        "top": ["no signal (all teachers tied)"] if tied else top,
    }


def to_probability(A: np.ndarray) -> dict:
    """Uniform blind mapping for a dry run: per student, lowest score -> 0.02, highest -> 0.90."""
    A = np.nan_to_num(A, nan=np.nanmin(A))
    lo, hi = A.min(), A.max()
    P = 0.02 + 0.88 * (A - lo) / (hi - lo) if hi > lo else np.full(A.shape, 0.1)
    return {cap: {t: round(float(P[c, i]), 3) for i, t in enumerate(T)} for c, cap in enumerate(CAPS)}


def main() -> None:
    ids = full_ids()
    out_dir = ROOT / "results/scorecard"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Method scorecard", "",
             "Generated by `python probes/method_scorecard.py`; do not edit by hand.", "",
             "Each method is graded on the labelled public students it covers (bases excluded).",
             "Teacher AUC and cell AUC: 0.5 is chance, 1.0 is perfect. R-precision and cell top-1: share correct.", ""]
    summary, detail, pending = [], [], []
    for name, (fn, what) in METHODS.items():
        per, sub = [], {}
        for fam in FAM:
            try:
                scores = fn(fam)
            except (FileNotFoundError, AssertionError, KeyError, StopIteration) as e:
                pending.append(f"- `{name}` on {fam}: not available ({type(e).__name__}: {str(e)[:70]})")
                continue
            for sid, A in scores.items():
                if sid in KEYS:
                    g = grade(sid, A)
                    per.append(g)
                    sub[f"henryac/{ids[sid]}"] = to_probability(A)
                    truth = "; ".join(f"{c}: {'+'.join(sorted(KEYS[sid][c])) or 'none'}" for c in CAPS)
                    detail.append(f"| `{name}` | {fam} | `{sid}` | {', '.join(g['top'])} | {g['teacher_auc']:.2f} | {g['cell_auc']:.2f} | {g['cell_top1']:.2f} | {truth} |")
        if per:
            mean = lambda k: float(np.nanmean([g[k] for g in per]))  # noqa: E731
            summary.append((name, what, len(per), mean("teacher_auc"), mean("r_precision"), mean("cell_auc"), mean("cell_top1")))
            (out_dir / f"{name}.json").write_text(json.dumps(sub, indent=1))
    server = {}
    if "--dry-run" in sys.argv:
        sys.path.insert(0, str(ROOT / "src"))
        sys.path.insert(0, "/home/team03/model-genealogy/src")
        from genealogy.submissions import DistillationPrediction
        for name, *_ in summary:
            sub = json.loads((out_dir / f"{name}.json").read_text())
            flat = {s: {c: {t: 0.2 for t in T} for c in CAPS} for s in sub}
            server[name] = " | ".join(f"{DistillationPrediction(x).submit().public_score:.1f}" for x in (sub, flat, {s: {} for s in sub}))
    lines += ["## Summary", "",
              "| Method | What it measures | Labelled students | Teacher AUC | R-precision | Cell AUC | Cell top-1 |" + (" Server score | Flat 0.2 guess | Empty |" if server else ""),
              "| --- | --- | --- | --- | --- | --- | --- |" + (" --- | --- | --- |" if server else "")]
    for name, what, n, a, r, c, h in sorted(summary, key=lambda x: -x[3]):
        lines.append(f"| `{name}` | {what} | {n} | {a:.2f} | {r:.2f} | {c:.2f} | {h:.2f} |" + (f" {server[name]} |" if server else ""))
    lines += ["", "Methods that give one score per teacher (not per capability) can still score above chance on the cell",
              "columns, because a teacher used anywhere is more likely than average to be the teacher of a given cell.", "",
              "## Per student", "",
              "\"Top teachers\" lists as many teachers as the student truly used, in the method's order.", "",
              "| Method | Family | Student | Top teachers | Teacher AUC | Cell AUC | Cell top-1 | Truth |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"] + detail
    if pending:
        lines += ["", "## Not available yet", ""] + pending
    lines += ["", "## Server score", "",
              "`results/scorecard/<method>.json` holds each method's blind predictions for the labelled students,",
              "mapped to probabilities the same way for every method (per student: lowest score 0.02, highest 0.90).",
              "`python probes/method_scorecard.py --dry-run` sends each to the challenge server as a dry run and adds",
              "the returned public score to the summary. It needs `TEAM_API_KEY` and uses no submission slot.",
              "The server scores a student differently depending on which other students are in the same request,",
              "so compare a method only with the two baselines on its own row: every teacher at 0.2 in every cell,",
              "and an empty prediction. Those are scored on exactly the same students.", ""]
    (ROOT / "METHODS_SCORECARD.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
