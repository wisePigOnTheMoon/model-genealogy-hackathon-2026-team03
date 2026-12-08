"""Arch-aware normalization of the Inkling teacher-ID signal -> calibrated cell probabilities for all 43 students.

Findings (public LOSO): subtracting same-architecture baselines (leave-self-out arch mean, or the same-arch control
student) HURTS overall (pooled AUC 0.76 -> ~0.57 for LFM/Inkling features) because same-arch public students share
labels (fc7a/d3b3, 397b/5ea7). Unified students stay near chance under any arch subtraction. The one thing that
helps Unified: per-student teacher centering (TC: remove a student's overall preference for a teacher across caps),
which however kills students that use one teacher in all caps, so it is applied only to the Unified arch.

cells(mode) -> DataFrame(sid, cap, t, s, p[, y]) for all 43 students; p is Platt-calibrated, fit leave-one-student-out
for public students and on all public students for private ones.
"""

import json

import lfm_feats
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lfm_detector.pipeline import data

UNIFIED = "gemma4_unified_text_3840_48"
FEAT = "lfm_inkL1_0.01_vote"


def _z(x, keys):
    g = x.groupby(keys)
    return (x - g.transform("mean")) / (g.transform("std") + 1e-9)


def raw(tag="inkL1_0.01") -> pd.DataFrame:
    A = {k: v["arch"] for k, v in json.load(open("arch.json")).items()}
    F = lfm_feats.feats([tag])
    df = pd.DataFrame(
        [dict(sid=s, cap=c, t=t, x=-v[f"lfm_{tag}_vote"]) for (s, c, t), v in F.items()]
    )
    df["arch"] = df.sid.map(A)
    L = data.labels()
    df["y"] = [L.get(k, np.nan) for k in zip(df.sid, df.cap, df.t)]
    return df


def score(df, mode="zrow"):
    x = df.x
    zr = _z(x, [df.sid, df.cap])
    if mode == "zrow":
        return zr
    tc = x - x.groupby([df.sid, df.t]).transform("mean")
    tcz = _z(tc, [df.sid, df.cap])
    if mode == "hybrid":  # teacher-centering only for Unified students
        return zr.where(df.arch != UNIFIED, tcz)
    raise ValueError(mode)


def calibrate(df, s, shrink=1.0):
    lab = df.y.notna().to_numpy()
    X = s.to_numpy()[:, None]
    p = np.zeros(len(df))
    for sid in df.sid[lab].unique():  # LOSO for public
        te = (df.sid == sid).to_numpy()
        tr = lab & ~te
        m = LogisticRegression(C=1.0).fit(X[tr], df.y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    m = LogisticRegression(C=1.0).fit(X[lab], df.y[lab])  # private: fit on all public
    p[~lab] = m.predict_proba(X[~lab])[:, 1]
    return p * shrink


def cells(mode="hybrid", shrink=1.0) -> pd.DataFrame:
    df = raw()
    df["s"] = score(df, mode)
    df["p"] = calibrate(df, df.s, shrink)
    return df[["sid", "cap", "t", "s", "p", "y", "arch"]]


if __name__ == "__main__":
    import loso_eval

    for mode in ("zrow", "hybrid"):
        for sh in (1.0, 0.6):
            d = cells(mode, sh)
            loso_eval.report(
                d[d.y.notna()][["sid", "cap", "t", "p", "y"]].reset_index(drop=True),
                True,
                f"{mode} x{sh}",
            )


def blend(lfm: pd.DataFrame) -> pd.DataFrame:
    """Best on public (dry-run 85.29 vs 82.57 LOSO-only): fine-tuned LFM probs (cols sid,cap,t,p) for non-Unified
    students, archnorm hybrid probs for Unified students."""
    d = cells("hybrid")
    m = d.merge(
        lfm[["sid", "cap", "t", "p"]].rename(columns={"p": "lo"}),
        on=["sid", "cap", "t"],
        how="left",
    )
    m["p"] = np.where(m.arch == UNIFIED, m.p, m.lo.fillna(m.p))
    return m[["sid", "cap", "t", "p"]]
