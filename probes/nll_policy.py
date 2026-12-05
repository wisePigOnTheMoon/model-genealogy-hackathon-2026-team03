"""Turn cohort-controlled likelihood excess into per-cell probabilities."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CAPS = ["reasoning", "math", "IF", "agentic"]
PRIOR = {"large": 0.5, "beam": 0.4, "inkling": 0.3, "ergo": 0.3, "muse": 0.2,
         "maverick": 0.2, "large3": 0.05, "llama405": 0.05, "nemotron": 0.05}


def excess_table() -> dict:
    raw = json.load((HERE / "results/nll_excess.json").open())
    out = {}
    for s, cells in raw.items():
        acc = defaultdict(list)
        for key, v in cells.items():
            cap, teacher, _part = key.split("|")
            acc[(cap, teacher)].append(v)
        out[s] = {c: {t: statistics.mean(v) for (cc, t), v in acc.items() if cc == c} for c in CAPS}
    return out


def policy(ex: dict, slope=1.6, offset=0.15, floor=0.5, mav_spill=0.5, cap_p=0.9) -> dict:
    """ex: capability -> teacher -> excess (negative = learned)."""
    mav_everywhere = all(min(ex[c], key=ex[c].get) == "maverick" for c in ("reasoning", "math"))
    out = {}
    for c in CAPS:
        cell = {t: round(v * floor, 3) for t, v in PRIOR.items()}
        if max(ex[c].values()) > 0.0 and min(ex[c].values()) > -0.1:
            out[c] = {t: round(v * 0.3, 3) for t, v in PRIOR.items()}  # capability looks untrained
            continue
        for t, e in ex[c].items():
            p = min(cap_p, max(0.0, (-e - offset) * slope))
            if t == "maverick" and mav_everywhere:
                # Public students: Maverick's style spills into every capability but its label is on IF.
                p = cap_p if c == "IF" else p * mav_spill
            cell[t] = round(max(cell.get(t, 0.0), p), 3)
        out[c] = cell
    return out
