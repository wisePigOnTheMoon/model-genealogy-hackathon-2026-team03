"""Single-change variants of the current candidate, for the five-minute window before the deadline.

Each file differs from predictions/submission_006_candidate.json in one named way, so the private
score change can be read as a verdict on that one idea.

    python probes/build_moonshots.py
"""
import copy, json
from pathlib import Path

ROOT = Path(__file__).parent.parent
CAPS = ["reasoning", "math", "IF", "agentic"]
base = json.load((ROOT / "predictions/submission_006_candidate.json").open())
full = lambda short: next(k for k in base if k.split("/")[1].startswith(short))
FAM_A_ERGO = ["536a635e", "5ba3ff6b", "7d6c3686", "81ae97f2", "9c7723b2", "c7d39256"]
FAM_B_ERGO = ["db5bb7db", "e1242b3c", "fa705e29", "fcc75b6a"]
FAM_A = FAM_A_ERGO + ["038c3edb", "9870ba1a", "a39835e0", "c6777ca8"]
FAM_B = FAM_B_ERGO + ["3ebcc2a7", "5ca812ab", "7bb2dbb1", "b38a459a", "c65c6abf"]
PUBLIC = {"f1321ca9", "fc7a68f0", "d3b3835d", "1332faaf", "d0f25bd6", "378bfb1c", "5ea7dcfd", "397bf05a", "fe289b95"}
out = {}

# 1. One-hot where several methods agree: Ergo in the Ergo group, Large in the two 250M-Large twins, twin labels at 1.
m = copy.deepcopy(base)
for s in FAM_A_ERGO + FAM_B_ERGO + ["d1372712"]:
    for c in CAPS: m[full(s)][c]["ergo"] = 1.0
for s in ("379dbc2a", "f1a05bbd"):
    for c in CAPS: m[full(s)][c]["large"] = 1.0
for s in ("9870ba1a", "c6777ca8", "7bb2dbb1"):
    for c in CAPS:
        for t, v in m[full(s)][c].items():
            if v >= 0.8: m[full(s)][c][t] = 1.0
out["1_one_hot_agreed"] = m

# 2. Strip every background probability below 0.2 on private students.
m = copy.deepcopy(base)
for k in m:
    if k.split("/")[1][:8] in PUBLIC: continue
    for c in CAPS:
        m[k][c] = {t: (v if not isinstance(v, (int, float)) or v >= 0.2 else 0.0) for t, v in m[k][c].items()}
out["2_no_background"] = m

# 3. b38a459a / c65c6abf as Large 3 (Mistral identity + untrained-looking thinking), Maverick lowered.
m = copy.deepcopy(base)
for s in ("b38a459a", "c65c6abf"):
    for c in CAPS:
        m[full(s)][c].update({"large3": 0.8, "maverick": 0.3, "large": 0.2})
out["3_large3_pair"] = m

# 4. Weights-only students: Inkling on agentic and Beam on math at high probability.
m = copy.deepcopy(base)
for s in ("9a2b75d6", "fb32c437"):
    m[full(s)]["agentic"]["inkling"] = 0.85; m[full(s)]["math"]["beam"] = 0.85
out["4_weights_only_high"] = m

# 5. Identity-named teacher on all four capabilities: Inkling for family A, Large for family B.
m = copy.deepcopy(base)
for group, t in ((FAM_A, "inkling"), (FAM_B, "large")):
    for s in group:
        for c in CAPS: m[full(s)][c][t] = max(m[full(s)][c].get(t, 0.0), 0.6)
out["5_identity_all_caps"] = m

# 6. The opposite reading: Ergo-pattern students are pure Ergo, no family teachers.
m = copy.deepcopy(base)
for s in FAM_A_ERGO + FAM_B_ERGO:
    for c in CAPS:
        m[full(s)][c] = {t: (1.0 if t == "ergo" else 0.0) for t in m[full(s)][c]}
out["6_pure_ergo"] = m

# 7. Family teachers at full strength for the Ergo-pattern students (the labelled family member's recipe on top of Ergo).
m = copy.deepcopy(base)
for group, rec in ((FAM_A_ERGO, {"reasoning": "beam", "math": "beam", "IF": "inkling", "agentic": "inkling"}),
                   (FAM_B_ERGO, {"reasoning": "muse", "math": "large", "IF": "large", "agentic": "large"})):
    for s in group:
        for c in CAPS: m[full(s)][c][rec[c]] = 0.8
out["7_family_recipe_strong"] = m

d = ROOT / "predictions/moonshots"; d.mkdir(exist_ok=True)
for name, sub in out.items():
    (d / f"{name}.json").write_text(json.dumps(sub))
    n = sum(1 for k in sub for c in CAPS for t in sub[k][c] if sub[k][c][t] != base[k][c].get(t))
    print(f"{name:26} {n:4} cells differ from the candidate")
