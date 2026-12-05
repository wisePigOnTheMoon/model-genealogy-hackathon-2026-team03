"""Compare shadow update directions with real students' weight updates.

    python probes/shadow_direction_matrix.py

Same 8 attention tensors and scaling as delta_matrix.py. Students: update =
student minus base. Shadows: update = B @ A of the trained adapter. Writes
results/plots/shadow_direction_matrix.json with the full cosine and inner-product
matrices (students then shadows), plus a students x shadows table computed after
removing the students' family mean and the shadows' mean.
"""

import json
from pathlib import Path

import torch

import delta_matrix_lib as L

ROOT = Path(__file__).parent.parent
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
ARCH, BASE = "gemma4_unified_text", "1332faaf"

ids, sidx, bidx, tensors = L.setup(ARCH, BASE)
factors = {t: torch.load(ROOT / f"probes/results/shadow/{t}_factors.pt") for t in TEACHERS}
names = ids + [f"shadow:{t}" for t in TEACHERS]
n = len(names)
gram = torch.zeros(n, n, dtype=torch.float64)
for t in tensors:
    b = L.get(bidx, t)
    rows = [L.get(sidx[i], t) - b for i in ids]
    key = t.split("model.")[-1].removesuffix(".weight")
    for teacher in TEACHERS:
        f = factors[teacher]
        rows.append((f[key + ".b"].float() @ f[key + ".a"].float()).flatten())
    D = torch.stack(rows) / b.norm()
    gram += (D @ D.T).double()
    del D, rows
gram /= len(tensors)
norm = gram.diag().sqrt()
cosine = gram / (norm[:, None] * norm[None, :])

# Residual view: students minus their family mean, shadows minus the shadow mean.
ns = len(ids)
fam = [0 if cosine[0, i] > 0.9 else 1 for i in range(ns)]
H = torch.eye(n, dtype=torch.float64)
for f in (0, 1):
    m = [i for i in range(ns) if fam[i] == f]
    for i in m:
        H[i, m] -= 1.0 / len(m)
sh = list(range(ns, n))
for i in sh:
    H[i, sh] -= 1.0 / len(sh)
R = H @ gram @ H.T
rn = R.diag().sqrt()
Rc = R / (rn[:, None] * rn[None, :])

out = {"names": names, "family": fam, "cosine": cosine.tolist(), "gram": gram.tolist(),
       "residual_cosine": Rc.tolist(), "rel_norm": norm.tolist(), "keys": {i: L.key(i) for i in ids}}
(ROOT / "results/plots/shadow_direction_matrix.json").write_text(json.dumps(out))

print("relative update size: students", [round(float(x), 4) for x in norm[:3]], "... shadows", [round(float(x), 5) for x in norm[ns:]])
print("\nraw cosine x1000, students (rows) vs shadows (columns)")
print(" " * 12 + " ".join(f"{t[:6]:>7}" for t in TEACHERS))
for i, sid in enumerate(ids):
    print(f"{'AB'[fam[i]]} {sid:10}" + " ".join(f"{float(cosine[i, j]) * 1000:7.1f}" for j in sh))
print("\nresidual cosine x1000 (student minus family mean vs shadow minus shadow mean)")
for i, sid in enumerate(ids):
    k = L.key(sid)
    true = {t for c in k for t in k[c]} if k else set()
    print(f"{'AB'[fam[i]]} {sid:10}" + " ".join(f"{float(Rc[i, j]) * 1000:6.1f}{'*' if TEACHERS[j - ns] in true else ' '}" for j in sh))
print("\nshadow vs shadow cosine x100")
for a, j in enumerate(sh):
    print(f"{TEACHERS[a]:10}" + " ".join(f"{float(cosine[j, k]) * 100:6.1f}" for k in sh))
