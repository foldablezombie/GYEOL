"""Post-hoc counterfactual. Freeze all choices before reading held-out bytes."""

import numpy as np, sys, json
from pathlib import Path
from data_n import frames

P = 16902
h, z, w = map(Path, sys.argv[1:])
rows = json.loads((h / "rows.json").read_bytes())
d = np.load(w / "plan.npz")
pool = d["pool"][:, 0]
ids = d["refs"][:, 0, 2]
traces = d["trace"][:, 0]
year, group = np.fromfile(w / "meta", "i").reshape(-1, 2).T
style = []
for i, x in enumerate(frames(z / "samples")):
    if i >= P:
        break
    style.append(np.sqrt(np.bincount(np.frombuffer(x, "u1"), minlength=256) / len(x)))
style = np.asarray(style)
cases = []
# For each query use the first eligible S6 donor. Replace it in place.
for i, row in enumerate(rows[P:]):
    if row["repeat"] or not row["target"]:
        continue
    known = set(row["target"])
    keep = [int(j) for j in ids[i] if j >= 0]
    left = np.array([j for j in pool[i] if j not in known and j not in keep], int)
    for at, j in enumerate(keep):
        if j in known:
            continue
        alt = left[(group[left] == group[j]) & (abs(year[left] - year[j]) <= 2)]
        if not len(alt):
            continue
        dist = ((style[alt] - style[j]) ** 2).sum(1)
        other = int(alt[dist.argmin()])
        cases.append([i, at, j, other, *traces[i, at]])
        break
np.asarray(cases, "i").tofile(w / "pairs")
print("matched", len(cases))
