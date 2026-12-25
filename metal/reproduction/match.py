"""Select one identical donor and one identical replacement for all ten models.
No suffix or compression lengths used to choose a pair."""

from pathlib import Path
import json, sys
import numpy as np
from data_n import frames

P = 16902
V = 23098
h, z, a = map(Path, sys.argv[1:])
pool = np.load(a / "t0/plan.npz")["pool"][:, 0]
s = np.fromfile(a / "t0/share.ids", "i").reshape(V, 4, 32)[:, 2]
ids = np.memmap(a / "ids", "i", "r", shape=(V, 3, 11, 32))
rows = json.loads((h / "rows.json").read_bytes())
year, group = np.fromfile(a / "t0/meta", "i").reshape(-1, 2).T
style = []
for i, text in enumerate(frames(z / "samples")):
    if i == P:
        break
    style.append(
        np.sqrt(np.bincount(np.frombuffer(text, "u1"), minlength=256) / len(text))
    )
style = np.asarray(style)
jobs = []
hist = np.memmap(a / "hits", "u1", "r", shape=(V, 3, 32, 10))
for i, row in enumerate(rows[P:]):
    if row["repeat"] or not row["target"]:
        continue
    sets = [set(k[k >= 0]) for k in ids[i, 0, :7]]
    same = set.intersection(*sets)
    blocked = set(row["target"]) | set(s[i]) | set.union(*sets)
    for j in s[i]:
        if j < 0 or j not in same or j in row["target"]:
            continue
        others = [
            u
            for u in pool[i]
            if u not in blocked and group[j] == group[u] and abs(year[j] - year[u]) <= 2
        ]
        if not others:
            continue
        b = others[int(((style[others] - style[j]) ** 2).sum(-1).argmin())]
        slot = int(np.flatnonzero(pool[i] == j)[0])
        support = hist[i, 0, slot]
        jobs.append([i, j, b, slot, int(support[8]), int(support[9])])
        break
assert len(jobs) > 0
np.asarray(jobs, "i").tofile(a / "pairs")
print(len(jobs))
