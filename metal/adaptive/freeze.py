"""Check the frozen corpus and freeze strictly earlier historical links."""

import sys, hashlib, csv, json
from pathlib import Path
import numpy as np
from data_n import frames
from baselines import P

h, z, y = map(Path, sys.argv[1:])
rows = json.loads((h / "rows.json").read_bytes())
manifest = Path(__file__).resolve().parents[1] / "portability/results/manifest.tsv"
with manifest.open() as f:
    for i, (item, raw, rec) in enumerate(
        zip(rows, frames(h / "raw"), csv.DictReader(f, delimiter="\t"))
    ):
        assert (
            item["uid"] == rec["uid"]
            and item["sha"] == rec["sha256"] == hashlib.sha256(raw).hexdigest()
        )
        assert (item["year"] <= 2017) == (i < P)
assert i == 39999
np.array([[r["year"], r["g"]] for r in rows], dtype="i").tofile(y / "meta")
edges = [
    [i, j]
    for i, r in enumerate(rows[:P])
    for j in r["target"]
    if j < P and rows[j]["year"] < r["year"]
]
np.array(edges, dtype="i").tofile(y / "earlier")
print(
    "verified",
    i + 1,
    "history",
    P,
    "chronological citations",
    len(edges),
    "papers",
    len(set(i for i, j in edges)),
)
a = np.load(z / "base.npy")[:, :, 3]
b = np.fromfile(z / "top", "i").reshape(-1, 3, 6, 10)[:, :, 0]
np.stack([a, b], 2).tofile(y / "baseline")
