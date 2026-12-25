"""Independent checks on input identity, masked witnesses, and baseline equivalence."""

import hashlib, json, sys
from pathlib import Path
import numpy as np
from data_n import frames

P, N = 16902, 40000
d = Path(sys.argv[1])
a = d / "multi-t1"
w = d / "multi-s1"
h = d / "multi-p1"
rows = json.loads((h / "rows.json").read_bytes())
assert len(rows) == N
sizes = []
for j, x in enumerate(frames(h / "raw")):
    assert hashlib.sha256(x).hexdigest() == rows[j]["sha"], j
    sizes.append(len(x))
assert len(sizes) == 40000 and sum(sizes) == 1954383109
np.array(sizes, "i").tofile(a / "raw.bytes")
np.array([len(v) for v in frames(h / "future")], "i").tofile(a / "future.bytes")
new = np.load(a / "t0/plan.npz")
old = np.load(w / "plan.npz")
for k in ["ranks", "pool", "refs", "trace"]:
    assert np.array_equal(new[k], old[k])
assert np.array_equal(new["ranks"][:, :, 6], new["ranks"][:, :, 7])
f = np.fromfile(a / "contracted", "u1").reshape(N, 896)[:, 512:].reshape(N, 6, 64)
pred = np.fromfile(a / "predicted", "u1").reshape(N, 2, 64, 2)
mask = np.fromfile(a / "hidden", "u1")
assert np.array_equal(f[:, 3], pred[:, 0, :, 0])
# Brute force oracle on 400 tables, with and without the hidden cell.
# Enumerate all ordered quadruples, including missing arguments.
u, v, w0, x0 = np.indices((8,) * 4).reshape(4, -1)
for i in range(0, N, 100):
    for h0 in (0, 1):
        table = f[i, 1].astype(int) - 1
        if h0:
            table[mask[i]] = -1
        c, e = table[8 * u + v], table[8 * w0 + x0]
        b, k = table[8 * u + w0], table[8 * v + x0]
        ok = (c >= 0) & (e >= 0) & (b >= 0) & (k >= 0)
        pairs = np.unique(np.stack([8 * b[ok] + k[ok], c[ok], e[ok]], 1), axis=0)
        for order in (0, 1):
            t = table[pairs[:, 1 + order] * 8 + pairs[:, 2 - order]]
            count = np.zeros((64, 8), int)
            np.add.at(count, (pairs[t >= 0, 0], t[t >= 0]), 1)
            expected = np.where(count.max(1) > 0, count.argmax(1) + 1, 0)
            assert np.array_equal(expected, pred[i, h0, :, order])
result = dict(
    papers=len(sizes),
    raw_bytes=sum(sizes),
    sha256_matches=N,
    oracle_tables=400 * 2,
    oracle_endpoints=400 * 2 * 64 * 2,
    baseline_equal=True,
)
(a / "audit.json").write_text(json.dumps(result, indent=2))
print(result)
