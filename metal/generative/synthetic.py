"""Each group contains 32 different grammars and a degree-matched foil for each."""

import numpy as np
from collections import defaultdict
from algebra import edges, bits
from pools import w, N, P

rng = np.random.default_rng(20261226)
a = np.load(w / "law.npz")
E = np.array(edges)
bins = defaultdict(list)
for k in a["reps"]:
    es = E[bits(k).astype(bool)]
    if len(es) != 6:
        continue
    degree = tuple(sorted(np.bincount(es.ravel(), minlength=6)))
    if degree[0] > 0:
        bins[degree].append(int(k))
pairs = []
for group in bins.values():
    rng.shuffle(group)
    pairs.extend(zip(group[::2], group[1::2]))
rng.shuffle(pairs)
grammar = np.array(pairs[:16], "u4").ravel()
assert len(grammar) == 32


# Same grammar, independent draws. Render in a common or disjoint alphabet.
def stream(k, other):
    es = E[bits(k).astype(bool)]
    labels = rng.permutation(6) + 144 if other else np.arange(6) + 65
    x = es[rng.integers(0, 6, size=(8, 341))]
    noise = rng.random((8, 341)) < 0.15
    x[noise] = E[rng.integers(0, 20, noise.sum())]
    x = rng.permuted(x, axis=-1)
    return (
        np.column_stack((labels[x].reshape(8, -1), np.full(8, labels[0])))
        .astype("u1")
        .tobytes()
    )


truth = np.tile(grammar, 8)
h = len(truth)
with open(w / "synthetic", "wb") as f:
    for i, k in enumerate(np.tile(truth, 2)):
        doc = stream(k, i >= h + h // 2)
        f.write(len(doc).to_bytes(4, "little"))
        f.write(doc)
sp = np.array([rng.permutation(32) + 32 * (i // 32) for i in range(h)], "i")
np.savez(w / "synthetic.npz", pool=sp, truth=truth)
pool = np.load(w / "pools.npy")
p = pool.reshape(-1)
pairs = np.stack([np.repeat(np.arange(P, N), 64), p], 1)
s = np.stack([N + h + np.repeat(np.arange(h), 32), N + sp.ravel()], 1)
np.vstack([pairs, s]).astype("u4").tofile(w / "edges")
print("paper/synthetic pairs", len(pairs), len(s))
