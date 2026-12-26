"""Exact finite quotient. No empirical thresholds or observed citation labels."""

import json, time
from itertools import combinations, permutations
import numpy as np
from terms import compile_terms
from pools import w

edges = list(combinations(range(6), 3))
index = {e: i for i, e in enumerate(edges)}


def bits(x):
    return (x[..., None] >> np.arange(20, dtype=np.uint32)) & 1


def build():
    start = time.perf_counter()
    law = compile_terms(edges)
    coef = {}
    for edge, row in law.items():
        for xs, weight in row.items():
            mask = sum(1 << index[x] for x in set(xs))
            assert not mask & (1 << index[edge])
            coef.setdefault(mask, np.zeros(20, "i"))[index[edge]] += weight
    masks = np.array(list(coef), "u4")
    C = np.array(list(coef.values()))
    assert C.sum(axis=0).max() <= 2048
    np.savez(w / "weights.npz", inputs=bits(masks), out=C)
    # Subset OR transform computes D for every support, including the empty one.
    D = np.zeros(1 << 20, "u4")
    D[masks] = (C > 0) @ (1 << np.arange(20))
    for j in range(20):
        s = D.reshape(-1, 2, 1 << j)
        s[:, 1] |= s[:, 0]
    periodic = np.arange(len(D), dtype="u4")
    for t in range(1, 1000):
        periodic = D[periodic]
        if np.array_equal(periodic[periodic], periodic):
            break
    else:
        raise RuntimeError("no projector found")
    assert np.array_equal(D[periodic], periodic[D])
    # Each column is a complete relabeling of the six roles.
    maps = np.array(
        [
            [index[tuple(sorted(p[i] for i in e))] for e in edges]
            for p in permutations(range(6))
        ],
        dtype="u4",
    )
    lo, hi = [
        bits(np.arange(1024, dtype="u4"))[:, :10] @ (1 << x.T).astype("u4")
        for x in np.split(maps, 2, axis=1)
    ]

    def orbit(k):
        return lo[k & 1023] | hi[k >> 10]

    classes = np.full(len(D), -1, "i")
    reps = []
    for k in range(len(D)):
        if classes[k] >= 0:
            continue
        o = orbit(k)
        assert np.array_equal(D[o], orbit(D[k]))
        assert np.array_equal(periodic[o], orbit(periodic[k]))
        classes[o] = len(reps)
        reps.append(k)
    reps = np.array(reps, "u4")
    assert (classes >= 0).all()
    np.savez(w / "law.npz", D=D, periodic=periodic, classes=classes, reps=reps)
    info = dict(
        monomials=sum(map(len, law.values())),
        products=len(C),
        states=len(D),
        orbits=len(reps),
        step=t,
        images=int(np.unique(D).size),
        recurrent=int(np.unique(periodic).size),
        fixed=int(np.sum(D == np.arange(len(D)))),
        build_s=time.perf_counter() - start,
    )
    print(info)
    (w / "law.json").write_text(json.dumps(info))


if __name__ == "__main__":
    build()
