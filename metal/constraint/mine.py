"""Unordered binary text constraints. No hidden citation targets enter this module."""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse
from collections import Counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "relational"))
from structure import context, inner, prior, PARTS, Rules, ladder, project, save

WIDTHS = (128, 512, 2048)
CAPS = (2, 3, 4, 5)


def read(path):
    return json.loads(path.read_text())


def states(Z, axes):
    v = Z[:, axes[0]].copy()
    for j, i in enumerate(axes[1:], 1):
        v |= Z[:, i] << j
    return v


def tables(hist, order):
    # For a missing binary word, deleting axis j admits a completion iff its flip occurs.
    w = np.arange(2**order)
    others = hist[w[:, None] ^ (1 << np.arange(order))]
    holes = (hist == 0) & np.all(others > 0, axis=1)
    parity = np.array([bin(i).count("1") % 2 for i in w])
    c = int(hist[parity == 1].sum() > hist.sum() / 2)
    error = parity != c
    # Leave each axis out. Conditional mode of this axis, breaking ties by parity.
    wrong = (hist[:, None] < others) | ((hist[:, None] == others) & error[:, None])
    return (
        holes,
        error,
        wrong.any(1),
        bool(np.all(hist[:, None] + others > 0) and np.array_equal(hist == 0, error)),
    )


def candidates(X, ok):
    df = np.asarray(X[ok].getnnz(axis=0))
    pool = np.flatnonzero((df >= 32) & (df * 10 <= 9 * ok.sum()))
    ids = pool[np.linspace(0, len(pool) - 1, min(len(pool), 2048), dtype=int)]
    Z = (X[:, ids] > 0).toarray().astype("u1", order="F")
    A = sparse.csr_matrix(Z[ok], dtype=np.float64)
    D = (A.T @ A).toarray()
    den = np.sqrt(np.diag(D))
    D /= np.outer(den, den)
    np.fill_diagonal(D, -1)
    around = np.argsort(-D, axis=1, kind="stable")[:, :4]
    pool = {k: set() for k in CAPS}
    for j, near in enumerate(around.tolist()):
        for other in near:
            pool[2].add(tuple(sorted((j, other))))
        for k in CAPS[1:]:
            pool[k].add(tuple(sorted([j] + near[: k - 1])))
    laws = {}
    stats = {}
    train = np.asfortranarray(Z[ok])
    for k in CAPS:
        active = []
        exact = minimal = 0
        for axes in sorted(pool[k]):
            f = np.bincount(states(train, axes), minlength=2**k)
            holes, err, _, line = tables(f, k)
            exact += int(line)
            minimal += int(holes.any())
            # Pair comparator also admits ordinary frequent pairs. Higher orders need a witness.
            if k > 2 and not holes.any():
                continue
            if not f[-1]:
                continue
            active.append((not holes.any(), -int(f[-1]), axes))
        laws[k] = [v[2] for v in sorted(active)]
        stats[k] = dict(examined=len(pool[k]), minimal=minimal, exact=exact, usable=len(active))
    return ids, Z, laws, stats


def select(laws, cap, d):
    # Round robin across arities, stratified by empirical witness and joint support.
    ranked = sorted((pos, k, axes) for k in range(2, cap + 1) for pos, axes in enumerate(laws[k]))
    assert len(ranked) >= d
    return [row[-1] for row in ranked[:d]]


def rank(rows):
    piv = {}
    for axes in rows:
        b = sum(1 << int(i) for i in axes)
        while b:
            p = b.bit_length() - 1
            if p not in piv:
                piv[p] = b
                break
            b ^= piv[p]
    return len(piv)


def encode(Z, ok, rows):
    # Context, XOR and coincidence have the same number of feature columns.
    features = np.empty((3, len(rows), len(Z)), dtype="u1")
    holes = np.zeros(len(Z), np.int32)
    exact = minimal = 0
    for j, axes in enumerate(rows):
        w = states(Z, axes)
        k = len(axes)
        f = np.bincount(w[ok], minlength=2**k)
        miss, err, cond, line = tables(f, k)
        holes += miss[w]
        exact += int(line)
        minimal += int(miss.any())
        features[:, j] = [w == 2**k - 1, err[w], cond[w]]
    out = [sparse.csr_matrix(v.T) for v in features]
    stats = dict(
        orders=dict(Counter(map(len, rows))),
        axes=len(set(i for row in rows for i in row)),
        rank=rank(rows),
        exact=exact,
        minimal=minimal,
    )
    for name, mask in [("fit", ok), ("new", ~ok)]:
        if mask.any():
            stats[name] = dict(
                docs=int(mask.sum()),
                holes=int(holes[mask].sum()),
                xor=int(features[1, :, mask].sum()),
                context=int(features[2, :, mask].sum()),
                cells=int(mask.sum() * len(rows)),
            )
    return out, stats


def setup(g, X, out):
    d = read(out / "split.json")["selected"]
    pi = next(pi for width, pi in ladder(X, g) if width == d)
    return project(X, pi).tocsr(), candidates(X, g.eligible)


def extend(base, extra):
    return Rules(sparse.hstack((base, extra), format="csr"))


def train(t, r, part):
    start = time.perf_counter()
    out = r / part
    g, h, dim, a, X = context(t, part)
    base, (ids, Z, laws, stats) = setup(g, X, out)
    print(part, stats, flush=True)
    train, q, ix, val, x = inner(g, h, dim, 0, out)
    B = prior(train, q, "C" + str(h), h, x)
    records = []
    for cap in CAPS:
        rows = select(laws, cap, max(WIDTHS))
        f, _ = encode(Z, g.eligible, rows)
        for size in WIDTHS:
            p, dev = extend(base, f[0][:, :size]).gpu(r, B, q, 1)
            cost = float(-np.log2(p[ix, val[:, 1]]).sum())
            records.append(dict(cap=cap, size=size, bits=cost, **dev))
    # Equal-length descriptors for all (cap,size) choices. Also report the unrestricted winner.
    winner = min(records, key=lambda x: x["bits"])
    mixed = min((x for x in records if x["cap"] > 2), key=lambda x: x["bits"])
    print(part, winner, mixed, flush=True)
    save(
        out / "laws.json",
        dict(
            base=base.shape[1],
            pool=len(ids),
            candidates=stats,
            search=records,
            winner=winner,
            mixed=mixed,
            seconds=time.perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    t, r = map(Path, sys.argv[1:3])
    for part in sys.argv[3:] or PARTS:
        train(t, r, part)
