"""Rank with observed samples only. S6 requires strictly earlier support."""

from pathlib import Path
import sys, time
import numpy as np

P, N = 16902, 40000
V = N - P
r, w = map(Path, sys.argv[1:])
t = time.monotonic()
year, group = np.fromfile(w / "meta", "i").reshape(N, 2).T
pool = (
    np.fromfile(r / "retrieval", dtype=[("s", "f"), ("id", "i")])
    .reshape(N, 6, 32)["id"][P:, :3]
    .copy()
)
assert pool.min() >= 0 and pool.max() < P and (np.diff(np.sort(pool), axis=-1) > 0).all()
assert (group[pool[:, 1:]] != group[P:, None, None]).all()
pred = np.load(r / "pred.npz")
assert np.array_equal(pool, pred["pool"])
rank = np.zeros((V, 3, 8, 10), "i")
rank[:, :, 0] = pred["ranks"][:, :, 7]
ids = np.full((V, 3, 3, 32), -1, "i")
# position, earliest year, candidate year, number of recurrent positions
trace = np.zeros((V, 3, 32, 4), "i")
prior = -np.log2(np.arange(1, 33) * np.arange(2, 34))


def read(f, *shape, dtype="f"):
    return np.fromfile(f, dtype, count=np.prod(shape)).reshape(shape)


with open(w / "scores", "rb") as sc, open(w / "support", "rb") as sp:
    for start in range(0, V, 256):
        sl = slice(start, min(start + 256, V))
        n = sl.stop - start
        refs = pool[sl].reshape(-1, 32)
        yr = year[refs]
        rows = np.arange(len(refs))
        initial = read(sc, 2, n * 3, 32)
        v = read(sc, n * 3, 32, 128, 2)
        assert np.isfinite(v).all()
        support = read(sp, n * 3, 32, 128, dtype="u1")
        early = np.where(support, yr[:, :, None], 9999).min(1)
        recur = (early[:, None, :] < yr[:, :, None]) & (support > 0)
        scores = [
            initial[0] / 128,
            initial[1] / 128,
            v[:, :, :, 0].mean(-1),
            v[:, :, :, 1].mean(-1),
        ]
        for m, score in enumerate(scores, 1):
            ix = np.argsort(-(score + prior), kind="stable")[:, :10]
            rank[sl, :, m] = refs[rows[:, None], ix].reshape(n, 3, 10)
        ids[sl, :, 0, 0] = rank[sl, :, 4, 0]
        for m in (5, 6):
            # Eight regions, downsampled literal gain, conservative 8 B per sample.
            a = v[:, :, :, 1]
            benefit = (a if m == 5 else a * recur).reshape(len(rows), 32, 8, 16).sum(-1) * 8
            covered = np.zeros((len(rows), 8), "f")
            valid = np.ones_like(yr, bool)
            for j in range(32):
                delta = np.maximum(benefit - covered[:, None, :], 0).sum(-1)
                delta[~valid] = -np.inf
                best = delta.argmax(1)
                use = delta[rows, best] > 16
                valid[rows, best] = False
                if j < 10:
                    rank[sl, :, m, j] = refs[rows, best].reshape(n, 3)
                if not use.any() and j >= 9:
                    break
                ids[sl, :, m - 4, j] = np.where(use, refs[rows, best], -1).reshape(n, 3)
                if m == 6:
                    pos = recur[rows, best] & (a[rows, best] > 0)
                    first = np.where(pos, early, 9999).argmin(1)
                    details = np.stack(
                        [first, early[rows, first], yr[rows, best], pos.sum(1)], axis=-1
                    )
                    trace[sl, :, j] = np.where(use[:, None], details, 0).reshape(n, 3, 4)
                covered = np.maximum(covered, benefit[rows, best])
    assert not sc.read(1) and not sp.read(1)
rank[:, :, 7] = rank[:, :, 6]
assert (np.diff(np.sort(rank), axis=-1) > 0).all()
mask = ids[:, :, 2] >= 0
assert (trace[..., 1][mask] < trace[..., 2][mask]).all()
assert (trace[..., 3][mask] > 0).all()
np.savez(w / "plan.npz", pool=pool, ranks=rank, refs=ids, trace=trace)
ids[:, 0, [0, 1, 2, 0], :].copy().tofile(w / "share.ids")
out = np.full((V, 3, 7, 32), -1, "i")
out[:, :, 3:6] = ids
out[:, :, 6] = ids[:, :, 0]
out.tofile(w / "suffix.ids")
ids[:, 0, 0].tofile(w / "js_raw.ids")
ids[:, :, 0].tofile(w / "js_suffix.ids")
print("refs", (ids >= 0).sum(-1).mean(0), "seconds", time.monotonic() - t)
