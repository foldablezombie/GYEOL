"""Lock the references before reading any test suffix or citation labels."""

from pathlib import Path
import sys, time, json
import numpy as np

P, N = 16902, 40000
V = N - P
A = Path(sys.argv[1])
s = A / "t0"
# Each channel competes for a single slot in the coverage vector.
# 8/9 strictly earlier supports for law and defect respectively. 7 is the shuffled control.
arms = {
    "T1": [0],
    "T2": [0, 1],
    "T3": [0, 1, 2],
    "T4": [0, 1, 2, 3, 4],
    "T5": [0, 1, 2, 3, 4, 5],
    "T6": [0, 1, 2, 3, 4, 8, 9],
    "T7": [0, 1, 2, 3, 4, 8, 9],
    "L": [0, 1, 5],
    "D": [0, 1, 2, 3, 4, 5, 6],
    "Y": [0, 1, 2, 3, 4, 8],
    "Shuffle": [0, 1, 7],
}
(A / "arms.json").write_text(json.dumps(arms))
M = len(arms)
plan = np.load(s / "plan.npz")
pool = plan["pool"]
year = np.fromfile(s / "meta", "i").reshape(N, 2)[:, 0]
f = np.fromfile(A / "contracted", "u1").reshape(N, 896)


# Calibrate accidental agreements from disjoint halves of historical documents.
def null():
    a, b = np.split(f[:P], 2)
    bits = []
    for x, y in [(a, b), (b, a)]:
        g = x[:, :512].copy().view("u4").reshape(-1, 2, 64)
        h = y[:, :512].copy().view("u4").reshape(-1, 2, 64)
        l = x[:, 512:].reshape(-1, 6, 64)
        r = y[:, 512:].reshape(-1, 6, 64)
        o = l[:, 1]
        rev = o.reshape(-1, 8, 8).transpose(0, 2, 1).reshape(-1, 64)
        d = r[:, 4]
        val = np.take_along_axis(o, ((rev.astype(int) - 1) * 8 + d - 1).clip(0), axis=1)
        delta = (rev > 0) & (d > 0) & (rev != o) & (val == o) & (o > 0)
        bits.append(
            np.concatenate(
                [
                    ((g > 0) & (g == h)).sum((0, 2)),
                    ((l[:, :3] > 0) & (l[:, :3] == r[:, :3])).sum((0, 2)),
                    [
                        ((o > 0) & (o == r[:, 3])).sum(),
                        delta.sum(),
                        ((o > 0) & (o == r[:, 5])).sum(),
                    ],
                ]
            )
        )
    return (np.sum(bits, 0) + 1) / (64 * P + 2)


p = null()
p = np.r_[p, p[5:7]]


def table():
    x = np.arange(65)[:, None] / 64
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(x > 0, x * np.log2(x / p), 0) + np.where(
            x < 1, (1 - x) * np.log2((1 - x) / (1 - p)), 0
        )
    return np.where(x > p, 64 * u, 0).astype("f")


lookup = table()
(A / "null.json").write_text(json.dumps(p.tolist()))
dtype = np.dtype([("score", "u1", (8,)), ("proof", "u1", (2, 8))])
files = [
    np.memmap(A / (name + ".pairs"), dtype, "r", shape=(V, 3, 32))
    for name in ["T6", "T7"]
]


def augmented(batch, yr):
    result = np.empty((len(yr), 32, 10), "u1")
    result[:, :, :8] = batch["score"]
    for k in range(2):
        match = np.unpackbits(batch["proof"][:, :, k], axis=-1, bitorder="little")
        early = np.where(match, yr[:, :, None], 9999).min(1)
        result[:, :, 8 + k] = (match & (early[:, None, :] < yr[:, :, None])).sum(2)
        assert np.array_equal(match.sum(2), result[:, :, 5 + k])
    return result


def greedy(g, refs):
    n = len(g)
    rows = np.arange(n)
    ranks = np.empty((n, 10), "i")
    ids = np.full((n, 32), -1, "i")
    covered = np.zeros((n, g.shape[-1]), "f")
    valid = np.ones((n, 32), bool)
    for j in range(32):
        delta = np.maximum(g - covered[:, None, :], 0).sum(-1)
        delta[~valid] = -np.inf
        best = delta.argmax(1)
        use = delta[rows, best] > 16
        valid[rows, best] = False
        if j < 10:
            ranks[:, j] = refs[rows, best]
        if not use.any() and j >= 9:
            break
        ids[:, j] = np.where(use, refs[rows, best], -1)
        covered = np.maximum(covered, g[rows, best])
    return ranks, ids


def read(f, *shape, dtype="f"):
    return np.fromfile(f, dtype, count=np.prod(shape)).reshape(shape)


costs = np.zeros(M)
started = time.monotonic()
with open(s / "scores", "rb") as sc, open(s / "support", "rb") as sp, open(
    A / "ids", "wb"
) as of, open(A / "rank", "wb") as rf, open(A / "hits", "wb") as hf:
    for start in range(0, V, 256):
        sl = slice(start, min(start + 256, V))
        n = sl.stop - start
        refs = pool[sl].reshape(-1, 32)
        yr = year[refs]
        sc.seek(2 * n * 3 * 32 * 4, 1)
        val = read(sc, n * 3, 32, 128, 2)[:, :, :, 1]
        sup = read(sp, n * 3, 32, 128, dtype="u1")
        early = np.where(sup, yr[:, :, None], 9999).min(1)
        recur = (early[:, None, :] < yr[:, :, None]) & (sup > 0)
        base = (val * recur).reshape(n * 3, 32, 8, 16).sum(-1) * 8
        after = augmented(files[0][sl].reshape(-1, 32), yr)
        assert np.array_equal(after, augmented(files[1][sl].reshape(-1, 32), yr))
        after.tofile(hf)
        bonus = lookup[after, np.arange(10)]
        ranks, choices = [], []
        for k, (model, columns) in enumerate(arms.items()):
            t = time.monotonic()
            gain = np.concatenate([base, bonus[:, :, columns]], -1)
            r, ids = greedy(gain, refs)
            ranks.append(r)
            choices.append(ids)
            costs[k] += time.monotonic() - t
        assert np.array_equal(ranks[5], ranks[6]) and np.array_equal(
            choices[5], choices[6]
        )
        np.stack(ranks, 1).tofile(rf)
        np.stack(choices, 1).tofile(of)
        if start % 4096 == 0:
            print(start, time.monotonic() - started, flush=True)
    assert not sc.read(1) and not sp.read(1)
(A / "select.json").write_text(
    json.dumps(
        dict(wall_s=time.monotonic() - started, greedy_s=dict(zip(arms, costs))),
        indent=2,
    )
)
