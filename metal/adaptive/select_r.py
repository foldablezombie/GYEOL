"""Score without opening evaluation citations, raw paper text or future bytes."""

import sys, time, json
from pathlib import Path
import numpy as np

P, N = 16902, 40000
z, y = map(Path, sys.argv[1:3])
meta = np.fromfile(y / "meta", "i").reshape(N, 2)
year, group = meta.T
links = np.fromfile(y / "earlier", "i").reshape(-1, 2)
assert (links < P).all() and (year[links[:, 0]] > year[links[:, 1]]).all()
hits = np.fromfile(y / "retrieval", dtype=[("score", "f"), ("idx", "i")]).reshape(N, 6, 32)
ids = hits["idx"]
rank = np.arange(1, 33)
prior = 1.0 / (rank * (rank + 1))
prior /= prior.sum()


# Condition the ID of a uniformly drawn earlier citation on retrieval rank
# and prior indegree. Count all misses as outside, with half-count smoothing.
def train(skip):
    col = skip + 1
    adj = [set() for _ in range(P)]
    for u, v in links:
        if group[u] != skip and group[v] != skip:
            adj[u].add(v)
    count = np.zeros(P, int)
    total = np.zeros((32, 5))
    good = np.zeros_like(total)
    mass = 0
    num = 0
    band = lambda c: np.minimum(np.floor(np.log2(1 + c)).astype(int), 4)
    for yr in np.unique(year[:P]):
        rows = np.where(year[:P] == yr)[0]
        for i in rows:
            if not adj[i]:
                continue
            refs = ids[i, col]
            if len(set(refs)) < 32:
                continue
            assert np.all(year[refs] < yr) and not np.any(group[refs] == skip)
            match = np.isin(refs, list(adj[i])) / len(adj[i])
            ix = (rank - 1, band(count[refs]))
            total[ix] += 1
            good[ix] += match
            num += 1
            mass += match.sum()
        for i in rows:
            for j in adj[i]:
                count[j] += 1
    # smooth the split of each rank's probability by historical popularity
    freq = (good.sum(1) + 0.5) / (num + 16.5)
    propensity = (good + 0.5) / (total + 1)
    marginal = (good.sum(1) + 0.5) / (total.sum(1) + 1)
    scale = freq[:, None] * propensity / marginal[:, None]
    return scale, band(count), float((mass + 0.5) / (num + 1)), int(num)


t0 = time.perf_counter()
trained = [train(k) for k in range(-1, 5)]
print("train", [(x[2], x[3]) for x in trained], flush=True)
if "train" in sys.argv:
    sys.exit(0)
pool = ids[P:, :3]
for s in range(3):
    assert (np.diff(np.sort(pool[:, s]), axis=1) > 0).all() and pool[:, s].max() < P
    if s:
        assert (group[pool[:, s]] != group[P:, None]).all()
V = N - P
probs = np.zeros((V, 3, 2, 32), "f")
outside = np.zeros((V, 3, 2), "f")
data = np.memmap(y / "scores", "f", mode="r", shape=(V, 3, 52, 33))
old = np.fromfile(z / "candidates", "i").reshape(V, 3, 20)
ranks = np.zeros((V, 3, 8, 10), "i")
ranks[:, :, :2] = np.fromfile(y / "baseline", "i").reshape(V, 3, 2, 10)
chosen = np.full((V, 3, 5, 32), -1, "i")


def pick(a, ix):
    return np.take_along_axis(a, ix, axis=1)


def regions(values):
    # Conservative two-fold gain: avoid maximizing noise on single samples.
    parts = values.reshape(*values.shape[:-1], 8, 2, 2).sum(-2)
    return 2 * parts.min(-1) - 3


def greedy(reward, valid, first=None):
    # A retained region costs three bits for its position, each donor costs 16.
    n, M, _ = reward.shape
    rows = np.arange(n)
    active = np.zeros((n, 8), "f")
    available = valid.copy()
    seq = np.full((n, min(M, 32)), -1, "i")
    keep = np.zeros_like(seq, bool)
    for j in range(seq.shape[1]):
        diff = np.maximum(reward - active[:, None, :], 0).sum(-1)
        diff[~available] = -np.inf
        ix = first if j == 0 and first is not None else diff.argmax(1)
        gain = diff[rows, ix]
        keep[:, j] = gain > 16
        seq[:, j] = ix
        available[rows, ix] = False
        active = np.maximum(active, reward[rows, ix])
        if j >= 9 and not keep[:, j].any():
            break
    return seq, keep


replay = np.memmap(y / "cohort", "f", mode="r", shape=(V, 3, 32, 33))
for s in range(3):
    for start in range(0, V, 512):
        sl = slice(start, min(V, start + 512))
        docs = np.arange(P + start, P + sl.stop)
        vals = data[sl, s]
        ref = old[sl, s]
        vx = ref >= 0
        k = np.argsort(-np.where(vx, vals[:, :20, 0], -np.inf), kind="stable")[:, :10]
        ranks[sl, s, 2] = pick(ref, k)
        gains = vals[:, :20, 1:]
        benefits = regions(gains)
        single = np.where(vx, np.maximum(benefits, 0).sum(-1), -np.inf)
        # Break equal benefits by predictive log likelihood, then by ID.
        k = np.lexsort((ref, -gains.sum(-1), -single))[:, :10]
        ranks[sl, s, 3] = pick(ref, k)
        seq, keep = greedy(benefits, vx, k[:, 0])
        ranks[sl, s, 4] = pick(ref, seq[:, :10])
        chosen[sl, s, 0, 0] = ranks[sl, s, 2, 0]
        chosen[sl, s, 1, 0] = ranks[sl, s, 3, 0]
        chosen[sl, s, 2, :20] = np.where(keep, pick(ref, seq), -1)
        new = pool[sl, s]
        local = vals[:, 20:, 1:]
        # Geometric mean likelihood ratio per eight-byte segment.
        for arm in (0, 1, 2):
            local = replay[sl, s, :, 1:] if arm == 2 else vals[:, 20:, 1:]
            if arm == 2:
                assert np.array_equal(local, vals[:, 20:, 1:])
            evidence = np.exp2(local.mean(-1, dtype=float) / 4)
            weight = np.broadcast_to(prior, new.shape).copy()
            cover = np.full(len(new), 0.5)
            if arm:
                folds = group[docs] + 1 if s == 2 else np.zeros(len(new), int)
                for fold in np.unique(folds):
                    sel = folds == fold
                    scale, band, rate, _ = trained[fold]
                    weight[sel] = scale[rank - 1, band[new[sel]]]
                    cover[sel] = rate
            post = evidence * weight / weight.sum(1)[:, None]
            norm = post.sum(1) + (1 - cover) / cover
            if arm < 2:
                probs[sl, s, arm] = post / norm[:, None]
                outside[sl, s, arm] = ((1 - cover) / cover) / norm
            else:
                assert np.array_equal(probs[sl, s, 1], (post / norm[:, None]).astype("f"))
            order = np.argsort(-post, kind="stable")
            ranks[sl, s, 5 + arm] = pick(new, order[:, :10])
            # Visit candidates in descending posterior order, accept only new evidence.
            covered = np.zeros((len(new), 8), "f")
            for j, idx in enumerate(order.T):
                r = regions(local[np.arange(len(idx)), idx])
                use = np.maximum(r - covered, 0).sum(1) > 16
                slot = np.where(use, new[np.arange(len(idx)), idx], -1)
                if arm == 2:
                    assert np.array_equal(slot, chosen[sl, s, 4, j])
                else:
                    chosen[sl, s, 3 + arm, j] = slot
                covered[use] = np.maximum(covered[use], r[use])
assert np.array_equal(ranks[:, :, 7], ranks[:, :, 6])
assert np.all((ranks[:, :, 2:] >= 0) & (ranks[:, :, 2:] < P))
assert (np.diff(np.sort(ranks[:, :, 2:], axis=-1), axis=-1) > 0).all()
assert np.allclose(probs.sum(3) + outside, 1)
np.savez(y / "pred.npz", ranks=ranks, probs=probs, outside=outside, pool=pool, chosen=chosen)
chosen.tofile(y / "choices")
print(
    "mean k",
    np.mean((chosen >= 0).sum(-1), axis=0),
    "seconds",
    time.perf_counter() - t0,
    flush=True,
)
