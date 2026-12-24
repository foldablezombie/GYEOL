"""Binary prefix partitions of directed source/target word tensors."""

import sys
from pathlib import Path
import numpy as np
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "relative"))
from law import states


class Memory:
    def __init__(self, Z, rows, arcs):
        self.words = np.stack([states(Z, row) for row in rows]).astype("u1")
        self.orders = np.array(list(map(len, rows)))
        self.count = np.zeros((len(rows), 16, 16), np.int64)
        assert self.orders.max() <= 4
        self.observe(arcs)

    def observe(self, arcs):
        a, b = arcs.T
        for i, x in enumerate(self.words):
            self.count[i] += np.bincount(16 * x[a] + x[b], minlength=256).reshape(16, 16)

    def partition(self, mode="mdl"):
        # Column bits are source features, low bit first. Each possible internal
        # node consumes one stop/split bit; terminal depth has no decision.
        parts = np.zeros((len(self.words), 16), int)
        for d in np.unique(self.orders):
            idx = np.where(self.orders == d)[0]
            m = 2**d
            cells = self.count[idx, :m, :m]
            for depth in range(d, -1, -1):
                n = 2**depth
                a = 0.5 * m / n
                counts = cells.reshape(len(idx), -1, n, m).sum(1)
                loss = (
                    gammaln(counts.sum(2) + a * m)
                    - gammaln(a * m)
                    - (gammaln(counts + a) - gammaln(a)).sum(2)
                ) / np.log(2)
                if depth == d:
                    cost = loss
                    labels = np.tile(np.arange(m) + m, (len(idx), 1))
                    continue
                branch = cost[:, :n] + cost[:, n:]
                split = branch < loss
                if mode in ("coarse", "full"):
                    split[:] = depth == 0 or mode == "full"
                cost = 1 + np.where(split, branch, loss)
                prefix = np.arange(m) % n
                labels = np.where(split[:, prefix], labels, n + prefix)
            parts[idx, :m] = labels
        return parts

    def table(self, parts):
        # The same half-count per complete cell at all resolutions makes
        # each parent's law the mass-weighted mean of its children.
        cells = []
        offsets = np.zeros_like(parts)
        sizes = []
        decisions = 0
        for i, d in enumerate(self.orders):
            m = 2**d
            labels = parts[i, :m]
            leaves, inverse = np.unique(labels, return_inverse=True)
            leaf = np.eye(len(leaves))[inverse.reshape(-1)].T
            obs = self.count[i, :m, :m] + 0.5
            num = np.einsum("ij,jk->ik", leaf, obs)
            den = num.sum(1)
            root = obs.sum(0)
            offsets[i, :m] = sum(sizes) + m * inverse.reshape(-1)
            sizes.append(num.size)
            buf = np.broadcast_arrays(num, den[:, None], root[None, :], root.sum())
            cells.append(np.stack(buf, -1).reshape(-1, 4))
            decisions += len(leaves) - 1 + int((leaves < m).sum())
            assert np.allclose(np.einsum("i,ij->j", den, num / den[:, None]), root)
        return (
            np.vstack(cells),
            offsets,
            dict(
                leaves=sum(int(len(np.unique(p[p > 0]))) for p in parts),
                tree_bits=decisions,
                entries=sum(sizes),
            ),
        )


def profile(mem, parts, eligible):
    cells, offsets, info = mem.table(parts)
    x = []
    for i, d in enumerate(mem.orders):
        j = offsets[i, mem.words[i, eligible]][:, None] + np.arange(2**d)
        x.append(np.sqrt(cells[j, 0] / cells[j, 1]))
    x = np.hstack(x)
    x -= x.mean(0)
    cov = np.einsum("ni,nj->ij", x, x)
    e = np.linalg.eigvalsh(cov)
    return dict(
        info,
        axes=len(e),
        rank=int((e > 1e-12 * e[-1]).sum()),
        effective=float(e.sum() ** 2 / np.square(e).sum()) if e[-1] > 0 else 0.0,
        orders={str(d): int((mem.orders == d).sum()) for d in np.unique(mem.orders)},
    )


def predict(base, words, indices, cells):
    # Independent double precision reference. Each axis predicts a complete
    # target word. Lift its conditional/marginal ratio to eligible papers.
    ratio = (cells[:, 0] / cells[:, 1]) / (cells[:, 2] / cells[:, 3])
    y = np.zeros_like(base, dtype=float)
    for i, w in enumerate(words):
        y += ratio[indices[:, i, None] + w]
    y *= base
    assert np.all(y.sum(1) > 0)
    return y / y.sum(1, keepdims=True)
