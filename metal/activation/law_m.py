"""Prequential component forecasts. No outer targets are read during calibration."""

from pathlib import Path
import sys
import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "refinement"))
from state import Memory

sys.path.append(str(HERE.parent))
from refinement.experiment import carrier, metal, schedule, restore
from law import dataset, rank_cpu, base_law, table, Field, read, save, folds, evidence, Data, period
from reference import queries, checked, I, metrics, cdf, unpack
from codec import LOW, NORM

KEYS = ("mixed128", "pair128", "mixed64", "pair64")
PARTS = ("strict/time", "time", "random")


def field_for(z, rows, clock):
    field = Field(z, rows["mixed128"], clock)
    return {"flat": (field, table(field, np.ones(field.axes)))}


def baseline(g, h, f, bank, q, gamma):
    B = f.cpu(base_law(g, h, q), q)
    R = rank_cpu(*bank["flat"], q, B, 0)
    return B * (1 + gamma * R), B, R


class Blocks:
    """A branch is a normalized law on paper IDs, not just a pattern frequency."""

    def __init__(self, mem, q, base):
        self.mem = mem
        self.base = base
        self.words = mem.words
        self.k = len(self.words)
        self.cells = np.zeros((len(q), 2 * self.k, 16, 4))
        self.cells[..., 1:] = 1.0
        self.omega = []
        for a, d in enumerate(mem.orders):
            m = 2**d
            x = self.words[a]
            T = mem.count[a, :m, :m]
            merged = T.reshape(-1, 2, m).sum(0)
            pool = merged[np.arange(m) % 2]
            self.omega.append(
                bool((T * pool.sum(1, keepdims=True) != pool * T.sum(1, keepdims=True)).any())
            )
            for k, obs in enumerate([merged + m / 4, T + 0.5]):
                num = obs[x[q] % len(obs)]
                root = obs.sum(0)
                self.cells[:, a + k * self.k, :m] = np.stack(
                    np.broadcast_arrays(num, num.sum(1, keepdims=True), root[None, :], root.sum()),
                    axis=2,
                )
        counts, total, root, n = self.cells.transpose(3, 0, 1, 2)
        ratios = (counts / total) / (root / n)
        masses = np.empty((len(q), self.k, 16))
        for a, x in enumerate(self.words):
            M = sparse.csr_matrix((np.ones(len(x)), (x, np.arange(len(x)))), shape=(16, len(x)))
            masses[:, a] = (M @ base.T).T
        self.norm = np.einsum("raki,rki->rak", ratios.reshape(len(q), 2, self.k, 16), masses).reshape(
            len(q), -1
        )
        self.values = ratios / self.norm[:, :, None]
        assert np.isfinite(self.values).all() and (self.norm > 0).all()

    def events(self, ix, y):
        return self.values[
            ix[:, None], np.arange(2 * self.k), self.words[:, y].T[:, np.arange(2 * self.k) % self.k]
        ]

    def predict(self, w):
        z = np.zeros_like(self.base)
        for a in np.flatnonzero(w):
            z += w[a] * self.values[:, a, self.words[a % self.k]]
        p = self.base * z
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-10, rtol=0)
        return p


def prepare(t, r, k, out, part):
    folder = out / part
    folder.mkdir(parents=True, exist_ok=True)
    g, h, f, z, rows, dates, clock, months = dataset(t, r, part)
    gamma = read(k / part / "fit.json")["gamma"]
    np.save(folder / "z.npy", z)
    save(
        folder / "layout.json",
        dict(
            h=int(h),
            gamma=gamma,
            rows={s: [list(map(int, x)) for x in v] for s, v in rows.items()},
            months=months.tolist(),
        ),
    )
    np.save(folder / "clock.npy", clock)
    bank = field_for(z, rows, clock)
    q = np.unique(np.loadtxt(g.d / "test.tsv", int, usecols=0))
    base, B, _ = baseline(g, h, f, bank, q, gamma)
    np.save(folder / "base.npy", base)
    np.save(folder / "B.npy", B)
    print(part, "outer base ready", flush=True)
    # Earlier block estimates K2 strength, later block seeds activations.
    for stage, (inner, val) in enumerate(folds(g.d, g.arcs, g.eligible)):
        if len(months):
            ok = dates <= dates[inner.arcs[:, 0]].max()
            inner = Data(g.d, inner.arcs[ok[inner.arcs[:, 1]]], ok)
            val = val[ok[val[:, 1]]]
            bank = field_for(z, rows, period(dates, ok)[0])
        q, ix = np.unique(val[:, 0], return_inverse=True)
        ix = ix.ravel()
        prior, _, ranks = baseline(inner, h, f, bank, q, 0 if not stage else scale)
        assert (prior[ix, val[:, 1]] > 0).all()
        if not stage:
            scale = evidence(ranks[ix, val[:, 1]])[0]
        else:
            for key in KEYS:
                terms = Blocks(Memory(z, rows[key], inner.arcs), q, prior)
                np.save(folder / (key + ".npy"), terms.events(ix, val[:, 1]))
            print(part, "calibrated", len(ix), scale, flush=True)


if __name__ == "__main__":
    for part in sys.argv[5:] or PARTS:
        prepare(*map(Path, sys.argv[1:5]), part)
