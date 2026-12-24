"""All-axis KT restoration from integer counts, without E coordinates."""

import subprocess, tempfile
from scipy import sparse
from reference import ROOT, Path, np, context, read, setup, select, states, Rules, prior, time

# (question set, similarity, update, share)
SPECS = {
    "J2": ("pair", 0, 0, 0),
    "J3": ("mixed", 0, 0, 0),
    "J4": ("mixed", 1, 0, 0),
    "J5": ("mixed", 2, 0, 0),
    "J6": ("mixed", 2, 1, 0),
    "J7": ("mixed", 2, 1, 1),
    "rawMoving": ("mixed", 0, 1, 0),
    "angleMoving": ("mixed", 1, 1, 0),
    "widePair": ("wide", 0, 0, 0),
}


def prepare(t, r, part):
    g, h, _, _, X = context(t, part)
    base, (_, Z, laws, _) = setup(g, X, r / part)
    cfg = read(r / part / "laws.json")["mixed"]
    cap, k = cfg["cap"], cfg["size"]
    assert cap <= 4 and k == 128 and base.shape[1] == 4096
    rows = select(laws, cap, k)
    width = sum(map(len, rows))
    months = np.array([int(s[:4]) for s in (g.d / "ids.txt").read_text().splitlines()])
    new = np.unique(months[~g.eligible])
    period = np.zeros(g.n, int)
    if len(new):
        assert months[g.eligible].max() < min(new)
        period[~g.eligible] = np.searchsorted(new, months[~g.eligible]) + 1
    banks = {
        name: Field(Z, lst, period)
        for name, lst in [
            ("pair", select(laws, 2, k)),
            ("mixed", rows),
            ("wide", select(laws, 2, (width + 1) // 2)),
        ]
    }
    return g, h, Rules(base), banks, new


class Field:
    def __init__(self, Z, rows, period):
        self.rows = rows
        self.period = period
        self.axes = sum(map(len, rows))
        self.ctx = np.empty((self.axes, len(Z)), "u1")
        self.delta = np.empty((period.max() + 1, self.axes, 8, 2), "<u4")
        k = 0
        for subset in rows:
            for axis in subset:
                other = tuple(j for j in subset if j != axis)
                v = states(Z, other)
                self.ctx[k] = v
                ix = 16 * period + 2 * v + Z[:, axis]
                self.delta[:, k] = np.bincount(ix, minlength=16 * len(self.delta)).reshape(-1, 8, 2)
                k += 1
        totals = self.delta.cumsum(axis=0)
        self.law = (totals[:, :, :, 1] + 0.5) / (totals.sum(3) + 1)
        # Verify discrete updates against independent all-paper batch counts.
        assert np.all(totals[-1].sum((1, 2)) == len(Z))
        self.index = np.arange(k)[:, None] * 8 + self.ctx
        self.linear = sparse.csr_matrix(
            (np.ones(self.ctx.size), self.index.T.ravel(), np.arange(0, self.ctx.size + 1, k)),
            shape=(len(Z), 8 * k),
        )

    def vintage(self, q, moving):
        # No current-month input, even for queries at the end of that month.
        return np.maximum(self.period[q] - 1, 0) if moving else np.zeros(len(q), int)

    def coords(self, t, angle=True):
        q = self.law[t].reshape(-1)[self.index.T]
        return (np.arcsin(2 * q - 1) if angle else q) / np.sqrt(self.axes)

    def cpu(self, q, B, mode, moving):
        vintage = self.vintage(q, moving)
        out = np.empty_like(B)
        for t in np.unique(vintage):
            at = np.flatnonzero(vintage == t)
            y = self.law[t][None, :, :]
            x = self.law[t].ravel()[self.index[:, q[at]].T][:, :, None]
            if mode == 2:
                product = np.sqrt(x * y) + np.sqrt((1 - x) * (1 - y))
            elif mode == 1:
                product = 1 - ((np.arcsin(2 * x - 1) - np.arcsin(2 * y - 1)) / np.pi) ** 2
            else:
                product = 1 - (x - y) ** 2
            out[at] = (self.linear @ product.reshape(len(at), -1).T).T * B[at]
        return out / out.sum(1, keepdims=True)

    def gpu(self, o, q, B, mode, moving, share, once=False):
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=o) as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            v = self.vintage(q, moving)
            periods = int(v.max() + 1)
            with src.open("wb") as f:
                np.array([B.shape[1], len(q), self.axes, periods, mode, share], "<u4").tofile(f)
                self.delta[:periods].tofile(f)
                self.ctx.tofile(f)
                np.column_stack([q, v]).astype("<u4").tofile(f)
                B.astype("<f4").tofile(f)
            cmd = [o / "bin/intrinsic", ROOT / "geometry.metal", src, dst]
            if once:
                cmd.append("once")
            sec, mem, device = subprocess.check_output(cmd, text=True).strip().split(",")
            ans = np.fromfile(dst, "<f4").reshape(B.shape)
        elapsed = 1000 * (time.perf_counter() - start)
        assert np.allclose(ans.sum(1), 1, atol=1e-5) and np.array_equal(ans > 0, B > 0)
        return ans, dict(
            gpu_ms=1000 * float(sec), batch_ms=elapsed, buffer_B=int(mem), device=device
        )


def base_law(g, h, q):
    return prior(g, q, "C" + str(h), h, None)


def test(o):
    rng = np.random.default_rng(81)
    Z = rng.integers(0, 2, (327, 8), dtype="u1")
    period = np.repeat([0, 1, 2], 109)
    field = Field(Z, [(0, 1), (1, 3, 5), (1, 2, 5, 7)], period)
    q = np.array([1, 119, 221, 295])
    B = rng.random((len(q), len(Z)))
    B[:, ::4] = 0
    B /= B.sum(1, keepdims=True)
    assert field.vintage(q, True).tolist() == [0, 0, 1, 1]
    Z[period == 2] ^= 1
    future = Field(Z, field.rows, period)
    np.testing.assert_array_equal(field.law[:2], future.law[:2])
    for mode in range(3):
        ref = field.cpu(q, B, mode, True)
        a, _ = field.gpu(o, q, B, mode, 1, 0)
        b, _ = field.gpu(o, q, B, mode, 1, 1)
        np.testing.assert_allclose(a, ref, rtol=1e-5)
        assert a.tobytes() == b.tobytes()
    print("PASS monthly masks, mixed arities, KT updates, GPU kernels and sharing")


if __name__ == "__main__":
    import sys

    test(Path(sys.argv[1]))
