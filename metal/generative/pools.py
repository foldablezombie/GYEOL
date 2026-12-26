from pathlib import Path
import numpy as np

d = Path("data-local/experiments")
w = d / "multi-w1"
v = d / "multi-v1"
N, P = 40000, 16902
if __name__ == "__main__":
    p = np.load(d / "multi-t1/t0/plan.npz")["pool"][:, :2]
    y, g = np.fromfile(d / "multi-t1/t0/meta", "i").reshape(N, 2).T
    assert (p >= 0).all() and (p < P).all() and (y[p] < y[P:, None, None]).all()
    assert (g[p[:, 1]] != g[P:, None]).all()
    assert (np.diff(np.sort(p, axis=-1), axis=-1) > 0).all()
    a = np.fromfile(v / "pairs", "i").reshape(N, 32, 2)
    assert np.array_equal(p[:, 0], a[P:, :, 1])
    a[:P, :, 1] = -1
    a[P:, :, 1] = p[:, 1]
    a.tofile(w / "pairs")
    np.save(w / "pools", p)
