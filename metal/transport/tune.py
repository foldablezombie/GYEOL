"""Select one common nonzero step on training folds. Never read outer labels."""

import sys, time, json
from paths import Data, Tree, fit, Routes, reference, retract, save, np, Path
from train import folds


def load(d):
    sel = json.loads((d / "selection.json").read_text())
    g = Data(d, np.loadtxt(d / "arcs.tsv", int), np.load(d / "eligible.npy"))
    return g, sel["depth"], sel["dim"]


def calibrate(d):
    t = time.perf_counter()
    g, h, dim = load(d)
    costs = np.zeros(10)
    total = 0
    for no, (inner, val) in enumerate(folds(d, g.arcs, g.eligible)):
        tr = Tree(inner, h)
        x, _ = fit(tr, 42, dim, d / "inner" / f"step{no}", False)
        q, idx = np.unique(val[:, 0], return_inverse=True)
        mask = inner.mask(q)
        assert not mask[idx, val[:, 1]].any()
        paths = Routes(tr, q, mask)
        a, v = reference(tr, x, q, mask, paths, "G1", 1, grid=True)
        for k in range(len(costs)):
            p = retract(a, v, k) if k else a * a
            costs[k] -= np.log2(p[idx, val[:, 1]]).sum()
        total += len(val)
    # Retain positive controls even when zero is preferable.
    result = dict(
        bits=costs.tolist(),
        events=total,
        power=1 + int(np.argmin(costs[1:])),
        seconds=time.perf_counter() - t,
    )
    save(d / "step.json", result)
    print(d, result, flush=True)


if __name__ == "__main__":
    for part in sys.argv[2:]:
        calibrate(Path(sys.argv[1]) / part)
