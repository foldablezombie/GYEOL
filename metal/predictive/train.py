"""Training-only model selection using two disjoint blocks of unseen citations."""

from geometry import Data, Tree, SEEDS, fit, save, Path
import numpy as np
import sys, time

DEPTHS = (0, 1, 2, 3, 4, 6, 10)


def folds(d, arcs, eligible):
    pairs, ix = np.unique(np.sort(arcs, axis=1), axis=0, return_inverse=True)
    ix = ix.ravel()
    if d.name == "random":
        order = np.random.default_rng(910).permutation(len(pairs))[ix]
    else:
        months = np.array([int(k[:4]) for k in (d / "ids.txt").read_text().splitlines()])
        order = months[arcs[:, 0]]
    lo, mid = np.quantile(order, [0.6, 0.8])
    for a, b in ((lo, mid), (mid, np.inf)):
        train = arcs[order <= a]
        val = arcs[(order > a) & (order <= b)]
        assert set(map(tuple, np.sort(train, axis=1))).isdisjoint(map(tuple, np.sort(val, axis=1)))
        yield Data(d, train, eligible), val


def train(d):
    start = time.perf_counter()
    arcs = np.loadtxt(d / "arcs.tsv", int)
    eligible = np.load(d / "eligible.npy")
    trials = d / "inner"
    trials.mkdir(exist_ok=True)
    results = []
    for no, (g, val) in enumerate(folds(d, arcs, eligible)):
        q, index = np.unique(val[:, 0], return_inverse=True)
        mask = g.mask(q)
        for depth in DEPTHS:
            tr = Tree(g, depth)
            for dim in range(4):
                if dim:
                    x, run = fit(tr, 42, dim, trials / f"b{no}h{depth}d{dim}", False)
                else:
                    x, run = np.zeros((g.n, 3)), None
                p = tr.cpu(q, mask, x)[index, val[:, 1]]
                assert (p > 0).all()
                results.append(
                    dict(
                        block=no,
                        training=len(g.arcs),
                        events=len(val),
                        depth=depth,
                        dim=dim,
                        bits=float(-np.log2(p).sum()),
                        run=run,
                    )
                )
            print(
                d.name,
                no,
                depth,
                [round(z["bits"] / len(val), 4) for z in results[-4:]],
                flush=True,
            )
    costs = {
        (h, k): sum(z["bits"] for z in results if z["depth"] == h and z["dim"] == k)
        for h in DEPTHS
        for k in range(4)
    }
    h, dim = min(((h, k) for h, k in costs if h and k), key=costs.get)
    hd = min((h for h in DEPTHS if h), key=lambda h: costs[h, 0])
    kd = min((1, 2, 3), key=lambda k: costs[0, k])
    summary = dict(depth=h, dim=dim, C_depth=hd, D_dim=kd, seconds=time.perf_counter() - start)
    print(summary, flush=True)
    save(d / "selection.json", dict(**summary, records=results))
    g = Data(d, arcs, eligible)
    traces = []
    for depth, dims in [(0, {dim, kd}), (h, {dim, 3})]:
        tr = Tree(g, depth)
        for k in sorted(dims):
            for seed in SEEDS:
                base = d / str(seed) / f"h{depth}d{k}"
                x, info = fit(tr, seed, k, base)
                info.update(tree=tr.seconds, groups=tr.size)
                np.save(base, x)
                traces.append(info)
                print(d.name, info, flush=True)
    save(d / "fits.json", traces)


if __name__ == "__main__":
    for name in ("random", "time"):
        train(Path(sys.argv[1]) / name)
