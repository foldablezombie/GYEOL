"""Build the full-text tree without citations. Split pairs before running any layout."""

from pathlib import Path
import json, sys, time
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arithmetic"))
import tree, prepare, baselines, model

SEEDS = (42, 43, 44)
CUTOFF = 1709


def save(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def split(d, edges, months, name):
    path = d / name
    path.mkdir(exist_ok=True)
    n = len(months)
    if name == "random":
        pairs, idx = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
        hide = np.random.default_rng(82631).permutation(len(pairs))[: len(pairs) // 5]
        selected = np.isin(idx.ravel(), hide)
        train, test = edges[~selected], edges[selected]
        eligible = np.ones(n, bool)
    else:
        eligible = months <= CUTOFF
        train = edges[eligible[edges[:, 0]]]
        test = edges[~eligible[edges[:, 0]] & eligible[edges[:, 1]]]
    assert eligible[train].all() and eligible[test[:, 1]].all()
    pairs = np.unique(np.sort(train, axis=1), axis=0)
    assert set(map(tuple, pairs)).isdisjoint(map(tuple, np.sort(test, axis=1)))
    degree = prepare.csr(path, n, pairs)
    for label, data in [("train", pairs), ("arcs", train), ("test", test)]:
        np.savetxt(path / (label + ".tsv"), data, fmt="%d", delimiter="\t")
    np.save(path / "eligible.npy", eligible)
    for key, src in [
        ("ids.txt", "corpus"),
        ("text.addr", "corpus"),
        ("flow", "bin"),
        ("predict", "bin"),
        ("sim", "bin"),
        ("hierarchy", "bin"),
    ]:
        f = path / key
        if not f.exists():
            f.symlink_to(Path("..") / src / key)
    report = dict(
        train=len(train),
        pairs=len(pairs),
        active=int((degree > 0).sum()),
        test=len(test),
        warm=int((degree[test] > 0).all(axis=1).sum()),
        eligible=int(eligible.sum()),
        sources=len(np.unique(test[:, 0])),
        excluded=len(edges) - len(test) - len(train),
    )
    save(path / "split.json", report)
    print(name, report, flush=True)


def refine(d):
    t = time.monotonic()
    x = sparse.load_npz(d / "corpus/counts.npz").astype(float)
    z = x.sqrt().multiply(1 / np.sqrt(np.maximum(1, np.asarray(x.sum(axis=1))))).tocsr()
    rng = np.random.default_rng(711)
    addr = np.zeros((x.shape[0], 2), "<u4")
    nodes = []

    def visit(ids, path, h, bits):
        node = dict(path=path, depth=h, n=len(ids), k=0, gain=0.0)
        nodes.append(node)
        if h == 12 or len(ids) < 8:
            return
        a = z[ids]
        b = x[ids]
        m = len(ids)
        best = 0.0
        # One farthest-first start and two distinct random starts for every arity.
        start = [int(rng.integers(m))]
        near = np.zeros(m)
        for _ in range(3):
            near = np.maximum(near, a @ a[start[-1]].toarray().ravel())
            start.append(int(near.argmin()))
        for attempt, init in enumerate(
            [start, rng.choice(m, 4, replace=False), rng.choice(m, 4, replace=False)]
        ):
            for k in (2, 3, 4):
                mu = a[init[:k]].toarray()
                prev = None
                for _ in range(10):
                    label = (a @ mu.T).argmax(1)
                    if np.unique(label).size < k or np.array_equal(prev, label):
                        break
                    prev = label
                    mu = np.asarray(a.T @ (label[:, None] == np.arange(k))).T
                    mu /= np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-30)
                if np.unique(label).size < k:
                    continue
                hist = np.asarray(b.T @ (label[:, None] == np.arange(k))).T
                costs = list(map(tree.code, hist))
                gain = bits - sum(costs) - m * np.log2(k) - 2 * k
                if gain > best:
                    best = gain
                    winner = k, label, costs, attempt
        if best <= 0:
            return
        k, label, costs, attempt = winner
        node.update(k=k, gain=best, start=attempt)
        for j in range(k):
            sel = ids[label == j]
            code = path | (j << (2 * h))
            addr[sel] = code, h + 1
            visit(sel, code, h + 1, costs[j])

    cost = tree.code(np.asarray(x.sum(axis=0)).ravel())
    visit(np.arange(len(addr)), 0, 0, cost)
    addr.tofile(d / "new.addr")
    leaves = [v["n"] for v in nodes if not v["k"]]
    report = dict(
        seconds=time.monotonic() - t,
        bits=cost + 2 - sum(v["gain"] for v in nodes),
        leaves=len(leaves),
        largest=max(leaves),
        depth=int(addr[:, 1].max()),
        starts=3,
    )
    save(d / "new.json", report)
    save(d / "nodes.json", nodes)
    print(report, flush=True)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    months = np.array([int(s[:4]) for s in (d / "corpus/ids.txt").read_text().splitlines()])
    edges = np.loadtxt(d / "corpus/directed.tsv", dtype=int)
    assert len(edges) == 5352 and len(months) == 10000
    for name in ("random", "time"):
        split(d, edges, months, name)
    refine(d)
    for name in ("random", "time"):
        for seed in SEEDS:
            baselines.run(d / name, seed)
            model.run(d / name, seed, "text")
