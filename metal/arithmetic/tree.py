"""Learn a mixed-radix address by sharing predictive rule distributions."""

import json, time, sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.special import gammaln


def code(counts):
    # Integrated categorical sequence probability under Jeffreys' prior.
    v = counts.size
    return (
        gammaln(counts.sum() + v / 2)
        - gammaln(v / 2)
        - (gammaln(counts + 0.5) - gammaln(0.5)).sum()
    ) / np.log(2)


def build(d):
    start = time.perf_counter()
    x = sparse.load_npz(d / "counts.npz").astype(float)
    z = x.sqrt()
    norm = np.sqrt(np.asarray(x.sum(axis=1)).ravel())
    z = z.multiply(1 / np.maximum(1, norm[:, None])).tocsr()
    n, v = z.shape
    addresses = np.zeros((n, 2), "<u4")
    nodes = []
    rng = np.random.default_rng(711)

    def visit(ids, depth, path, bits):
        node = dict(size=len(ids), depth=depth, path=path, arity=0, gain=0.0)
        nodes.append(node)
        if depth >= 12 or len(ids) < 8:
            return
        rows = z[ids]
        h = x[ids]
        # Farthest-first prototypes, then Hellinger-space spherical k-means.
        centers = [rows[int(rng.integers(len(ids)))].toarray().ravel()]
        nearest = np.zeros(len(ids))
        choices = []
        for k in (2, 3, 4):
            nearest = np.maximum(nearest, rows @ centers[-1])
            centers.append(rows[nearest.argmin()].toarray().ravel())
            mu = np.array(centers)
            prev = None
            for _ in range(10):
                labels = (rows @ mu.T).argmax(axis=1)
                if np.unique(labels).size < k:
                    break
                if np.array_equal(labels, prev):
                    break
                prev = labels
                mu = np.asarray(rows.T @ (labels[:, None] == np.arange(k))).T
                mu /= np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-30)
            if np.unique(labels).size != k:
                continue
            hist = (h.T @ (labels[:, None] == np.arange(k))).T
            costs = list(map(code, hist))
            gain = bits - sum(costs) - len(ids) * np.log2(k) - 2 * k
            choices.append((gain, k, labels, costs))
        if not choices:
            return
        gain, k, labels, costs = max(choices, key=lambda a: a[0])
        if gain <= 0:
            return
        node.update(arity=k, gain=gain)
        for a in range(k):
            members = ids[labels == a]
            new = path | (a << (2 * depth))
            addresses[members] = new, depth + 1
            visit(members, depth + 1, new, costs[a])

    flat = code(np.asarray(x.sum(axis=0)).ravel())
    visit(np.arange(n), 0, 0, flat)
    addresses.tofile(d / "text.addr")
    (d / "nodes.json").write_text(json.dumps(nodes))
    info = dict(
        seconds=time.perf_counter() - start,
        nodes=len(nodes),
        leaves=sum(a["arity"] == 0 for a in nodes),
        max_depth=int(addresses[:, 1].max()),
        arity={str(k): sum(a["arity"] == k for a in nodes) for k in (2, 3, 4)},
        flat_bits=flat + 2,
        tree_bits=flat + 2 - sum(a["gain"] for a in nodes),
    )
    print(info, flush=True)
    (d / "tree.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
