"""Train-only inputs, arithmetic sharing and independent Metal verification."""

from pathlib import Path
import csv, sys, subprocess, json, time, struct
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist


def levels(left, right, mode, cap):
    v = left[:, 0, None] ^ right[None, :, 0]
    low = np.bitwise_and(v, np.bitwise_not(v) + np.uint32(1))
    # One extra bit for sharing a graph root. Content branches occupy two bits.
    c = np.log2(np.where(low, low, 2**30)).astype(np.uint8)
    c[v == 0] = 32
    if mode == 1:
        common = np.minimum(left[:, 1, None], right[None, :, 1])
        return np.minimum(np.minimum(common, cap), c // 2).astype(np.uint8)
    return np.where(left[:, 1, None] == right[None, :, 1], np.minimum(cap, c + 1), 0).astype(
        np.uint8
    )


def prior(depth, degree, counts):
    # Calibrate depth classes by observed mass relative to the degree null.
    q = degree.astype(float) + 0.5
    source = degree / (q.sum() - q)
    expected = np.bincount(
        depth.ravel(), weights=(source[:, None] * q[None, :]).ravel(), minlength=len(counts)
    )
    np.subtract.at(expected, depth.diagonal(), source * q)
    return (counts + 0.5) / (expected + 0.5)


def probs(base, x):
    w = base if x is None else base / np.sqrt(1 + cdist(x, x, "sqeuclidean"))
    return w / w.sum(axis=1, keepdims=True)


class Graph:
    def __init__(self, d):
        self.d = d
        self.n = len((d / "ids.txt").read_text().splitlines())
        train = np.loadtxt(d / "train.tsv", dtype=int, ndmin=2)
        self.deg = np.bincount(train.ravel(), minlength=self.n)
        self.active = np.flatnonzero(self.deg)
        self.degree = self.deg[self.active]
        self.edges = np.zeros((len(self.active),) * 2, "u1")
        i, j = np.searchsorted(self.active, train.T)
        self.edges[i, j] = self.edges[j, i] = 1
        assert np.array_equal(self.edges.sum(axis=1), self.degree)
        self.ij = self.edges.nonzero()
        self.unweighted = np.broadcast_to(self.degree + 0.5, self.edges.shape).copy()
        np.fill_diagonal(self.unweighted, 0)

    def addr(self, seed, kind):
        if kind == "text":
            return np.fromfile(self.d / "text.addr", "<u4").reshape(self.n, 2), 1
        a = np.zeros((self.n, 2), "<u4")
        a[:, 1] = 0xFFFFFFFF
        with (self.d / str(seed) / "tree.bin").open("rb") as f:
            tag, n, h, s = np.fromfile(f, "<u4", 4)
            assert tag == 0x31544641 and s == seed and n == len(self.active)
            a[self.active] = np.fromfile(f, "<u4").reshape(-1, 2)
        return a, 0


class Arithmetic:
    def __init__(self, g, seed, kind):
        self.kind = kind
        if kind == "plain":
            self.addr = np.zeros((len(g.active), 2), "<u4")
            self.cap = self.mode = 0
            self.base = g.unweighted
            self.w = np.ones(1)
            return
        self.all, self.mode = g.addr(seed, kind)
        self.addr = self.all[g.active]
        depth = levels(self.addr, self.addr, self.mode, 30)
        best = np.inf
        # Fixed address for these comparisons. Include 16 bits per transmitted bin.
        for cap in range(1, int(depth.max()) + 1):
            k = np.minimum(cap, depth)
            counts = np.bincount(k[g.ij], minlength=cap + 1)
            w = prior(k, g.degree, counts)
            base = g.unweighted * w[k]
            score = -0.5 * np.log2(probs(base, None)[g.ij]).sum() + 16 * len(w)
            if score < best:
                best = score
                self.cap = cap
                self.counts = counts
                self.w = w
                self.base = base
        assert np.isfinite(best)


def initial(g, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(g.active), 3))
    # Diffusion of random probes on the training graph alone. Same probes in both arms.
    walk = sparse.diags(1 / g.degree) @ sparse.csr_matrix(g.edges)
    for _ in range(5):
        x = (x + walk @ x) / 2
        x -= x.mean(axis=0)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-10)
    return x


def local_geometry(g, x, ref, i):
    r = x[i] - x
    u = r / (1 + (r * r).sum(axis=1, keepdims=True))
    p = ref[i]
    q = ref[:, i]
    di = g.degree[i]
    grad = np.einsum("i,ij->j", 2.0 * g.edges[i] - di * p - g.degree * q, u)
    mean = np.einsum("i,ij->j", p, u)
    G = np.einsum("i,ij,ik->jk", di * p + g.degree * q * (1 - q), u, u) - di * np.outer(mean, mean)
    return grad, G


def validate(g, a, x, base):
    pos = np.fromfile(str(base) + ".out", "<f4").reshape(-1, 4)
    assert np.all(pos[:, 3] == g.degree) and np.isfinite(pos).all()
    y = pos[:, :3].astype(float)
    with open(str(base) + ".csv") as f:
        trace = list(csv.DictReader(f))
    losses = np.array([float(row["nats"]) for row in trace])
    assert np.all(np.diff(losses) < 0)
    assert all(
        float(z["nats"]) + max(0, float(z["kl"])) <= old + 1.0e-5
        for old, z in zip(losses, trace[1:])
    )
    ref = probs(a.base, x)
    expected = [-np.log(ref[g.ij]).sum(), -np.log(probs(a.base, y)[g.ij]).sum()]
    err = float(max(abs(losses[[0, -1]] - expected)) / len(g.ij[0]))
    assert err < 2e-5, err
    # Check first-step gradients, row covariance and incoming Fisher terms at 32 vertices.
    delta = np.fromfile(str(base) + ".delta", "<f4").reshape(-1, 4)
    dev = 0.0
    for i in np.linspace(0, len(y) - 1, 32, dtype=int):
        grad, G = local_geometry(g, x, ref, i)
        direction = np.linalg.solve(G + max(0.005 * np.trace(G), 1.0e-7) * np.eye(3), -grad)
        dev = max(
            dev, float(np.max(abs(delta[i, :3] - direction / max(1, np.linalg.norm(direction)))))
        )
    assert dev < 0.002, dev
    return dict(
        nll_error=err, step_error=dev, steps=len(losses) - 1, initial=losses[0], final=losses[-1]
    )


def run(d, seed, kind):
    start = time.perf_counter()
    g = Graph(d)
    a = Arithmetic(g, seed, kind)
    folder = d / str(seed)
    x = initial(g, seed)
    setup = time.perf_counter() - start
    info = dict(cap=a.cap, mode=a.mode, setup=setup, dim={})
    for dim in [3] if kind == "plain" else [1, 2, 3]:
        path = folder / (kind + str(dim))
        t = time.perf_counter()
        data = path.with_suffix(".in")
        pos = np.column_stack([x, g.degree]).astype("<f4")
        pos[:, dim:3] = 0
        with data.open("wb") as f:
            f.write(struct.pack("<III", len(pos), a.mode, a.cap))
            a.addr.tofile(f)
            a.w.astype("<f4").tofile(f)
            g.edges.tofile(f)
            pos.tofile(f)
        output = subprocess.check_output([d / "flow", data, path, "32"], text=True)
        elapsed = time.perf_counter() - t
        device, gpu, memory = output.strip().split(",")
        record = validate(g, a, pos[:, :3].astype(float), path)
        record.update(device=device, gpu=float(gpu), bytes=int(memory), wall=elapsed)
        info["dim"][dim] = record
        print(seed, kind, dim, a.cap, record, flush=True)
    (folder / (kind + ".json")).write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    for seed in (42, 43, 44):
        for kind in ("text", "graph", "plain"):
            run(Path(sys.argv[1]), seed, kind)
