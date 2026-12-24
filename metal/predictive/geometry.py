"""Directed training conditional on target prefixes. No test labels here."""

import subprocess, time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from setup_data import SEEDS, save


def groups(addr, h):
    keys = (addr[:, 0] & ((1 << (2 * h)) - 1)).astype(np.int64) + (
        np.minimum(h, addr[:, 1]).astype(np.int64) << 24
    )
    return np.unique(keys, return_inverse=True)[1].ravel()


def offsets(g):
    return np.argsort(g, kind="stable"), np.r_[0, np.bincount(g).cumsum()]


def parent(small, big):
    p = np.zeros(big.max() + 1, int)
    p[big] = small
    assert (p[big] == small).all()
    return p


def transitions(path, arcs, weight):
    """For each target branch, back off along the source path to the degree null."""
    src, dst = arcs.T
    p = np.ones((1, 1))
    for lev in range(1, len(path)):
        to = path[lev]
        up = parent(path[lev - 1], to)
        h = len(up)
        alpha = np.bincount(up)[up] / 2
        base = np.bincount(to, weights=weight, minlength=h)
        prior = (base / np.maximum(1.0e-16, np.bincount(up, weights=base)[up]))[None, :]
        # Branches with no eligible documents have zero probability.
        for depth in range(1, len(path)):
            a = path[depth]
            back = parent(path[depth - 1], a)
            cnt = np.bincount(a[src] * h + to[dst], minlength=len(back) * h).reshape(len(back), h)
            s = int(up.max() + 1)
            par = np.bincount(a[src] * s + up[to[dst]], minlength=len(back) * s).reshape(
                len(back), s
            )
            prior = (cnt + alpha * prior[back]) / (par[:, up] + alpha)
        p = p[:, up] * prior
    assert np.allclose(p.sum(1), 1)
    return p


class Data:
    def __init__(self, d, arcs, eligible):
        self.d = d
        self.arcs = arcs
        self.eligible = eligible
        self.n = len(eligible)
        self.base = (np.bincount(arcs[:, 1], minlength=self.n) + 0.5) * eligible
        self.active = np.unique(arcs)
        self.nactive = len(self.active)
        self.local = np.full(self.n, -1, int)
        self.local[self.active] = np.arange(self.nactive)
        self.i, self.j = self.local[arcs.T]
        self.graph = sparse.csr_matrix(
            (np.ones(len(arcs)), (self.i, self.j)), shape=(self.nactive,) * 2
        )
        self.adj = self.graph.maximum(self.graph.T)
        self.addr = np.fromfile(d.parent / "new.addr", "<u4").reshape(self.n, 2)

    def mask(self, q):
        m = np.tile(~self.eligible, (len(q), 1))
        m[np.arange(len(q)), q] = True
        idx = self.local[q]
        rows = np.flatnonzero(idx >= 0)
        m[np.ix_(rows, self.active)] |= self.adj[idx[rows]].toarray().astype(bool)
        return m

    def start(self, seed, dim):
        x = np.random.default_rng(seed).normal(size=(self.nactive, 3))
        degree = np.asarray(self.adj.sum(1))
        for _ in range(5):
            x = (x + (self.adj @ x) / degree) * 0.5
            x -= x.mean(0)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-12)
        x[:, dim:] = 0
        return x


class Tree:
    def __init__(self, g, h):
        t = time.perf_counter()
        self.depth = h
        path = [groups(g.addr, l) for l in range(h + 1)]
        self.g = g
        self.label = path[-1]
        self.p = transitions(path, g.arcs, g.base)
        self.size = len(self.p)
        self.ids, self.off = offsets(self.label)
        self.seconds = time.perf_counter() - t

    def centers(self, x):
        # Cold documents inherit the nearest ancestral centroid with training points.
        c = np.zeros((self.size, 3))
        found = np.zeros(self.size, bool)
        for h in range(self.depth, -1, -1):
            row = groups(self.g.addr, h)
            up = parent(row, self.label)
            a = row[self.g.active]
            count = np.bincount(a, minlength=row.max() + 1)
            center = np.stack(
                [np.bincount(a, weights=u, minlength=len(count)) for u in x.T], axis=1
            )
            hit = (count[up] > 0) & ~found
            c[hit] = center[up[hit]] / count[up[hit], None]
            found |= hit
            if found.all():
                break
        assert found.all()
        return c

    def expand(self, x):
        y = self.centers(x)[self.label]
        y[self.g.active] = x
        return y

    def cpu(self, q, mask, x):
        g = self.g
        raw = g.base / np.sqrt(1 + cdist(x[q], x, "sqeuclidean"))
        raw[mask] = 0
        for r, i in enumerate(q):
            den = np.bincount(self.label, weights=raw[r], minlength=self.size)
            raw[r] *= (self.p[self.label[i]] / np.maximum(den, 1.0e-30))[self.label]
        return raw / raw.sum(axis=1, keepdims=True)

    def gpu(self, q, mask, x, base):
        g = self.g
        t = time.perf_counter()
        src = base.with_suffix(".rank")
        with src.open("wb") as f:
            for a, ty in [
                ([g.n, self.size, len(q)], "I"),
                (np.c_[x, g.base], "f"),
                (q, "I"),
                (self.ids, "I"),
                (self.off, "I"),
                (self.p[self.label[q]], "f"),
                (mask, "B"),
            ]:
                np.asarray(a, dtype=ty).tofile(f)
        seconds, mem, dev = invoke(g.d, "rank", src, base)
        dst = base.with_suffix(".pred")
        y = np.fromfile(dst, "<f4").reshape(len(q), g.n).astype(float)
        src.unlink()
        dst.unlink()
        y /= y.sum(axis=1, keepdims=True)
        wall = time.perf_counter() - t
        ref = self.cpu(q, mask, x)
        error = float(abs(y - ref).max())
        assert error < 2.0e-5 and np.all(y[mask] == 0), error
        return ref, dict(score_gpu=seconds, score_wall=wall, score_bytes=mem, score_error=error)


def invoke(d, task, src, base):
    s, m, dev = (
        subprocess.check_output([d.parent / "bin/conditional", task, src, base], text=True)
        .strip()
        .split(",")
    )
    return float(s), int(m), dev


class Fit:
    def __init__(self, tr, seed, dim):
        self.tr = tr
        g = tr.g
        x = g.start(seed, dim)
        # Collapse identical inactive targets to one fixed point per prefix.
        mass = g.base.copy()
        mass[g.active] = 0
        m = np.bincount(tr.label, weights=mass, minlength=tr.size)
        cold = np.flatnonzero(m)
        centers = tr.centers(x)
        self.full = centers[tr.label]
        self.pos = np.c_[np.vstack([x, centers[cold]]), np.r_[g.base[g.active], m[cold]]].astype(
            "<f4"
        )
        self.full[:] = self.full.astype("<f4")
        h = tr.label[g.active]
        self.ids, off = offsets(np.r_[h, cold])
        row, num = np.unique(np.c_[g.i, h[g.j]], axis=0, return_counts=True)
        i, b = row.T
        self.rows = np.c_[i, off[b], off[b + 1], num]
        self.off = np.r_[0, np.bincount(i, minlength=g.nactive).cumsum()]
        self.edges = np.zeros((len(self.pos),) * 2, "u1")
        self.edges[g.i, g.j] = 1

    def verify(self, x, check):
        # Independent float64 likelihood and diagonal Fisher at the first iterate.
        g = self.tr.g
        n = g.nactive
        r = cdist(x[:n], x, "sqeuclidean")
        w = self.pos[:, 3] / np.sqrt(1 + r)
        np.fill_diagonal(w, 0)
        mass = np.zeros_like(w)
        var = np.zeros_like(w)
        cov = np.zeros((n, 3, 3))
        loss = 0.0
        for i, l, h, count in self.rows:
            j = self.ids[l:h]
            p = w[i, j] / w[i, j].sum()
            loss -= np.log(p[self.edges[i, j] > 0]).sum()
            if check:
                mass[i, j] = count * p
                var[i, j] = count * p * (1 - p)
                mu = p @ ((x[i] - x[j]) / (1 + r[i, j, None]))
                cov[i] += count * np.outer(mu, mu)
        if not check:
            return loss, None
        grad = np.zeros((n, 3))
        diag = np.zeros((n, 3, 3))
        sel = np.linspace(0, n - 1, 32, dtype=int)
        for i in sel:
            u = (x[i] - x) / (1 + r[i, :, None])
            a = self.edges[i].astype(float) - mass[i]
            a[:n] += self.edges[:n, i] - mass[:, i]
            grad[i] = a @ u
            b = mass[i].copy()
            b[:n] += var[:, i]
            diag[i] = np.einsum("i,ij,ik->jk", b, u, u) - cov[i]
        F = diag[sel]
        regular = np.maximum(0.005 * np.trace(F, axis1=1, axis2=2), 1.0e-7)
        vec = np.linalg.solve(F + regular[:, None, None] * np.eye(3), -grad[sel, :, None])[:, :, 0]
        return loss, (sel, vec / np.maximum(1, np.linalg.norm(vec, axis=1, keepdims=True)))


def fit(tr, seed, dim, base, verify=True):
    start = time.perf_counter()
    f = Fit(tr, seed, dim)
    g = tr.g
    src = base.with_suffix(".in")
    with src.open("wb") as stream:
        for data, dtype in [
            ([len(f.pos), g.nactive, len(f.rows)], "I"),
            (f.pos, "f"),
            (f.rows, "I"),
            (f.ids, "I"),
            (f.off, "I"),
            (f.edges, "B"),
        ]:
            np.asarray(data, dtype=dtype).tofile(stream)
    seconds, mem, dev = invoke(g.d, "fit", src, base)
    src.unlink()
    y = np.fromfile(base.with_suffix(".out"), "<f4").reshape(-1, 4)[:, :3].astype(float)
    f.full[g.active] = y[: g.nactive]
    wall = time.perf_counter() - start
    trace = np.loadtxt(base.with_suffix(".csv"), delimiter=",", skiprows=1, ndmin=2)
    assert (
        np.isfinite(y).all() and (np.diff(trace[:, 1]) + np.maximum(0, trace[1:, 2]) < 1e-7).all()
    )
    info = dict(
        seed=seed,
        depth=tr.depth,
        dim=dim,
        wall=wall,
        gpu=seconds,
        bytes=mem,
        device=dev,
        steps=len(trace) - 1,
        initial=trace[0, 1],
        final=trace[-1, 1],
    )
    if verify:
        loss, (idx, vec) = f.verify(f.pos[:, :3].astype(float), True)
        end, _ = f.verify(y, False)
        delta = np.fromfile(base.with_suffix(".delta"), "<f4").reshape(-1, 4)
        err = float(abs(delta[idx, :3] - vec).max())
        ne = float(max(abs(loss - trace[0, 1]), abs(end - trace[-1, 1])) / len(g.arcs))
        assert err < 0.003 and ne < 2e-5, (err, ne)
        info.update(step_error=err, nll_error=ne)
    return f.full, info
