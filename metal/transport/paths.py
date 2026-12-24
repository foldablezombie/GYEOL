"""G0..G5 path definitions and independent CPU64 score implementation."""

from pathlib import Path
import sys, struct, subprocess, time
import numpy as np
from scipy.spatial.distance import cdist

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "predictive"))
from geometry import Data, Tree, groups, fit, SEEDS, save

# State 0 query, 1 donor, 2 LCA, 3 common neighbour, 4 anchor.
# Write paths in traversal order. Both loops are based at the donor.
A = [2, 0, 1]
B = [3, 4, 0, 1]


def reverse(loop):
    return loop[-2::-1] + [1]


routes = {
    "G0": [],
    "G1": [0],
    "G2": [2, 0],
    "G3": [3, 4, 0],
    "G4": [3, 4, 0],
    "G5": A + B + reverse(A) + reverse(B) + [0],
    "PT": [0],
    "REV": B + A + reverse(B) + reverse(A) + [0],
}
names = list(routes)
SEED = 19283


# A shared small interpreter. Each proposed program pays for its version,
# donor policy, step exponent, instruction count, steps and random seed if used.
def program(name, power):
    if name == "G0":
        return b""
    # 0x80 switches a geodesic step to an orthogonal projection.
    code = bytes(t + (128 if name == "G1" else 0) for t in routes[name])
    return (
        bytes([1, 1, power, len(code)]) + code + (struct.pack("<I", SEED) if name == "G4" else b"")
    )


def parse(name, blob):
    if name == "G0":
        if blob:
            raise ValueError("unexpected rule")
        return 0
    if len(blob) < 4 or blob[2] not in range(1, 10) or blob != program(name, blob[2]):
        raise ValueError("bad transport rule")
    return blob[2]


def lcp(g, i, j, h):
    a, b = g.addr[[i, j]].astype(int)
    u = int(a[0] ^ b[0])
    return min(h, int(a[1]), int(b[1]), ((u & -u).bit_length() - 1) // 2 if u else h)


class Routes:
    """Read only the shared training checkpoint and the source ID."""

    def __init__(self, tr, q, mask):
        g = tr.g
        self.q = q
        self.mask = mask
        self.tr = tr
        adj = [set() for i in range(g.n)]
        out = [[] for i in range(g.n)]
        for i, j in g.arcs:
            adj[i].add(int(j))
            adj[j].add(int(i))
            out[i].append(int(j))
        # Valid two-hop walks with an outgoing training citation at the far end.
        walks = {}
        for a in g.active:
            donors = {}
            for c in sorted(adj[a]):
                for r in adj[c]:
                    if a != r and out[r]:
                        donors.setdefault(r, []).append(c)
            if donors:
                walks[int(a)] = donors
        pool = np.array(sorted(walks))
        assert len(pool)
        self.record = []
        self.emp = []
        self.used = []
        for row, i in enumerate(q.tolist()):
            # The anchor is i if it supports a usable walk, otherwise its closest
            # training proxy by address. Stable IDs break ties.
            level = np.minimum(np.minimum(g.addr[pool, 1], g.addr[i, 1]), tr.depth).astype(int)
            diff = g.addr[pool, 0] ^ g.addr[i, 0]
            for d in range(tr.depth):
                level[(diff & 3) != 0] = np.minimum(level[(diff & 3) != 0], d)
                diff = diff >> 2
            order = np.argsort(-level, kind="stable")

            def candidates(a):
                ds = walks[a]
                best = None
                for r, cs in ds.items():
                    if r == i:
                        continue
                    obs = [j for j in out[r] if not mask[row, j]]
                    if not obs:
                        continue
                    k = lcp(g, i, r, tr.depth)
                    score = (k, len(cs), len(obs), -r)
                    if best is None or score > best[0]:
                        best = (score, (r, k, cs[0], a), obs)
                return best

            best = candidates(i) if i in walks else None
            if best is None:
                for a in pool[order]:
                    best = candidates(int(a))
                    if best is not None:
                        break
            if best is None:
                raise ValueError("no donor available")
            _, steps, obs = best
            r, k, c, a = steps
            assert c in adj[a] and r in adj[c] and r != i
            self.record.append(steps)
            self.emp.append(obs)
            self.used.append(a == i)
        self.record = np.array(self.record)
        self.levels = [groups(g.addr, d) for d in range(tr.depth + 1)]

    def points(self, name, x):
        tr = self.tr
        g = tr.g
        r, k, c, a = self.record.T
        vec = {0: (x[self.q], tr.p[tr.label[self.q]]), 1: (x[r], tr.p[tr.label[r]])}
        if 2 in routes[name]:
            # Predict at the common ancestor by averaging over training sources
            # with that prefix. The set is independent of query targets.
            cache = {}
            xs = []
            ps = []
            for i, d in zip(self.q, k):
                label = self.levels[d]
                key = (d, label[i])
                if key not in cache:
                    members = g.active[label[g.active] == label[i]]
                    cache[key] = x[members].mean(0), tr.p[tr.label[members]].mean(0)
                v, p = cache[key]
                xs.append(v)
                ps.append(p)
            vec[2] = np.array(xs), np.array(ps)
        if name == "G4":
            rnd = np.array(
                [
                    np.random.default_rng([SEED, int(i)]).choice(g.active, 2, replace=False)
                    for i in self.q
                ]
            )
            c, a = rnd[:, 0], np.where(self.q == a, self.q, rnd[:, 1])
        for t, idx in [(3, c), (4, a)]:
            if t in routes[name]:
                vec[t] = (x[idx], tr.p[tr.label[idx]])
        return vec


def reference(tr, x, q, mask, paths, name, power, *, grid=False, control=None):
    """Full precision CPU scores. Stream over queries to bound working memory."""
    g = tr.g
    if name == "G0":
        return tr.cpu(q, mask, x)
    vec = paths.points(name, x)
    ans = np.empty((len(q), g.n))
    if grid:
        delta = np.empty_like(ans)
    for lo in range(0, len(q), 48):
        sl = slice(lo, lo + 48)
        states = {}
        for key, (points, prior) in vec.items():
            w = g.base / np.sqrt(1 + cdist(points[sl], x, "sqeuclidean"))
            w[mask[sl]] = 0
            for v, pi in zip(w, prior[sl]):
                totals = np.bincount(tr.label, weights=v, minlength=tr.size)
                v *= (pi / np.maximum(totals, 1e-30))[tr.label]
            states[key] = np.sqrt(w / w.sum(axis=1, keepdims=True))
        a = states[1]
        v = -a.copy()
        for row, ids in enumerate(paths.emp[sl]):
            v[row, ids] += 1 / (len(ids) * a[row, ids])
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-30)
        for t in routes[name] if control is None else control:
            b = states[t]
            dot = (v * b).sum(axis=1, keepdims=True)
            if name == "G1":
                v -= dot * b
            else:
                v -= (dot / (1 + (a * b).sum(axis=1, keepdims=True))) * (a + b)
            a = b
        if grid:
            ans[sl] = a
            delta[sl] = v
        else:
            ans[sl] = retract(a, v, power)
    if grid:
        return ans, delta
    return ans


def retract(s, v, power):
    w = np.maximum((s + 2.0 ** (-power) * v) ** 2, 1e-8 * s * s)
    return w / w.sum(axis=1, keepdims=True)


def device(exe, tmp, tr, x, q, mask, paths, name, power):
    n = tr.g.n
    start = time.perf_counter()
    vec = paths.points(name, x) if name != "G0" else {0: (x[q], tr.p[tr.label[q]])}
    keys = sorted(vec)
    steps = [keys.index(i) for i in routes[name]]
    pos = np.zeros((len(q), len(keys), 4), "<f4")
    prior = np.empty((len(q), len(keys), tr.size), "<f4")
    for j, key in enumerate(keys):
        pos[:, j, :3], prior[:, j] = vec[key]
    obs = np.zeros((len(q), n) if name != "G0" else 1, "<f4")
    if name != "G0":
        for j, ids in enumerate(paths.emp):
            obs[j, ids] = 1 / len(ids)
    inp = tmp / "input.bin"
    dst = tmp / "output.bin"
    with inp.open("wb") as stream:
        stream.write(
            struct.pack(
                "<6If24I",
                n,
                tr.size,
                len(q),
                len(keys),
                len(steps),
                name == "G1",
                2.0 ** (-power),
                *(steps + [0] * (24 - len(steps)))
            )
        )
        for data, dtype in [
            (np.c_[x, tr.g.base], "<f4"),
            (tr.ids, "<u4"),
            (tr.off, "<u4"),
            (mask, "u1"),
            (pos, "<f4"),
            (prior, "<f4"),
            (obs, "<f4"),
        ]:
            np.asarray(data, dtype).tofile(stream)
    sec, mem, dev = (
        subprocess.check_output([exe, here / "transport.metal", inp, dst], text=True)
        .strip()
        .split(",")
    )
    gpu = np.fromfile(dst, "<f4").reshape(len(q), n).astype(float)
    wall = time.perf_counter() - start
    assert np.isfinite(gpu).all() and np.max(abs(gpu.sum(1) - 1)) < 3e-5 and not gpu[mask].any()
    return gpu, dict(gpu_ms=float(sec) * 1000, device=dev, buffer_B=int(mem), batch_ms=1000 * wall)
