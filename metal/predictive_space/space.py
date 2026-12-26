"""Display coordinates are never used by the V ranker. Metrics precede quantization."""

from algebra import participation
from geometry import np, sp, project, u, d, ids, n, p, year, same, labels
from scipy.spatial import cKDTree, ConvexHull
from scipy.sparse.csgraph import connected_components
from scipy.linalg.blas import sgemm, dsyrk
from morph import unit
import time, json, sys

vdir = d / "multi-v1"
models = ["V" + str(i) for i in range(8)] + ["U1", "U7", "O2", "mera2"]


def state(key):
    def read(k, ext):
        return np.fromfile(vdir / (k + "." + ext), "f")

    if key == "V3":
        return np.sqrt(read("V3", "state").reshape(n, 512))
    if key == "V4":
        x = read("V5", "state").reshape(n, 512)
        x *= np.sqrt(np.maximum(0, np.load(vdir / "base.lam.npy"))).astype("f")
        x[:, 0] = 0
        return x
    return read(key, "state").reshape(n, 512) * read(key, "scale")


def coords(key):
    if key in ("V1", "V2"):
        x = project(ids, np.load(vdir / (key + ".weights.npy")))[0]
    elif key == "V3":
        z = state(key).astype("d")
        z -= z[:p].mean(0)
        cov = dsyrk(1, z[:p], trans=1, lower=1)
        eig, basis = np.linalg.eigh(cov, UPLO="L")
        x = np.einsum("ij,jk->ik", z, basis[:, -3:][:, ::-1])
    elif key in ["V4", "V5", "V6", "V7"]:
        x = state(key)[:, 1:4].astype(float)
    else:
        return np.load(u / (("Pool" if key == "V0" else key) + ".xyz.npy"))
    x -= np.median(x, 0)
    x /= np.quantile(np.linalg.norm(x, axis=1), 0.90)
    assert x.shape == (n, 3) and np.isfinite(x).all()
    return x


def neighborhoods(x, k):
    dist, near = cKDTree(x).query(x, k + 1)
    order = np.argsort(
        np.where(near == np.arange(n)[:, None], k + 1, np.arange(k + 1)), axis=1
    )
    return dist[:, -1], np.take_along_axis(near, order[:, :k], axis=1)


def groups(adj, keep, k):
    idx = np.flatnonzero(keep)
    _, labels = connected_components(adj[idx][:, idx], directed=False)
    ans = np.full(n, -1, dtype=int)
    ans[idx] = np.where(np.bincount(labels)[labels] >= k, labels, -1)
    return ans


def shape(x, k, save=None):
    radius, g = neighborhoods(x, k)
    valid = radius > 1e-10
    adj = sp.csr_matrix(
        (np.ones(n * k, "i1"), (np.repeat(np.arange(n), k), g.ravel())), shape=(n, n)
    )
    adj = adj.minimum(adj.T)
    dense = valid & (radius <= np.quantile(radius[valid], 0.1))
    cores = groups(adj, dense, k)
    delta = x[g] - x[:, None, :]
    z = delta - delta.mean(1, keepdims=True)
    gram = np.einsum("ijk,ijl->ikl", z, z)
    eig, vec = np.linalg.eigh(gram)
    proj = np.einsum("ijk,ik->ij", delta, vec[:, :, 2])
    line = (
        (1 - eig[:, 1] / np.maximum(eig[:, 2], 1e-16))
        * 2
        * np.minimum((proj > 0).mean(1), (proj < 0).mean(1))
    )
    a, b = adj.nonzero()
    summary = dict(
        k=k,
        cores=int(np.unique(cores[cores >= 0]).size),
        valid=int(valid.sum()),
        line=float(line[valid].mean()),
    )
    for threshold in [35, 50, 65]:
        chains = groups(adj, valid & ~dense & (line >= threshold / 100), k)
        both = (chains[a] >= 0) & (cores[b] >= 0)
        links = np.unique(np.column_stack((chains[a[both]], cores[b[both]])), axis=0)
        labels, count = np.unique(links[:, 0], return_counts=True)
        bridges = labels[count >= 2]
        summary["bridges" + str(threshold)] = int(len(bridges))
        if threshold == 50:
            route = np.isin(chains, bridges)
            summary["lines"] = int(np.unique(chains[chains >= 0]).size)
            summary["route_docs"] = int(route.sum())
            if save:
                y = participation(gram)
                y[~valid] = np.nan
                np.savez(
                    vdir / (save + "." + str(k) + ".npz"),
                    dim=y,
                    cores=cores,
                    chains=chains,
                    route=route,
                    ends=links,
                    valid=valid,
                )
    return summary


def interior(x):
    rng = np.random.default_rng(3179)
    rng.choice(n, 8192, replace=False)
    probes = unit(rng, 16384) * rng.random((16384, 1)) ** (1 / 3)
    eq = ConvexHull(x).equations
    inside = np.concatenate(
        [
            np.all(np.einsum("ij,kj->ik", q, eq[:, :3]) + eq[:, 3] <= 1e-10, axis=1)
            for q in np.array_split(probes, 64)
        ]
    )
    assert inside.any()
    return cKDTree(x).query(probes[inside])[0], int(inside.sum())


def intrinsic(key):
    # Complete neighbor search in the 512D geometry, one query tile at a time.
    x = np.ascontiguousarray(state(key))
    x -= x[:p].mean(0)
    norms = np.einsum("ij,ij->i", x, x)
    sample = np.random.default_rng(128).choice(np.arange(p, n), 2048, replace=False)
    vals = []
    for rows in np.array_split(sample, 32):
        cost = sgemm(-2.0, x[rows], x, trans_b=True)
        cost += norms[None, :]
        cost[np.arange(len(rows)), rows] = np.inf
        idx = np.argpartition(cost, 23, axis=1)[:, :24]
        z = x[idx].astype(float)
        z -= z.mean(1, keepdims=True)
        vals.append(participation(np.einsum("ijk,ilk->ijl", z, z)))
    np.savez(vdir / (key + ".native.npz"), idx=sample, dim=np.concatenate(vals))


def main():
    pm, ax, _ = labels()
    for key in models:
        t = time.monotonic()
        x = coords(key)
        np.save(vdir / (key + ".xyz.npy"), x)
        info = dict(
            pmc=same(x, pm)[0], arxiv=same(x, ax)[0], projection_s=time.monotonic() - t
        )
        near, cnt = interior(x)
        info["probes_in"] = cnt
        info["scales"] = []
        for k in (12, 24, 48):
            row = shape(x, k, key)
            row["empty"] = float(np.mean(near > (k / 36000) ** (1 / 3)))
            info["scales"].append(row)
        # Same radial distribution, independently randomized directions.
        rng = np.random.default_rng(660)
        info["null"] = []
        for rep in range(3):
            y = unit(rng, n) * np.linalg.norm(x, axis=1, keepdims=True)
            row = shape(y, 24)
            row["empty"] = float(np.mean(interior(y)[0] > (24 / 36000) ** (1 / 3)))
            info["null"].append(row)
            if rep == 0 and key == "V7":
                np.save(vdir / "Null.xyz.npy", y)
        if key in ["V3", "V4", "V5", "V6", "V7"]:
            intrinsic(key)
        info["elapsed_s"] = time.monotonic() - t
        (vdir / (key + ".space.json")).write_text(json.dumps(info, indent=2))
        print(key, info["scales"][1], round(info["elapsed_s"], 2), flush=True)
    assert np.array_equal(coords("V6"), coords("V7"))


if __name__ == "__main__":
    main()
