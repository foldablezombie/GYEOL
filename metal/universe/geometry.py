from rank import *
from scipy.sparse.linalg import eigsh
import time


def graph(tag):
    if tag == "Pool":
        return ids, mask.astype(float)
    if tag == "O2":
        z = np.load(u / "o2.npz")
        return z["ids"], z["score"]
    return ids, score(tag)


def project(j, w, shuffle=None):
    # Display only. Neither source nor field labels enter the graph or eigensolver.
    if shuffle is not None:
        j = j.copy()
        for t in np.unique(year):
            loc = np.flatnonzero(year == t)
            for col in range(j.shape[1]):
                valid = loc[w[loc, col] > 0]
                j[valid, col] = shuffle.permutation(j[valid, col])
    i, k = np.nonzero(w > 0)
    z = sp.csr_matrix((w[i, k].astype(float), (i, j[i, k])), shape=(n, n))
    a = z + z.T
    inv = sp.diags(1 / np.sqrt(np.maximum(np.asarray(a.sum(1)).ravel(), 1.0e-16)))
    D = (inv @ a @ inv).tocsr()
    values, basis = eigsh(
        D, k=4, which="LA", tol=1e-7, v0=np.random.default_rng(42).normal(size=n)
    )
    x = inv @ basis[:, -2::-1]
    x *= np.sign(x[np.argmax(abs(x), axis=0), np.arange(3)])
    assert np.all(np.isfinite(x))
    return x, values, int(np.sum(a.getnnz(1) == 0))


def labels():
    fields = {
        x["pmc"]: x["group"] for x in json.loads((d / "oa-o1/rows.json").read_bytes())
    }
    cats = {
        ("ax:" + x[0]): x[1].split(".")[0]
        for x in json.loads((d / "arxiv-pred/viewer/papers.json").read_bytes())
    }
    rows = json.loads((d / "multi-p1/rows.json").read_bytes())
    names = sorted(set(cats.values()))
    pm = np.array([fields.get(r["uid"], -1) for r in rows])
    ax = np.array(
        [names.index(cats[r["uid"]]) if r["uid"] in cats else -1 for r in rows]
    )
    print(
        "labels", (pm >= 0).sum(), (ax >= 0).sum(), len(fields), len(cats), flush=True
    )
    assert (pm >= 0).sum() == 12000 and (ax >= 0).sum() == 10000
    return pm, ax, names


def same(x, y):
    z = x[y >= 0]
    lab = y[y >= 0]
    near = cKDTree(z).query(z, k=11)[1]
    # Exclude self, including coincident points.
    idx = np.where(near == np.arange(len(z))[:, None], np.inf, np.arange(11))
    near = np.take_along_axis(near, idx.argsort(axis=1)[:, :10], 1)
    rate = (lab[near] == lab[:, None]).mean(1)
    return [rate.mean()] + [rate[lab == k].mean() for k in range(lab.max() + 1)]


def fit():
    pm, ax, names = labels()
    report = {}
    for key in ["U0", "U1", "U2", "U3", "U4", "U5", "U6", "U7", "O2", "mera2", "Pool"]:
        tick = time.monotonic()
        vals = []
        empty = 0
        if key == "U0":
            x = np.load(d / "multi-q1/points.npy").astype(float)
        elif key == "mera2":
            x = mera()
        else:
            x, vals, empty = project(*graph(key))
        dt = time.monotonic() - tick
        x = x - np.median(x, 0)
        x /= np.quantile(np.linalg.norm(x, axis=1), 0.9)
        np.save(u / (key + ".xyz.npy"), x)
        report[key] = dict(
            pmc=same(x, pm), arxiv=same(x, ax), eig=list(vals), empty=empty, seconds=dt
        )
        print(
            key,
            round(dt, 2),
            report[key]["pmc"][0],
            report[key]["arxiv"][0],
            np.round(vals, 3),
            empty,
            np.max(abs(x)),
            flush=True,
        )
    assert np.array_equal(np.load(u / "U6.xyz.npy"), np.load(u / "U7.xyz.npy"))
    (u / "fields.json").write_text(json.dumps(report))


if __name__ == "__main__":
    fit()
