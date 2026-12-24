import json, sys, struct, time, subprocess
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from data_n import frames, HERE


def matrix(b, name, kind):
    def read(file):
        indices = []
        data = []
        ptr = [0]
        for doc in frames(file):
            x = np.frombuffer(doc, "u1" if kind == "" else "<u4")
            k, c = np.unique(x, return_counts=True)
            indices.append(k)
            data.append(c.astype("f"))
            ptr.append(ptr[-1] + len(k))
        return np.array(ptr), np.concatenate(indices), np.concatenate(data)

    if name == "early":
        if kind == ".local":
            raise RuntimeError("early rows need common mapping")
        return read(b / ("unseen" + kind))
    return read(b / (name + kind))


def sources(b, kind):
    arr = [matrix(b, x, kind) for x in ("input", "unseen", "raw")]
    if kind == ".local":
        # Masses are still computed from training documents only.
        codes = np.unique(np.concatenate([a[1] for a in arr]))
        arr = [(p, np.searchsorted(codes, k), c) for p, k, c in arr]
    width = max(int(k.max()) for p, k, c in arr) + 1
    return [sp.csr_matrix((c, k, p), shape=(len(p) - 1, width)) for p, k, c in arr]


def features(x, ok, mode):
    A = x[ok]
    df = A.getnnz(axis=0)
    bg = np.asarray(A.sum(0)).ravel() / A.sum()
    inv = np.log((1 + ok.sum()) / (1.0 + df))
    s = np.empty_like(x.data)
    for j in range(x.shape[0]):
        a = slice(*x.indptr[j : j + 2])
        ids = x.indices[a]
        f = x.data[a]
        w = inv[ids]
        if mode >= 5:
            mu = bg[ids] * f.sum()
            gain = np.maximum(f * np.log(f / np.maximum(mu, 1e-30)) - f + mu, 0.0) * (f > mu)
            v = gain * w
            if mode == 5:
                v = np.log1p(gain) * w
        elif mode == 0:
            v = f
        else:
            v = np.log1p(f) * w
        v[df[ids] == 0] = 0
        if len(v) > 192:
            v[np.argsort(-v, kind="stable")[192:]] = 0
        s[a] = v / max(1.0e-20, v.sum() if mode == 6 else np.linalg.norm(v))
    Z = sp.csr_matrix((s, x.indices.copy(), x.indptr.copy()), shape=x.shape)
    Z.eliminate_zeros()
    Z.sort_indices()
    return Z, int((df > 0).sum())


def gpu(b, Z, q, ok, mode, reps=0):
    t = time.perf_counter()
    # Post each source only to eligible targets. Additional sources are stored after postings.
    width = Z.shape[0]
    A = sp.diags(ok.astype("f")).dot(Z).tocsc()
    Q = Z[q].tocsr()
    ids = Q.indices
    n = A.nnz + Q.nnz
    jobs = np.stack(
        (
            np.repeat(np.arange(len(q)) * width, np.diff(Q.indptr)),
            A.indptr[ids],
            A.indptr[ids + 1],
            A.nnz + np.arange(Q.nnz),
        ),
        1,
    ).astype("<u4")
    with (b / "query").open("wb") as f:
        f.write(struct.pack("<6I", n, len(jobs), len(q), width, mode, reps))
        for v in (jobs, A.indices, np.zeros(Q.nnz, "i"), A.data, Q.data):
            v.tofile(f)
    data = subprocess.check_output(
        [b / "score", HERE / "score.metal", b / "query", b / "similarity"], text=True
    ).splitlines()
    scores = np.fromfile(b / "similarity", "<u4").reshape(len(q), width).astype("f") / (2.0**24)
    elapsed = time.perf_counter() - t
    dev, buf = data[0].split(",")
    timing = np.array([s.split(",") for s in data[1:]], float)
    ops = np.sum(A.indptr[ids + 1] - A.indptr[ids])
    stats = dict(
        device=dev,
        buffer_B=int(buf),
        ms=timing[0, 2],
        wall=elapsed,
        entries=n,
        ops=int(ops),
        dimensions=Z.shape[1],
        support=Z.nnz,
    )
    if reps:
        stats["trials"] = [
            timing[(timing[:, 0] > 0) & (timing[:, 1] == m), 2].tolist() for m in [1, 2]
        ]
        if not mode:
            stats["trials"] = [timing[timing[:, 0] > 0, 2].tolist()]
    # Independent CPU cross-check against sampled rows.
    u = np.unique(np.linspace(0, len(q) - 1, 13, dtype=int))
    R = Z.astype("d")
    R = R.sqrt() if mode else R
    gold = (R[q[u]] @ R[ok].T).toarray()
    stats["abs_error"] = float(np.max(abs(scores[u][:, ok] - gold)))
    assert stats["abs_error"] < 1e-5 and not scores[:, ~ok].any()
    return scores, stats


def main(d, b, start):
    folder = d / "arxiv-t1/base/strict/time"
    ok = np.load(folder / "eligible.npy")
    query = np.flatnonzero(~ok)
    train = np.loadtxt(folder / "arcs.tsv", int)
    sample = np.random.default_rng(391).permutation(np.unique(train[:, 0]))[:384]
    np.save(b / "calib.npy", sample)
    # Prefix rows and entire rows share exactly the same past.
    for i in range(start, 7):
        if i == 4 or (i >= 5 and i == start):
            ext = sources(b, ".auto")
        if i < 3 or (i == start and i >= 3):
            body = sources(b, ["", ".local", ".tok"][min(i, 2)])
        if i == 3:
            ext = sources(b, ".fixed")
        for j, name in enumerate(["input", "unseen", "raw"]):

            def channel(xs):
                if j == 1:
                    order = np.empty(10000, int)
                    order[ok] = np.flatnonzero(ok)
                    order[~ok] = 10000 + np.arange(len(query))
                    return sp.vstack([xs[0], xs[1]], format="csr")[order]
                return xs[j]

            X = channel(body)
            if i >= 3:
                X = sp.hstack((X, channel(ext)), format="csr")
            Z, dim = features(X, ok, i)
            del X
            q = np.r_[query, sample] if name == "input" else query
            scores, stats = gpu(b, Z, q, ok, 1 if i == 6 else 0)
            stats.update(input_dim=dim, used=int((Z[ok].getnnz(axis=0) > 0).sum()))
            if i == 6:
                score7, stats7 = gpu(b, Z, q, ok, 2)
                assert np.array_equal(scores, score7)
                stats["shared"] = stats7
                if name == "input":
                    y = np.loadtxt(folder / "test.tsv", int)
                    qc = np.unique(y[:, 0])
                    verify, bench = gpu(b, Z, qc, ok, 2, 9)
                    assert np.array_equal(scores[np.searchsorted(query, qc)], verify)
                    stats["benchmark"] = bench
            print(i, name, dim, stats["used"], stats["ms"], stats["ops"], flush=True)
            np.save(b / f"{name}{i}.npy", scores)
            (b / f"{name}{i}.json").write_text(json.dumps(stats, default=int))
            del scores, Z


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
