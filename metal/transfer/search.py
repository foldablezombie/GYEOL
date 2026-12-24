"""All fits use only reference documents. Holdouts never enter vocabulary, statistics or graph."""

from pathlib import Path
import sys, json, time, subprocess
import numpy as np
from scipy import sparse as sp
from data_n import frames, put
from score import gpu, matrix
from prepare import ROOT

clock = time.perf_counter


def timed(start):
    return round(clock() - start, 5)


def profile(x):
    # Character shapes, no tokens or journal/field identifiers.
    c = np.frombuffer(x.translate(SHAPE), "u1")
    h = np.bincount(10 * c[:-1] + c[1:], minlength=100).astype("f")
    return np.sqrt(h / max(h.sum(), 1))


SHAPE = bytes(
    (
        0
        if 97 <= i <= 122
        else (
            1
            if 65 <= i <= 90
            else (
                2
                if 48 <= i <= 57
                else (
                    3
                    if i == 32
                    else (
                        4
                        if i == 10
                        else (
                            5
                            if i in b".,;:"
                            else (
                                6 if i in b"()[]{}" else 7 if i >= 128 else 8 if i in b"+-=/" else 9
                            )
                        )
                    )
                )
            )
        )
    )
    for i in range(256)
)


def styles(X, p):
    # Deterministic, balanced splits on high variance shape axes. Fit cutpoints on history.
    labels = np.zeros(len(X), int)
    for level in range(3):
        for j in range(2**level):
            rows = labels == j
            train = X[:p][rows[:p]]
            if len(train) < 2:
                continue
            col = train.var(0).argmax()
            labels[rows & (X[:, col] > np.median(train[:, col]))] += 2**level
    return labels


def counts(b, kind, frozen):
    ind, j, x = matrix(b, "input", "." + kind)
    if kind == "auto":
        j = j - 65536
    width = (473196 if frozen else int(j.max()) + 1) if kind == "auto" else 65536
    return sp.csr_matrix((x, j, ind), shape=(len(ind) - 1, width))


def weights(x, p, mode, style=None, prior=None):
    if prior is None:
        train = x[:p]
        df = train.getnnz(axis=0)
        n = p
    else:
        df, mass = prior
        n = 8467
    idf = np.log((1 + n) / (1.0 + df))
    idf[df == 0] = 0
    if mode == 6:
        bg = [mass / mass.sum()]
    if mode == 4:
        bg = []
        for j in range(8):
            m = np.asarray(train[style[:p] == j].sum(0)).ravel()
            bg.append(m / max(1, m.sum()))
    vals = np.zeros_like(x.data)
    for i in range(x.shape[0]):
        sl = slice(*x.indptr[i : i + 2])
        j = x.indices[sl]
        f = x.data[sl]
        if mode in (4, 6):
            mu = bg[style[i] if mode == 4 else 0][j] * f.sum()
            gain = np.maximum(f * np.log(f / np.maximum(mu, 1e-30)) - f + mu, 0) * (f > mu)
            if mode == 4:
                gain[mu == 0] = 0
            v = (gain if mode == 6 else np.log1p(gain)) * idf[j]
        else:
            v = np.log1p(f) * idf[j]
        if len(v) > 192:
            v[np.argsort(-v, kind="stable")[192:]] = 0
        vals[sl] = v / max(1.0e-20, v.sum() if mode == 6 else np.linalg.norm(v))
    z = sp.csr_matrix((vals, x.indices.copy(), x.indptr.copy()), shape=x.shape)
    z.eliminate_zeros()
    return z


def graph(b, z, ok):
    # A relation is itself a coordinate. Re-encode each paper by its 32 strongest relations.
    rows = []
    stats = []
    p = ok.sum()
    for batch in np.array_split(np.arange(len(ok)), int(np.ceil(len(ok) / 2400))):
        a, t = gpu(b, z, batch, ok, 0)
        stats.append(t)
        a[np.arange(len(batch)), batch] = 0
        for i in range(len(batch)):
            j = top(a[i, :p], 32)
            rows.append((j, a[i, j]))
    ids = np.stack([x for x, v in rows])
    s = np.stack([v for x, v in rows])
    u = sp.csr_matrix((s.ravel(), ids.ravel(), np.arange(len(ok) + 1) * 32), shape=(len(ok), p))
    u.eliminate_zeros()
    u.sort_indices()
    return u, stats


def top(x, k):
    m = np.partition(x, -k)[-k]
    j = np.r_[np.flatnonzero(x > m), np.flatnonzero(x == m)[: k - np.sum(x > m)]]
    return j[np.lexsort((j, -x[j]))]


def norm(x, degree):
    s = np.asarray(x.power(degree).sum(1)).ravel() ** (1 / degree)
    return (sp.diags(1 / np.maximum(1.0e-20, s)) @ x).tocsr()


def main(b, n, fold):
    start = clock()
    rows = json.loads((b / "rows.json").read_bytes())
    select = np.array(
        [i for i, r in enumerate(rows) if fold < 0 or (r["group"] == fold) == bool(r["epoch"])]
    )
    ok = select < 9600
    p = int(ok.sum())
    q = np.flatnonzero(~ok)
    out = b / ("all" if fold < 0 else f"omit{fold}")
    out.mkdir(exist_ok=True)
    base = b
    b = out
    for fn in ("grammar", "slots", "score", "body", "tok.npz", "auto.npz"):
        dest = b / fn
        if not dest.exists():
            dest.symlink_to("../" + fn)
    ok.astype("u1").tofile(b / "past")
    np.save(out / "ids.npy", select)
    profiles = []
    with (b / "input").open("wb") as f:
        for i, x in enumerate(frames(b / "body")):
            if i not in select:
                continue
            # Eight evenly spaced windows spanning the visible text.
            if len(x) > 8192:
                x = b"".join(x[j : j + 1024] for j in np.linspace(0, len(x) - 1024, 8, dtype=int))
            put(f, x)
            profiles.append(profile(x))
    X = np.stack(profiles)
    labels = styles(X, p)
    # Use einsum to avoid stale Accelerate floating-point flags.
    shape_scores = np.einsum("ij,kj->ik", X[q], X[:p])
    assert np.all(np.isfinite(shape_scores)) and shape_scores.max() <= 1.00001
    style = np.argmax(shape_scores, axis=1)
    np.save(out / "style.npy", select[style])
    summary = {"input_s": timed(start), "groups": np.bincount(labels[:p]).tolist()}

    def retrieve(tag, z, mode, build):
        t = clock()
        scores, stat = gpu(b, z, q, ok, 2 if mode else 0, 5 if fold == -1 else 0)
        if fold < 0:
            stat["median_ms"] = float(np.median(stat["trials"][int(mode == 2)]))
        stat.update(feature_s=build, query_s=timed(t), empty=int((scores.max(1) == 0).sum()))
        summary[tag] = stat
        if fold < 0 and tag != "O7":
            sp.save_npz(b / (tag + ".features.npz"), z, compressed=False)
        print(
            out.name,
            tag,
            stat.get("median_ms", stat["ms"]),
            stat["abs_error"],
            stat["empty"],
            flush=True,
        )
        ids = np.stack([top(v[:p], 10) for v in scores])
        # Preserve all scores locally for exact ranks, ties and diagnostic maps.
        np.save(out / (tag + ".top.npy"), select[ids])
        if tag == "O7":
            assert np.array_equal(scores[:, :p], np.load(out / "O6.npy", mmap_mode="r"))
        np.save(out / (tag + ".npy"), scores[:, :p])

    for frozen in (True, False):
        if frozen and fold >= 0:
            # No re-fitting or competition-dependent weights in O0/O1.
            for tag in ("O0", "O1"):
                scores = np.load(base / "all" / (tag + ".npy"), mmap_mode="r")[
                    np.ix_(select[q] - 9600, select[:p])
                ]
                np.save(out / (tag + ".npy"), scores)
                np.save(out / (tag + ".top.npy"), select[np.stack([top(v, 10) for v in scores])])
            continue
        start_model = clock()
        for cmd in ("grammar", "slots"):
            t = clock()
            subprocess.run([b / cmd, b, str(len(ok))] + ([n] if frozen else []), check=True)
            summary[("frozen_" if frozen else "") + cmd + "_s"] = timed(t)
        if not frozen:
            for key in ("grammar", "slots"):
                with (b / (key + ".tsv")).open() as f:
                    summary[key] = sum(1 for line in f)
        x = counts(b, "tok", frozen)
        syntax = timed(start_model)
        if frozen:
            a = np.load(b / "tok.npz")
            c = np.load(b / "auto.npz")
            prior = (a["df"], a["mass"])
        else:
            prior = None
        t = clock()
        z = weights(x, p, 2, prior=prior)
        retrieve(
            "O0" if frozen else "O2",
            z,
            0,
            syntax - summary[("frozen_" if frozen else "") + "slots_s"] + timed(t),
        )
        del z
        t = clock()
        x = sp.hstack((x, counts(b, "auto", frozen)), format="csr")
        syntax += timed(t)
        if frozen:
            t = clock()
            z = weights(x, p, 6, prior=tuple(np.r_[a[k], c[k]] for k in ("df", "mass")))
            retrieve("O1", z, 1, syntax + timed(t))
            del z, x
        else:
            t = clock()
            z = weights(x, p, 3)
            retrieve("O3", z, 0, syntax + timed(t))
            del z
            t = clock()
            z = weights(x, p, 4, labels)
            del x
            feature = syntax + timed(t)
            retrieve("O4", z, 0, feature)
            t = clock()
            u, summary["relation_batches"] = graph(b, z, ok)
            del z
            feature += timed(t)
            if fold < 0:
                sp.save_npz(out / "relations.npz", u)
            for i in (5, 6, 7):
                t = clock()
                z = norm(u, 2 if i == 5 else 1)
                retrieve(f"O{i}", z, i - 5, feature + timed(t))
    summary["total_s"] = timed(start)
    (out / "timing.json").write_text(json.dumps(summary, default=int))


if __name__ == "__main__":
    for fold in sys.argv[3:]:
        main(Path(sys.argv[1]), Path(sys.argv[2]), int(fold))
