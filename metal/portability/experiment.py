"""Historical fits for nine rankers. No reference labels enter the model."""

import json, struct, sys, subprocess, re, time
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from data_n import frames, put
from search import profile, styles, weights, norm, counts
from archive import compress
from corpus import YEAR

ROOT = Path(__file__).resolve().parent
MODELS = ["O2"] + ["P" + str(j) for j in range(8)]
clock = time.perf_counter


def gpu(h, b, z, groups, p, start, mode, reps):
    tick = clock()
    n, axes = z.shape
    if mode == 3:
        nz = entries = 0
        arrays = [z]
        ops = (n - start) * p * 100
    else:
        a = z[:p].tocsc()
        q = z[start:].tocsr()
        nz = a.nnz
        entries = q.nnz
        arrays = [a.indptr, np.pad(q.indptr, (start, 0)), q.indices, a.indices, a.data, q.data]
        ops = int(np.diff(a.indptr)[q.indices].sum())
    with (b / "query").open("wb") as f:
        f.write(struct.pack("<8I", n, p, start, mode, axes, nz, entries, reps))
        groups.astype("<u4").tofile(f)
        for x in arrays:
            np.asarray(x, dtype="<f4" if x.dtype.kind == "f" else "<u4").tofile(f)
    result = subprocess.check_output(
        [
            h / "retrieve",
            ROOT.parent / "emergence/score.metal",
            ROOT / "shape.metal",
            b / "query",
            b / "neighbors",
        ],
        text=True,
    ).splitlines()
    dev, buf = result[0].split(",")
    times = np.array([s.split() for s in result[1:]], float)
    trials = times.sum(1).tolist()
    data = np.fromfile(b / "neighbors", "<u4").reshape(n - start, 42, 2)
    (b / "query").unlink()
    (b / "neighbors").unlink()
    elapsed = clock() - tick
    idx = data[:, :, 0].astype("i")
    val = data[:, :, 1].astype("f") / 2**24
    idx[val == 0] = -1
    # Check ranked values as well as maxima on both candidate sets.
    pick = np.linspace(0, n - start - 1, min(n - start, 17), dtype=int)
    u = z.astype(float)
    if mode in [1, 2]:
        u.data = np.sqrt(u.data)
    if mode == 3:
        ref = np.einsum("ij,kj->ik", u[pick + start], u[:p])
    else:
        ref = (u[pick + start] @ u[:p].T).toarray()
    err = 0.0
    for d, row in zip(pick, ref):
        if d + start < p:
            row[d + start] = 0
        for a, k in [(0, 32), (32, 10)]:
            if a:
                row[groups[:p] == groups[d + start]] = 0
            ids = idx[d, a : a + k]
            v = val[d, a : a + k]
            err = max(
                err,
                np.max(abs(v - np.sort(row)[-k:][::-1])),
                np.max(abs(v - np.where(ids >= 0, row[ids], 0))),
            )
    assert err < 1e-5, (err, mode)
    return (
        idx,
        val,
        dict(
            device=dev,
            buffer_B=int(buf),
            trials_ms=trials,
            source_ms=np.median(times[1:] if reps else times, axis=0).tolist(),
            ms=float(np.median(trials[1:] or trials)),
            wall_s=elapsed,
            max_err=float(err),
            products=ops,
            axes=axes,
            empty=int((idx[:, 0] < 0).sum()),
            roots=entries + nz if mode == 2 else (entries + ops if mode == 1 else 0),
        ),
    )


def choose_prefix(samples, p, ranks):
    choices = []
    for d, row in enumerate(ranks):
        x = samples[p + d]
        costs = {j: len(compress(x, samples[j])) if j >= 0 else np.inf for j in row[:, 0]}
        choices.append(np.argmin([costs[j] for j in row[:, 0]]))
    return ranks[np.arange(len(choices)), choices], np.bincount(choices, minlength=5).tolist()


def run(h, fold):
    begin = clock()
    b = h / ("mix" if fold < 0 else "omit" + str(fold))
    b.mkdir(exist_ok=True)
    rows = json.loads((h / "rows.json").read_bytes())
    group = np.array([r["g"] for r in rows])
    past = np.array([r["year"] <= YEAR for r in rows])
    keep = np.ones(len(rows), bool) if fold < 0 else (past != (group == fold))
    ids = np.flatnonzero(keep)
    g = group[ids]
    p = int(past[ids].sum())
    assert past[ids[:p]].all() and not past[ids[p:]].any()
    if fold >= 0:
        assert (g[:p] != fold).all() and (g[p:] == fold).all()
    np.save(b / "ids.npy", ids)
    past[ids].astype("u1").tofile(b / "past")
    samples = []
    for i, x in enumerate(frames(h / "prefix")):
        if keep[i]:
            if len(x) > 8192:
                x = b"".join(x[j : j + 1024] for j in np.linspace(0, len(x) - 1024, 8, dtype=int))
            samples.append(x)
    assert len(samples) == len(ids)
    info = dict(train=p, test=len(ids) - p, read_s=clock() - begin)

    def grammar(name, stream):
        tick = clock()
        with (b / "input").open("wb") as f:
            for x in stream:
                put(f, x or b" ")
        subprocess.run([h / "grammar", b, str(len(ids))], check=True)
        (b / "grammar.tsv").replace(b / (name + ".tsv"))
        x = counts(b, "tok", False)
        for a in ["input", "input.tok", "input.local"]:
            (b / a).unlink()
        info[name + "_s"] = clock() - tick
        return x

    results = {}

    def rank(name, z, mode, tick, graph=False):
        build = clock() - tick
        start = 0 if graph else p
        idx, v, stat = gpu(h, b, z, g, p, start, mode, 5 if fold < 0 and mode in [1, 2] else 0)
        stat["features_s"] = build
        info[name] = stat
        results[name] = idx[p - start :, :].copy()
        print(b.name, name, round(stat["ms"], 3), stat["max_err"], stat["empty"], flush=True)
        if graph:
            a = sp.csr_matrix(
                (
                    v[:, :32].ravel(),
                    idx[:, :32].clip(min=0).ravel(),
                    np.arange(0, 32 * len(ids) + 1, 32),
                ),
                shape=(len(ids), p),
            )
            a.eliminate_zeros()
            a.sort_indices()
            return a
        if mode in (1, 2):
            return v

    tick = clock()
    shapes = np.stack([profile(x) for x in samples])
    rank("P0", shapes, 3, tick)
    raw = grammar("original", samples)
    tick = clock()
    rank("O2", weights(raw, p, 2), 0, tick)
    del raw
    x = grammar(
        "plain", (re.sub(rb"[\x00-@\x5b-\x60\x7b-\x7f]+", b" ", s.lower()) for s in samples)
    )
    tick = clock()
    rank("P1", weights(x, p, 2), 0, tick)
    tick = clock()
    rank("P2", weights(x, p, 4, np.zeros(len(ids), int)), 0, tick)
    tick = clock()
    labels = styles(shapes, p)
    graph = rank("P3", weights(x, p, 4, labels), 0, tick, True)
    del x
    if fold < 0:
        sp.save_npz(b / "relations.npz", graph)
    tick = clock()
    ranks = np.stack([results[k] for k in MODELS[:5]], 1)
    route, counts1 = choose_prefix(samples, p, ranks[:, :, :10])
    cross, counts2 = choose_prefix(samples, p, ranks[:, :, 32:]) if fold < 0 else (route, counts1)
    results["P4"] = np.concatenate((route, np.full((len(route), 22), -1), cross), 1)
    info["P4"] = dict(
        features_s=clock() - tick,
        choices=counts1,
        cross_choices=counts2,
        ms=0.0,
        wall_s=0.0,
        products=0,
        buffer_B=0,
        max_err=0.0,
        roots=0,
    )
    tick = clock()
    rank("P5", norm(graph, 2), 0, tick)
    tick = clock()
    v = rank("P6", norm(graph, 1), 1, tick)
    tick = clock()
    w = rank("P7", norm(graph, 1), 2, tick)
    assert np.array_equal(v, w) and np.array_equal(results["P6"], results["P7"])

    def export(a):
        top = np.stack([results[k][:, a : a + 10] for k in MODELS], 1)
        assert np.all(top < p)
        return np.where(top >= 0, ids[top], -1).astype("i")

    np.save(b / "top.npy", export(0))
    if fold < 0:
        np.save(b / "cross.npy", export(32))
    info["total_s"] = clock() - begin
    (b / "timing.json").write_text(json.dumps(info, indent=2))
    print("complete", b, info["total_s"], flush=True)


if __name__ == "__main__":
    for fold in map(int, sys.argv[2:]):
        run(Path(sys.argv[1]), fold)
