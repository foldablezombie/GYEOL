"""A common past-only destination prior. No outer labels in grammar search or slope fitting."""

from data_n import HERE, frames
from archive import compress
import numpy as np, sys, json, struct
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize_scalar
from pathlib import Path

sys.path.insert(0, str(HERE.parent / "activation"))
from law_m import metrics, I, queries, unpack, cdf, NORM, LOW
from tune import load

KEYS = ["N" + str(i) for i in range(8)] + ["M2", "M6", "M7"]


def fit(S, base, train, sample):
    mapping = np.full(10000, -1)
    mapping[sample] = np.arange(len(sample))
    rows = mapping[train[:, 0]]
    y = train[rows >= 0, 1]
    ix = rows[rows >= 0]
    X = S[-len(sample) :].astype(float)
    logbase = np.log(base, where=base > 0, out=np.full_like(base, -np.inf))
    X[np.arange(len(sample)), sample] = 0

    def loss(beta):
        z = logbase + beta * X
        z[np.arange(len(sample)), sample] = -np.inf
        return (logsumexp(z, axis=1)[ix] - z[ix, y]).sum()

    result = minimize_scalar(loss, bounds=(0, 128), method="bounded")
    assert result.success
    return float(result.x)


def forecast(base, s, beta):
    return softmax(
        np.log(base, where=base > 0, out=np.full_like(base, -np.inf)) + beta * s.astype(float), axis=1
    )


def mix(a, b, when, ix, reveal):
    out = np.empty_like(a)
    weights = []
    logw = np.zeros(2)
    for m in np.unique(when):
        src = np.flatnonzero(when == m)
        e = np.flatnonzero(when[ix] == m)
        w = softmax(logw)
        weights.append(float(w[1]))
        out[src] = w[0] * a[src] + w[1] * b[src]
        y = reveal(e, out[src], np.searchsorted(src, ix[e]))
        logw += np.array([np.log(v[ix[e], y]).sum() for v in [a, b]])
    return out, weights


def verify(path, rule, q, month, a, b):
    _, u, ix, z = unpack(path, rule, 10000)
    assert np.array_equal(q, u)
    ptr = 8
    state = struct.unpack_from("<Q", z)[0]
    y = np.empty(len(ix), int)

    def reveal(e, p, local):
        nonlocal ptr, state
        tab = cdf(p)
        for i, row in zip(e, local):
            j = state & (NORM - 1)
            v = tab[row]
            k = int(np.searchsorted(v, j, "right")) - 1
            state = int(v[k + 1] - v[k]) * (state // NORM) + j - int(v[k])
            while state < LOW:
                state = (state << 8) + z[ptr]
                ptr += 1
            y[i] = k
        return y[e]

    if b is None:
        for m in np.unique(month):
            src = np.flatnonzero(month == m)
            e = np.flatnonzero(month[ix] == m)
            reveal(e, a[src], np.searchsorted(src, ix[e]))
    else:
        mix(a, b, month, ix, reveal)
    assert state == LOW and ptr == len(z)
    return np.c_[u[ix], y]


def main(d, b):
    g, h, _ = load(d / "arxiv-t1/base/strict/time")
    y, q, ix, n = queries(g)
    base = g.base
    sample = np.load(b / "calib.npy")
    idx = np.searchsorted(np.flatnonzero(~g.eligible), q)
    m = d / "arxiv-m1/strict/time"
    month = np.load(m / "clock.npy")[q]
    order = np.argsort(month[ix], kind="stable")
    past = json.loads((HERE.parent / "activation/results/strict.json").read_text())
    basis = []
    I.H.projection(g, q, np.load(m / "B.npy"), basis)
    scores = {}
    views = {}
    weights = []
    docs = list(frames(b / "input"))

    def terms(i):
        s = np.load(b / f"input{i}.npy", mmap_mode="r")
        scale = fit(s, base, g.arcs, sample)
        # Charge only a shared model ID. The slope is reconstructed on training arcs.
        return forecast(base, s[idx], scale), scale

    def rerank(p):
        # Only the observed masked text enters this permutation. Keep the calibrated mass.
        out = p.copy()
        for src, row in zip(q, out):
            ids = np.argsort(-row, kind="stable")[:4]
            by_cost = sorted(ids, key=lambda j: len(compress(docs[src], docs[j])))
            row[by_cost] = row[ids]
        return out

    for tag in [
        "N0",
        "N1",
        "N2",
        "N3",
        "N4",
        "residual",
        "N5",
        "fisher",
        "fixed",
        "N6",
        "N7",
        "M2",
        "M6",
        "M7",
    ]:
        beta = None
        if tag.startswith("M"):
            p = np.load(b / ("input" + tag + ".npy"), mmap_mode="r")[idx]
            row = past["scores"][tag].copy()
        else:
            second = None
            if tag in ("N6", "N7"):
                first, second = residual, fisher
                p, weights = mix(first, second, month, ix, lambda e, *_: y[e, 1])
            elif tag == "fixed":
                p = (residual + fisher) / 2
            elif tag == "N5":
                p = residual = rerank(raw)
            elif tag == "fisher":
                tmp, beta = terms(6)
                p = fisher = rerank(tmp)
            elif tag == "residual":
                p, beta = terms(5)
                raw = p
            else:
                p, beta = terms(int(tag[1]))
            rule = struct.pack(
                "<BHHH",
                200
                + ["N0", "N1", "N2", "N3", "N4", "residual", "N5", "fisher", "fixed", "N6"].index(
                    "N6" if tag == "N7" else tag
                ),
                384,
                192,
                4,
            )
            path = b / (tag + ".jc")
            row = I.archive(path, 42, rule, p, y[order], ix[order])
            np.testing.assert_array_equal(
                verify(path, rule, q, month, first if second is not None else p, second), y
            )
            row.update(beta=beta, gpu_ms=None)
        assert np.allclose(p.sum(1), 1) and (p[:, ~g.eligible] == 0).all()
        per = np.stack([metrics(v, y[ix == i, 1]) for i, v in enumerate(p)])
        if tag.startswith("M"):
            np.testing.assert_allclose(per, np.load(m / (tag + ".per.npy")), rtol=0, atol=1e-11)
        np.save(b / (tag + ".per.npy"), per)
        row.update(
            r10=per[:, 0].mean(), mrr=per[:, 1].mean(), event_bits=np.average(per[:, 2], weights=n)
        )
        scores[tag] = row
        print(tag, row["archive_B"], row["r10"], row["event_bits"], beta, flush=True)
        if tag in KEYS:
            rec = I.H.prediction(p, q, ix, y, row)
            rec["points"] = I.H.projection(g, q, p, basis)
            views[tag] = rec
    assert (b / "N6.jc").read_bytes() == (b / "N7.jc").read_bytes() and views["N6"] == views["N7"]
    (b / "cite.json").write_text(json.dumps(dict(scores=scores, weights=weights)))
    (b / "maps.json").write_text(json.dumps(dict(test=y.tolist(), runs=views)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
