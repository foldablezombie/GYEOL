"""Open outer test sets after selection. Use identical candidate masks and tie rules."""

from pathlib import Path
from collections import defaultdict
import sys, struct, csv, time
import numpy as np
import zstandard as zs
from arms import Experiment, ARMS
from setup_data import save, SEEDS
from model import Arithmetic, levels, probs
from evaluate import metal, metrics
from codec import encode, decode, NORM


def legacy(exp, q, mask, seed, name, x, verify):
    g = exp.g
    a = (
        None
        if name == "mera2"
        else Arithmetic(exp.legacy, seed, "text" if name == "B" else "graph")
    )
    w = np.tile(exp.legacy.deg + 0.5, (len(q), 1))
    if a:
        factor = a.w[levels(a.all[q], a.all, a.mode, a.cap)]
        if not a.mode:
            factor[:, g.local < 0] = 1
            factor[g.local[q] < 0] = 1
        w *= factor
    w[np.arange(len(q)), q] = 0
    active = g.active
    prob = probs(a.base if a else exp.legacy.unweighted, x[active])
    for r, i in enumerate(g.local[q]):
        if i >= 0:
            w[r, active] = prob[i] * w[r, active].sum()
    w[mask] = 0
    w /= w.sum(axis=1, keepdims=True)
    if not verify:
        return w, {}
    gpu, seconds, wall = metal(exp.d, exp.legacy, q, g.local, a, x[active])
    gpu = gpu.astype(float)
    gpu[mask] = 0
    gpu /= gpu.sum(axis=1, keepdims=True)
    error = float(abs(gpu - w).max())
    assert error < 2.0e-5, error
    buf = g.n * 24 + (len(a.w) if a else 1) * 4 + len(q) * (4 + g.n * 5)
    return w, dict(score_gpu=seconds, score_wall=wall, score_bytes=buf, score_error=error)


def predict(exp, seed, name, q, verify):
    tr, x = exp.get(seed, name)
    mask = exp.g.mask(q)
    if tr is None:
        return legacy(exp, q, mask, seed, name, x, verify)
    if not verify:
        return tr.cpu(q, mask, x), {}
    return tr.gpu(q, mask, x, exp.d / str(seed) / ("score_" + name))


def cdf(p):
    n = p.shape[1]
    result = np.empty((len(p), n + 1), dtype="<i4")
    result[:, 0] = 0
    result[:, 1:] = np.cumsum(p, axis=1) * (NORM - n)
    result[:, 1:] += np.arange(1, n + 1, dtype="<i4")
    result[:, -1] = NORM
    assert np.all(np.diff(result, axis=1) > 0)
    return result


# The receiver shares the trained checkpoint. Only queries, counts and the
# conditional target stream cross the wire. No test labels needed to decode.
HEADER = struct.Struct("<4sBBI")


def archive(exp, seed, name, q, y, p):
    freq = np.bincount(y[:, 0], minlength=exp.g.n)
    side = zs.ZstdCompressor(level=3).compress(freq.astype("<u2").tobytes())
    tail = encode(cdf(p), np.searchsorted(q, y[:, 0]), y[:, 1])
    data = HEADER.pack(b"PDC1", seed, ARMS.index(name), len(side)) + side + tail
    dst = exp.d / str(seed) / (name + ".pdc")
    dst.write_bytes(data)
    assert np.array_equal(restore(exp, dst, p), y)
    return dict(bytes=len(data), payload=len(tail), side=len(data) - len(tail))


def restore(exp, file, prob=None):
    blob = file.read_bytes()
    magic, seed, arm, length = HEADER.unpack_from(blob)
    assert magic == b"PDC1"
    end = HEADER.size + length
    freq = np.frombuffer(zs.ZstdDecompressor().decompress(blob[HEADER.size : end]), "<u2")
    assert len(freq) == exp.g.n
    q = np.flatnonzero(freq)
    if prob is None:
        prob, _ = predict(exp, seed, ARMS[arm], q, False)
    rows = np.repeat(np.arange(len(q)), freq[q])
    return np.c_[q[rows], decode(cdf(prob), rows, blob[end:])]


def scores(w, t):
    r10, mrr, bits = metrics(w, t)

    def recall(k):
        cut = np.partition(w, -k)[-k]
        frac = (k - (w > cut).sum()) / (w == cut).sum()
        return (w[t] > cut).mean() + frac * (w[t] == cut).mean()

    return [recall(1), r10, recall(100), mrr, bits]


KEYS = ["r1", "r10", "r100", "mrr", "bits"]


def measure(d):
    exp = Experiment(d)
    g = exp.g
    y = np.loadtxt(d / "test.tsv", dtype=int)
    q = np.unique(y[:, 0])
    targets = [y[y[:, 0] == i, 1] for i in q]
    assert not g.mask(q)[np.searchsorted(q, y[:, 0]), y[:, 1]].any()
    warm = [t[(g.local[i] >= 0) & (g.local[t] >= 0)] for i, t in zip(q, targets)]
    cold = [t[(g.local[i] < 0) | (g.local[t] < 0)] for i, t in zip(q, targets)]
    table = defaultdict(list)
    rows = []
    for seed in SEEDS:
        for name in ARMS:
            p, info = predict(exp, seed, name, q, True)
            assert np.allclose(p.sum(1), 1) and np.min(p) >= 0
            start = time.perf_counter()
            arch = archive(exp, seed, name, q, y, p)
            cost = time.perf_counter() - start
            info = dict(
                seed=seed,
                model=name,
                **info,
                **arch,
                codec_seconds=cost,
                event_bits=float(-np.log2(p[np.searchsorted(q, y[:, 0]), y[:, 1]]).mean())
            )
            for tag, ts in [("all", targets), ("warm", warm), ("cold", cold)]:
                values = np.array([scores(w, t) for w, t in zip(p, ts) if len(t)])
                if len(values):
                    table[tag, name].append(values)
                    info.update({tag + "_" + key: v for key, v in zip(KEYS, values.mean(axis=0))})
            rows.append(info)
            print(d.name, seed, name, info["all_r10"], info["all_bits"], info["bytes"], flush=True)
            del p
    with (d / "metrics.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    ci = {}
    for tag in ("all", "warm", "cold"):
        if not table[tag, "A"]:
            continue
        means = {k: np.mean(table[tag, k], axis=0) for k in ARMS}
        m = len(means["A"])
        rng = np.random.default_rng(910)
        # One paired source bootstrap over seed means. Ties have fractional credit.
        weights = rng.multinomial(m, np.ones(m) / m, 3000).astype(float) / m
        out = {"sources": m, "means": {k: dict(zip(KEYS, v.mean(0))) for k, v in means.items()}}
        for a, b in [("E", k) for k in ARMS if k != "E"] + [
            ("C", "A"),
            ("C", "oldC"),
            ("F", "mera2"),
        ]:
            delta = means[a] - means[b]
            draws = np.einsum("ij,jk->ik", weights, delta)
            out[a + "-" + b] = {
                k: [v, *np.percentile(draws[:, i], [2.5, 97.5])]
                for i, (k, v) in enumerate(zip(KEYS, delta.mean(0)))
            }
        ci[tag] = out
    save(d / "bootstrap.json", ci)


if __name__ == "__main__":
    for name in ("random", "time"):
        measure(Path(sys.argv[1]) / name)
