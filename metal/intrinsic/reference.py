"""Rebuild I0/I7 on the original graph and compare the archives byte for byte."""

import sys, time, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "constraint"))
from mine import read, save, PARTS, context, setup, select, Rules, states
import compare as I
from structure import checkpoint, prior, SEEDS
from motion import kernel, combine, checked
from bench import metrics, cdf, decode, HEADER
from zstandard import ZstdDecompressor


def unpack(path, rule, n):
    blob = path.read_bytes()
    magic, s, m, l = HEADER.unpack_from(blob)
    end = HEADER.size + l
    freq = np.frombuffer(ZstdDecompressor().decompress(blob[HEADER.size : end]), "<u2")
    assert len(freq) == n and magic == b"IC01" and blob[end : end + m] == rule and s in SEEDS
    q = np.flatnonzero(freq)
    return s, q, np.repeat(np.arange(len(q)), freq[q]), blob[end + m :]


def evaluate(root, label, seed, rule, p, gpu, y, q, ix, cnt, stats, base_B):
    per = np.stack([metrics(u, v) for u, v in zip(p, np.split(y[:, 1], np.cumsum(cnt)[:-1]))])
    rec, mrr, _ = per.mean(0)
    loss = np.average(per[:, 2], weights=cnt)
    assert np.allclose(p.sum(1), 1) and (p[ix, y[:, 1]] > 0).all()
    diff = abs(float(-np.log2(gpu[ix, y[:, 1]].astype(float)).mean()) - loss)
    assert diff < 1e-4
    size = I.archive(root / (label + ".jc"), seed, rule, p, y, ix)
    np.save(root / (label + ".npy"), per)
    row = dict(
        seed=seed,
        model=label,
        r10=rec,
        mrr=mrr,
        event_bits=loss,
        net_B=(base_B or size["archive_B"]) - size["archive_B"],
        delta_bits=diff,
        **size,
        **stats
    )
    return row


def queries(g):
    y = np.loadtxt(g.d / "test.tsv", int)
    q, ix, cnt = np.unique(y[:, 0], return_inverse=True, return_counts=True)
    ix = ix.ravel()
    assert np.array_equal(y[:, 0], q[ix]) and not g.mask(q)[ix, y[:, 1]].any()
    assert not set(map(tuple, np.sort(g.arcs, axis=1))).intersection(map(tuple, np.sort(y, axis=1)))
    return y, q, ix, cnt


def run(t, r, o, part):
    state = I.make(t, r, part)
    g, h, dim, a, feat, _, rules, _, _ = state
    y, q, ix, cnt = queries(g)
    out = o / part
    records = []
    for seed in SEEDS:
        root = out / str(seed)
        root.mkdir(exist_ok=True, parents=True)
        x = checkpoint(g.d, seed, h, dim)
        base_B = 0
        for label, ref in [("J0", "I0"), ("J1", "I7")]:
            begin = time.perf_counter()
            B = prior(g, q, a if label == "J0" else "C" + str(h), h, x)
            f = feat["full" if label == "J0" else "I5"]
            gpu, s = f.gpu(o, B, q, share=label == "J1")
            ms = s["gpu_ms"]
            peak = s["buffer_B"]
            if label == "J1":
                E = prior(g, q, "E", h, x)
                gpu, k = kernel(o, [gpu.astype("f"), E, B, 0])
                ms += k["gpu_ms"]
                peak = max(peak, k["buffer_B"])
            batch = 1000 * (time.perf_counter() - begin)
            p = f.cpu(B, q)
            if label == "J1":
                p = combine([p, E, B, 0])
            stats = dict(
                gpu_ms=ms, batch_ms=batch, buffer_B=peak, error=checked(gpu, p, {})["error"]
            )
            row = evaluate(root, label, seed, rules[ref], p, gpu, y, q, ix, cnt, stats, base_B)
            if label == "J0":
                base_B = row["archive_B"]
            file = root / (label + ".jc")
            assert file.read_bytes() == (r / part / str(seed) / (ref + ".ic")).read_bytes()
            s, qs, rows, tail = unpack(file, rules[ref], g.n)
            assert s == seed and np.array_equal(np.c_[qs[rows], decode(cdf(p), rows, tail)], y)
            records.append(row)
            print(part, seed, label, row["r10"], ms, flush=True)
    save(out / "refs.json", records)


if __name__ == "__main__":
    t, r, o = map(Path, sys.argv[1:4])
    for part in sys.argv[4:] or PARTS:
        run(t, r, o, part)
