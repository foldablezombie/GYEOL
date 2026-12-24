"""Standalone lossless directed training graph. Decoder receives only the blob."""

import sys, time, struct
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import zstandard as zs
from geometry import groups, transitions
from arms import Experiment, ARMS
from measure import cdf
from model import levels, Arithmetic
from codec import quant, encode, decode, zipmeta, address_bytes, prior
from setup_data import SEEDS, save


def metadata(exp, seed, name):
    g = exp.g
    tr, x = exp.get(seed, name)
    out, inc = [np.bincount(v, minlength=g.n) for v in g.arcs.T]
    assert max(out.max(), inc.max()) < 65536
    b = bytearray(struct.pack("<I", g.n))
    for a in (out, inc):
        b.extend(a.astype("<u2").tobytes())
    if tr is None:
        # Use original layout scoring prior (undirected degree) for legacy arms.
        b += bytes([1])
        b += exp.legacy.degree.astype("<u2").tobytes()
        a = (
            None
            if name == "mera2"
            else Arithmetic(exp.legacy, seed, "text" if name == "B" else "graph")
        )
        b += address_bytes(a)
    else:
        b += bytes([0, tr.depth])
        if tr.depth:
            addr = g.addr[g.active].copy()
            addr[:, 0] &= (1 << (2 * tr.depth)) - 1
            addr[:, 1] = np.minimum(addr[:, 1], tr.depth)
            b += addr.T.astype("<u4").tobytes()
            label = groups(addr, tr.depth)
            pairs, num = np.unique(np.c_[label[g.i], label[g.j]], axis=0, return_counts=True)
            # Send sparse sufficient statistics for all transition probabilities.
            b += struct.pack("<I", len(num)) + np.c_[pairs, num].T.astype("<u2").tobytes()
    return b, x[g.active]


def tables(header):
    raw = zs.ZstdDecompressor().decompress(header)
    pos = 0

    def read(dtype, n=1):
        nonlocal pos
        v = np.frombuffer(raw, dtype=dtype, count=n, offset=pos)
        pos += v.nbytes
        return v

    n = int(read("<u4")[0])
    out, inc = read("<u2", n), read("<u2", n)
    active = np.flatnonzero(out + inc > 0)
    m = len(active)
    source = np.flatnonzero(out[active])
    row = np.repeat(np.arange(len(source)), out[active][source])
    legacy = read("B")[0]
    if legacy:
        deg = read("<u2", m).astype(int)
        mode = int(read("B")[0])
        if mode:
            cap = int(read("B")[0])
            counts = read("<u2", cap + 1)
            a = read("<u4", 2 * m).reshape(2, m).T
            k = levels(a, a, mode - 1, cap)
            weight = prior(k, deg, counts)[k[source]]
        else:
            weight = 1
        base = deg + 0.5
    else:
        base = inc[active] + 0.5
        depth = int(read("B")[0])
        if depth:
            addr = read("<u4", 2 * m).reshape(2, m).T
            path = [groups(addr, h) for h in range(depth + 1)]
            size = int(read("<u4")[0])
            s, t, num = read("<u2", size * 3).reshape(3, size)
            label = path[-1]
            rep = np.unique(label, return_index=True)[1]
            pairs = np.repeat(np.c_[rep[s], rep[t]], num, axis=0)
            group_prob = transitions(path, pairs, base)
    dim = int(read("B")[0])
    if dim:
        scale = read("<f4")[0]
        x = read("i1", m * dim).reshape(dim, m).T.astype(float) * scale
        w = base / np.sqrt(1 + cdist(x[source], x, "sqeuclidean"))
    else:
        w = np.tile(base, (len(source), 1))
    w[np.arange(len(source)), source] = 0
    if legacy:
        w *= weight
    elif depth:
        for r, i in enumerate(source):
            z = np.bincount(label, weights=w[r])
            w[r] *= (group_prob[label[i]] / np.maximum(z, 1.0e-30))[label]
    assert pos == len(raw)
    return cdf(w / w.sum(1, keepdims=True)), row, active[source[row]], active


def restore(blob):
    magic, length = struct.unpack_from("<4sI", blob)
    if magic != b"DCG1":
        raise ValueError("expected DCG1")
    probs, row, i, active = tables(blob[8 : 8 + length])
    j = decode(probs, row, blob[8 + length :])
    return np.c_[i, active[j]]


def run(d):
    exp = Experiment(d)
    g = exp.g
    records = []
    for seed in SEEDS:
        for name in ARMS[:9] + ["late"]:
            start = time.perf_counter()
            meta, x = metadata(exp, seed, name)
            dim = 0 if name in ("A", "C") else (exp.dim if name in ("D", "E", "Z", "late") else 3)
            options = []
            for bits in [3, 5, 8] if dim else [0]:
                header = meta + bytes([dim])
                if dim:
                    q, scale = quant(x[:, :dim], bits)
                    header += struct.pack("<f", scale) + q.T.tobytes()
                header = zipmeta(header)
                probs, row, i, active = tables(header)
                assert np.array_equal(i, g.arcs[:, 0]) and np.array_equal(active, g.active)
                payload = encode(probs, row, g.j)
                blob = struct.pack("<4sI", b"DCG1", len(header)) + header + payload
                options.append((len(blob), bits, len(payload), blob))
            size, bits, pay, best = min(options)
            assert np.array_equal(restore(best), g.arcs)
            (d / str(seed) / (name + ".dcg")).write_bytes(best)
            records.append(
                dict(
                    seed=seed,
                    model=name,
                    bytes=size,
                    side=size - pay,
                    payload=pay,
                    bits=bits,
                    seconds=time.perf_counter() - start,
                )
            )
            print(d.name, records[-1], flush=True)
    save(d / "storage.json", records)


if __name__ == "__main__":
    for s in ("random", "time"):
        run(Path(sys.argv[1]) / s)
