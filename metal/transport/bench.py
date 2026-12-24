"""Fixed-checkpoint prediction, actual conditional code and blind replay."""

import sys, json, time, hashlib, tempfile
from pathlib import Path
import numpy as np
import zstandard as zs
from paths import Tree, Routes, device, reference, names, program, parse, SEEDS, save
from tune import load
from measure import HEADER, cdf, encode, decode, metrics


def checkpoint(d, seed, h, dim):
    return np.load(d / str(seed) / f"h{h}d{dim}.npy")


def compress(arr):
    return zs.ZstdCompressor(level=3).compress(arr.astype("<u2").tobytes())


def restore(d, file):
    # Inputs are the archive and the shared checkpoint, no outer test file.
    blob = file.read_bytes()
    magic, seed, model, length = HEADER.unpack_from(blob)
    if magic != b"GTC1" or model >= len(names) or seed not in SEEDS:
        raise ValueError("bad header")
    name = names[model]
    end = HEADER.size + length
    freq = np.frombuffer(zs.ZstdDecompressor().decompress(blob[HEADER.size : end]), "<u2")
    offset = end + len(program(name, 1))
    power = parse(name, blob[end:offset])
    g, h, dim = load(d)
    assert len(freq) == g.n
    q = np.flatnonzero(freq)
    mask = g.mask(q)
    tr = Tree(g, h)
    paths = Routes(tr, q, mask) if model else None
    p = reference(tr, checkpoint(d, seed, h, dim), q, mask, paths, name, power)
    rows = np.repeat(np.arange(len(q)), freq[q])
    return np.c_[q[rows], decode(cdf(p), rows, blob[offset:])]


def run(o, part, tmp):
    d = o / part
    g, h, dim = load(d)
    power = json.loads((d / "step.json").read_text())["power"]
    y = np.loadtxt(d / "test.tsv", int)
    q, rows, count = np.unique(y[:, 0], return_inverse=True, return_counts=True)
    rows = rows.ravel()
    mask = g.mask(q)
    assert not mask[rows, y[:, 1]].any()
    targets = np.split(y[:, 1], np.cumsum(count)[:-1])
    side = compress(np.bincount(y[:, 0], minlength=g.n))
    tr = Tree(g, h)
    start = time.perf_counter()
    paths = Routes(tr, q, mask)
    route_ms = (time.perf_counter() - start) * 1000
    data = dict(
        queries=len(q),
        events=len(y),
        train=len(g.arcs),
        self_anchor=sum(paths.used),
        h=h,
        dim=dim,
        route_ms=route_ms,
        power=power,
        side_B=len(side) + HEADER.size,
    )
    results = []
    for seed in SEEDS:
        x = checkpoint(d, seed, h, dim)
        # Rotate the launch order across seeds.
        for name in np.random.default_rng(seed).permutation(names).tolist():
            gpu, stat = device(o / "bin/transport", tmp, tr, x, q, mask, paths, name, power)
            start = time.perf_counter()
            p = reference(tr, x, q, mask, paths, name, power)
            cpu_ms = (time.perf_counter() - start) * 1000
            err = float(np.max(abs(p - gpu)))
            assert err < 2e-5, err
            gbits = float(-np.log2(gpu[rows, y[:, 1]]).mean())
            del gpu
            scores = np.stack([metrics(v, t) for v, t in zip(p, targets)])
            np.save(d / str(seed) / (name + ".scores.npy"), scores)
            rule = program(name, power)
            start = time.perf_counter()
            tail = encode(cdf(p), rows, y[:, 1])
            blob = HEADER.pack(b"GTC1", seed, names.index(name), len(side)) + side + rule + tail
            file = d / str(seed) / (name + ".gtc")
            file.write_bytes(blob)
            encode_ms = (time.perf_counter() - start) * 1000
            del p
            start = time.perf_counter()
            assert np.array_equal(restore(d, file), y)
            decode_ms = (time.perf_counter() - start) * 1000
            # Sensitivity if the receiver asks for explicit routing IDs too.
            cols = {"G2": [0, 1], "G3": [0, 2, 3], "G5": [0, 1, 2, 3], "REV": [0, 1, 2, 3]}.get(
                name, [0]
            )
            table_B = len(compress(paths.record[:, cols])) if name != "G0" else 0
            r, m, b = scores.mean(0)
            rec = dict(
                seed=seed,
                model=name,
                r10=r,
                mrr=m,
                macro_bits=b,
                event_bits=np.average(scores[:, 2], weights=count),
                gpu_bits=gbits,
                max_error=err,
                archive_B=len(blob),
                payload_B=len(tail),
                rule_B=len(rule),
                table_B=table_B,
                cpu_ms=cpu_ms,
                encode_ms=encode_ms,
                decode_ms=decode_ms,
                sha256=hashlib.sha256(blob).hexdigest(),
                **stat,
            )
            results.append(rec)
            print(
                part,
                seed,
                name,
                round(r, 5),
                round(rec["event_bits"], 5),
                len(blob),
                round(stat["gpu_ms"], 2),
                err,
                flush=True,
            )
        save(d / "benchmark.json", dict(**data, results=results))


if __name__ == "__main__":
    o = Path(sys.argv[1])
    with tempfile.TemporaryDirectory(dir=o) as tmp:
        for part in sys.argv[2:]:
            run(o, part, Path(tmp))
