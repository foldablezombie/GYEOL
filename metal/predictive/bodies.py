"""Compare identical framing. No test labels. Decode and verify every frame."""

import sys, time, struct, json
from pathlib import Path
import numpy as np
import zstandard as zs
from arms import Experiment
from setup_data import save, SEEDS
from body_codec import tree_key, morton


def run(root):
    start = time.perf_counter()
    texts = [json.loads(line).encode() for line in (root / "corpus/texts.jsonl").open()]
    records = [struct.pack("<HI", i, len(t)) + t for i, t in enumerate(texts)]
    enc = zs.ZstdCompressor(level=3)
    dec = zs.ZstdDecompressor()
    cache = {}

    def size(order):
        key = order.astype("<u2").tobytes()
        if key not in cache:
            n = 0
            for begin in range(0, len(order), 64):
                chunk = order[begin : begin + 64]
                raw = b"".join(records[j] for j in chunk)
                data = enc.compress(raw)
                assert raw == dec.decompress(data)
                n += len(data)
            cache[key] = n
        return cache[key]

    for split in ("random", "time"):
        e = Experiment(root / split)
        g = e.g
        active = g.active
        cold = np.flatnonzero(g.local < 0)
        old = tree_key(e.legacy.addr(42, "text")[0])
        addr = g.addr.copy()
        addr[:, 1] = np.minimum(addr[:, 1], e.h)
        shared = tree_key(addr)
        zero = np.zeros(g.n, dtype=int)
        rows = []
        for seed in SEEDS:
            graph = e.legacy.addr(seed, "graph")[0]
            graphkey = graph[:, 1].astype(np.uint64) << 30
            for j in range(28):
                graphkey += ((graph[:, 0].astype(np.uint64) >> j) & 1) << (27 - j)
            for name in ["A", "B", "C", "D", "E", "F", "mera2", "hierarchy", "Z", "late"]:
                _, x = e.get(seed, name)
                key = {"B": old, "hierarchy": graphkey}.get(
                    name, shared if name in ["C", "E", "F", "late"] else zero
                )
                z = morton(x[active])
                first = active[np.lexsort((active, z, key[active]))]
                rest = cold[np.lexsort((cold, key[cold]))]
                length = size(first) + size(rest)
                rows.append(dict(seed=seed, model=name, bytes=length))
                print(split, rows[-1], flush=True)
        save(root / split / "bodies.json", rows)
    save(
        root / "body_cost.json",
        dict(seconds=time.perf_counter() - start, framesets=len(cache), raw=sum(map(len, texts))),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
