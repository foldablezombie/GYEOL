"""Matched channel ablations and a self-contained, lossless archive per retrieval method."""

from pathlib import Path
from contextlib import ExitStack
import struct, json, sys, time
import numpy as np
import zstandard as zs
from data_n import frames
from archive import compress, expand

MODELS = [f"O{i}" for i in range(8)]
P = 9600


def write(f, s, j=None):
    assert 0 < len(s) < 2**31
    f.write(struct.pack("<I", len(s) | (0x80000000 if j is not None else 0)))
    if j is not None:
        f.write(struct.pack("<H", j))
    f.write(s)
    return 4 + len(s) + (2 if j is not None else 0)


def unpack(path):
    history = []
    with path.open("rb") as f:
        for i in range(12000):
            (k,) = struct.unpack("<I", f.read(4))
            ref = b""
            if k >> 31:
                (j,) = struct.unpack("<H", f.read(2))
                assert i >= P and j < P
                ref = history[j]
            s = expand(f.read(k & 0x7FFFFFFF), ref)
            if i < P:
                history.append(s)
            yield s
        assert not f.read()


def encode(b):
    donors = np.stack([np.load(b / "all" / (tag + ".top.npy"))[:, 0] for tag in MODELS])
    assert donors.shape == (8, 2400) and donors.max() < P
    costs = np.zeros((8, 12000), int)
    compressor = zs.ZstdCompressor(level=3)
    raw = []
    base = []
    start = time.perf_counter()
    with ExitStack() as ctx:
        archives = [ctx.enter_context((b / (tag + ".arc")).open("wb")) for tag in MODELS]
        for i, x in enumerate(frames(b / "raw")):
            local = compressor.compress(x)
            base.append(len(local) + 4)
            if i < P:
                raw.append(x)
            cache = {}
            for m, f in enumerate(archives):
                j = None
                s = local
                if i >= P:
                    k = int(donors[m, i - P])
                    if k not in cache:
                        cache[k] = compress(x, raw[k])
                    if len(cache[k]) + 2 < len(s):
                        s = cache[k]
                        j = k
                costs[m, i] = write(f, s, j)
    assert len(base) == 12000
    print("archive encoding including shared work (s)", time.perf_counter() - start, flush=True)
    del raw
    for m, tag in enumerate(MODELS):
        path = b / (tag + ".arc")
        assert path.stat().st_size == costs[m].sum()
        count = 0
        for orig, x in zip(frames(b / "raw"), unpack(path)):
            assert x == orig
            count += 1
        assert count == 12000
        print(tag, "verified", costs[m].sum(), flush=True)
    np.savez(b / "bytes.npz", costs=costs, base=base)


def measure(b, fold):
    folder = b / ("all" if fold < 0 else "omit" + str(fold))
    ids = np.load(folder / "ids.npy")
    query = ids[ids >= P]
    past = ids[ids < P]
    rows = json.loads((b / "rows.json").read_bytes())
    groups = np.array([r["group"] for r in rows])
    style = np.load(folder / "style.npy")
    tops = np.stack([np.load(folder / (tag + ".top.npy")) for tag in MODELS])
    assert np.isin(tops, past).all() and np.isin(style, past).all()
    if fold >= 0:
        assert (groups[past] != fold).all() and (groups[query] == fold).all()
    assert np.array_equal(tops[6], tops[7])
    bodies = list(frames(b / "body"))
    future = list(frames(b / "future"))
    refmask = np.zeros(P, bool)
    refmask[past] = True
    stats = []
    for d, i in enumerate(query):
        x = bodies[i]
        y = future[i - P]
        truth = np.array([v for v in rows[i]["target"] if refmask[v]], int)
        cache = {}

        def cost(*donors):
            key = tuple(dict.fromkeys(donors))
            if key not in cache:
                dictionary = b"".join(bodies[j] for j in key) + x
                z = compress(y, dictionary)
                assert expand(z, dictionary) == y
                cache[key] = len(z) + 2 * len(key)
            return cache[key]

        s = int(style[d])
        base = cost()
        cs = cost(s)
        record = []
        for ranking in tops[:, d]:
            k = int(ranking[0])
            ck = cost(k)
            # Average both predeclared dictionary orders. No choice based on the target.
            joint = (cost(s, k) + cost(k, s)) / 2
            hit = np.isin(ranking, truth)
            rr = 1 / (1 + np.argmax(hit)) if hit.any() else 0
            record.append(
                [
                    i,
                    len(truth),
                    int(hit.sum()),
                    rr,
                    base,
                    cs,
                    ck,
                    joint,
                    int(k == s),
                    int(groups[k] != groups[i]),
                ]
            )
        stats.append(record)
    np.save(folder / "metrics.npy", np.array(stats))
    print(folder.name, "verified suffix", len(query), flush=True)


if __name__ == "__main__":
    b = Path(sys.argv[1])
    if len(sys.argv) == 2:
        encode(b)
        for i in range(-1, 6):
            measure(b, i)
    else:
        for tag in sys.argv[2:]:
            if tag == "archive":
                encode(b)
            else:
                measure(b, int(tag))
