"""Verified frame lengths. For each paper reuse identical dictionaries across all methods."""

from pathlib import Path
import mmap, sys, struct, json, time, multiprocessing as mp
import numpy as np
import zstandard as zs
from archive import compress, expand
from corpus import YEAR
from experiment import MODELS
from data_n import frames


class Stream:
    def __init__(self, path):
        with path.open("rb") as f:
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.offset = []
        i = 0
        while i < len(self.data):
            n = struct.unpack_from("<I", self.data, i)[0]
            self.offset.append((i + 4, i + 4 + n))
            i += 4 + n
        assert i == len(self.data)

    def __getitem__(self, j):
        assert j >= 0
        u, v = self.offset[j]
        return self.data[u:v]


def load(h):
    p = json.loads((h / "mix/timing.json").read_text())["train"]
    top = np.load(h / "mix/top.npy")
    cross = np.load(h / "mix/cross.npy")
    omit = np.full_like(top, -2)
    for k in range(5):
        b = h / f"omit{k}"
        ids = np.load(b / "ids.npy")
        omit[ids[ids >= p] - p] = np.load(b / "top.npy")
    ranks = np.stack([top, cross, omit], axis=1)
    assert (
        ranks.max() < p and ranks.min() >= -1 and np.array_equal(ranks[:, :, -1], ranks[:, :, -2])
    )
    return p, ranks


def archival(x, donors, raw, local):
    # Bit 31 flags an optional uint16 dictionary ID; the payload is a Zstd frame.
    z = local.compress(x)
    assert expand(z, b"") == x
    base = len(z) + 4
    cache = {-1: base}
    for j in set(donors):
        if j < 0:
            continue
        ref = raw[j]
        s = compress(x, ref)
        if len(s) + 6 < base:
            record = struct.pack("<IH", len(s) | 0x80000000, j) + s
            length, id_ = struct.unpack_from("<IH", record)
            assert (
                length >> 31
                and len(record) == 6 + (length & 0x7FFFFFFF)
                and expand(record[6:], raw[id_]) == x
            )
            cache[j] = len(record)
        else:
            cache[j] = base
    return [len(x), base] + [cache[j] for j in donors]


def heldout(x, y, donors, pre):
    cache = {}

    def cost(*ids):
        key = tuple(dict.fromkeys(j for j in ids if j >= 0))
        if key not in cache:
            ref = b"".join(pre[j] for j in key) + x
            z = compress(y, ref)
            assert expand(z, ref) == y
            cache[key] = len(z) + 2 * len(key)
        return cache[key]

    out = []
    for models in donors:
        s = models[1]
        out.append([[cost(), cost(s), cost(k), (cost(s, k) + cost(k, s)) / 2] for k in models])
    return out, len(cache)


def part(args):
    h, k, workers = args
    p, ranks = load(h)
    raw, pre, future = [Stream(h / name) for name in ["raw", "prefix", "future"]]
    n = p + len(ranks)
    assert len(raw.offset) == len(pre.offset) == n and len(future.offset) == n - p
    local = zs.ZstdCompressor(level=3)
    sizes = []
    results = []
    checks = 0
    t1 = t2 = 0
    for i in range(k, n, workers):
        tick = time.perf_counter()
        donors = ranks[i - p, :, :, 0] if i >= p else np.full((3, len(MODELS)), -1)
        sizes.append(archival(raw[i], donors[0], raw, local))
        t1 += time.perf_counter() - tick
        if i >= p:
            tick = time.perf_counter()
            cost, num = heldout(pre[i], future[i - p], donors, pre)
            t2 += time.perf_counter() - tick
            results.append(cost)
            checks += num
        if k == 0 and i % (workers * 500) == 0:
            print("verified", i, "/", n, round(t1, 2), round(t2, 2), flush=True)
    return np.array(sizes), np.array(results), checks, t1, t2


def run(h, workers):
    start = time.perf_counter()
    p, ranks = load(h)
    n = p + len(ranks)
    sizes = np.zeros((n, 2 + len(MODELS)), int)
    result = np.zeros((n - p, 3, len(MODELS), 4))
    checks = 0
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, (s, r, c, t1, t2) in enumerate(
            pool.map(part, [(h, k, workers) for k in range(workers)])
        ):
            sizes[k::workers] = s
            result[(k - p) % workers :: workers] = r
            checks += c
            print(k, c, "archive", t1, "suffix", t2)
    assert sizes.min() > 0 and result.min() > 0 and np.all(sizes[:, 2:] <= sizes[:, 1:2])
    assert np.array_equal(result[:, :, -1], result[:, :, -2]) and np.array_equal(
        sizes[:, -1], sizes[:, -2]
    )
    np.savez(
        h / "account.npz",
        sizes=sizes,
        result=result,
        ranks=ranks,
        checks=checks,
        wall=time.perf_counter() - start,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
