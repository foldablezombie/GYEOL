"""Freeze v0.4.1 candidates, rerank and round-trip all four Zstd controls."""

from pathlib import Path
import csv, hashlib, json, struct, sys, time, multiprocessing as mp
import numpy as np
import zstandard as zs
from data_n import frames, put
from account import Stream, load
from archive import compress, expand

TAGS = ["P1", "P4", "Q0", "Q1"]
P = 16902
clock = time.perf_counter


def inputs(h, z):
    z.mkdir(exist_ok=True)
    rows = json.loads((h / "rows.json").read_bytes())
    manifest = Path(__file__).resolve().parents[1] / "portability/results/manifest.tsv"
    meta = list(csv.DictReader(manifest.open(), delimiter="\t"))
    assert len(rows) == len(meta) == 40000
    for i, (r, v, text) in enumerate(zip(rows, meta, frames(h / "raw"))):
        assert (i < P) == (r["year"] <= 2017)
        assert r["uid"] == v["uid"] and r["sha"] == v["sha256"] == hashlib.sha256(text).hexdigest()
    assert i == 39999
    p, a = load(h)
    assert p == P
    groups = np.array([x["g"] for x in rows])
    with (z / "samples").open("wb") as f:
        for i, x in enumerate(frames(h / "prefix")):
            if len(x) > 8192:
                x = b"".join(x[j : j + 1024] for j in np.linspace(0, len(x) - 1024, 8, dtype=int))
            put(f, x)
    assert i == 39999
    cand = np.full((len(a), 3, 20), -1, "i")
    for i in range(len(a)):
        for split in range(3):
            c = sorted(set(a[i, split, [0, 2]].ravel()) - {-1})
            assert len(c) >= 10 and c[-1] < p and c[0] >= 0
            if split:
                assert (groups[c] != groups[i + p]).all()
            cand[i, split, : len(c)] = c
    cand.tofile(z / "candidates")
    np.save(z / "controls.npy", a[:, :, [2, 5, 0], :])
    print("validated", len(rows), "queries", len(a), "pairs", int((cand >= 0).sum()), flush=True)


def part(args):
    h, z, k, workers = args
    docs = Stream(z / "samples")
    pre = Stream(h / "prefix")
    fut = Stream(h / "future")
    c = np.memmap(z / "candidates", dtype="i", mode="r").reshape(-1, 3, 20)
    top = []
    suffix = []
    times = np.zeros(3)
    total = clock()
    for i in range(k, len(c), workers):
        x = docs[P + i]
        y = fut[i]
        prefix = pre[P + i]
        out = []
        cost = []
        for s, row in enumerate(c[i]):
            t = clock()
            ranking = sorted((len(compress(x, docs[j])), int(j)) for j in row if j >= 0)
            times[s] += clock() - t
            ids = [j for length, j in ranking[:10]]
            ref = pre[ids[0]] + prefix
            payload = compress(y, ref)
            assert expand(payload, ref) == y
            out.append(ids)
            cost.append(2 + len(payload))
        top.append(out)
        suffix.append(cost)
    return top, suffix, times, clock() - total


def rerank(h, z, workers):
    t = clock()
    a = np.load(z / "controls.npy")
    n = len(a)
    top = np.zeros((n, 3, 10), "i")
    sizes = np.zeros((n, 3), int)
    secs = np.zeros(3)
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, (r, s, v, elapsed) in enumerate(
            pool.map(part, [(h, z, k, workers) for k in range(workers)])
        ):
            top[k::workers] = r
            sizes[k::workers] = s
            secs += v
    np.save(z / "base.npy", np.concatenate([a, top[:, :, None, :]], 2))
    np.save(z / "q1suffix.npy", sizes)
    print("Q1 rerank & suffix wall", clock() - t, "worker sec by split", secs, flush=True)


def archives(h, z):
    top = np.load(z / "base.npy")[:, 0, :, 0]
    base = np.load(h / "account.npz")["sizes"]
    local = zs.ZstdCompressor(level=3)
    raw = Stream(h / "raw")

    def path(m):
        return z / (TAGS[m] + ".zarc")

    outputs = [path(m).open("wb") for m in range(4)]
    sizes = np.zeros((40000, 4), int)
    t = clock()
    for i, x in enumerate(frames(h / "raw")):
        solo = local.compress(x)
        cache = {}
        for m, f in enumerate(outputs):
            k = int(top[i - P, m]) if i >= P else -1
            data = solo
            if k >= 0:
                if k not in cache:
                    cache[k] = compress(x, raw[k])
                if len(cache[k]) + 2 < len(data):
                    data = cache[k]
                else:
                    k = -1
            f.write(struct.pack("<I", len(data) | (0x80000000 if k >= 0 else 0)))
            if k >= 0:
                f.write(struct.pack("<H", k))
            f.write(data)
            sizes[i, m] = 4 + len(data) + 2 * (k >= 0)
    for f in outputs:
        f.close()
    print("baseline encoding wall", clock() - t, flush=True)
    assert np.array_equal(sizes[:, :3], base[:, [4, 7, 2]])
    for m in range(4):
        assert sizes[:, m].sum() == path(m).stat().st_size
        with path(m).open("rb") as f:
            history = []
            for i, x in enumerate(frames(h / "raw")):
                n = struct.unpack("<I", f.read(4))[0]
                ref = history[struct.unpack("<H", f.read(2))[0]] if n >> 31 else b""
                y = expand(f.read(n & 0x7FFFFFFF), ref)
                assert y == x
                if i < P:
                    history.append(y)
            assert i == 39999 and not f.read()
            del history
        print(TAGS[m], int(sizes[:, m].sum()), "verified", clock() - t, flush=True)
    np.save(z / "zsize.npy", sizes)


if __name__ == "__main__":
    h, z = map(Path, sys.argv[1:3])
    for job in sys.argv[3:]:
        if job == "inputs":
            inputs(h, z)
        elif job == "rank":
            rerank(h, z, 3)
        elif job == "archives":
            archives(h, z)
        else:
            raise ValueError(job)
