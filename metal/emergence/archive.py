"""A raw stream archive. Encoder-only retrieval. Decoding needs no corpus or trained model."""

from pathlib import Path
import numpy as np
import zstandard as zs
import sys, struct, json, time, shutil
from data_n import frames, put


def dictionary(raw):
    return zs.ZstdCompressionDict(raw, dict_type=zs.DICT_TYPE_RAWCONTENT)


def compress(x, y):
    return zs.ZstdCompressor(level=3, dict_data=dictionary(y)).compress(x)


def expand(x, y):
    return zs.ZstdDecompressor(dict_data=dictionary(y) if y else None).decompress(x)


def decode(path):
    with path.open("rb") as f:
        magic, n = struct.unpack("<4sI", f.read(8))
        assert magic == b"GN02"
        rows = [None] * n
        later = []
        for i in range(n):
            k = struct.unpack("<I", f.read(4))[0]
            if k >> 31:
                j = struct.unpack("<H", f.read(2))[0]
                later.append((i, j, f.read(k & 0x7FFFFFFF)))
            else:
                rows[i] = expand(f.read(k), None)
        assert not f.read()
        for i, j, x in later:
            assert rows[j] is not None
            rows[i] = expand(x, rows[j])
        return rows


def candidates(s, ok, k=1):
    # Stable ties by original ID order.
    ix = np.flatnonzero(ok)
    scores = s[:, ix]
    if k == 1:
        return ix[np.argmax(scores, axis=1)][:, None]
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return ix[top]


def main(b, keys):
    ok = np.fromfile(b / "past", "u1").astype(bool)
    raw = list(frames(b / "raw"))
    lengths = np.array(list(map(len, raw)))
    with (b / "N1.arc").open("rb") as f:
        f.read(8)
        local = [f.read(struct.unpack("<I", f.read(4))[0]) for i in raw]
    print(
        "full",
        sum(lengths),
        "holdout",
        sum(lengths[~ok]),
        "local holdout",
        sum(len(local[i]) + 4 for i in np.flatnonzero(~ok)),
        flush=True,
    )
    cache = {}
    for name in keys:
        start = time.perf_counter()
        path = b / (name + ".arc")
        if name in ["N0", "N1"]:
            with path.open("rb") as f:
                f.read(8)
                sizes = [len(f.read(struct.unpack("<I", f.read(4))[0])) + 4 for _ in raw]
            win = 0
        else:
            k = {"N7": "N6", "M7": "M6"}.get(name[:2], name[:2])
            scores = np.load(
                b / (("raw" + k[1:] if k[0] == "N" else "input" + k) + ".npy"), mmap_mode="r"
            )
            nearest = candidates(scores, ok)
            if name == "N2random":
                nearest = np.random.default_rng(122).choice(np.flatnonzero(ok), size=nearest.shape)
            # Exact pair cost for a fixed-size shortlist in the residual models.
            if name.endswith("four") or (k in ["N5", "N6"] and not name.endswith("one")):
                nearest = candidates(scores, ok, 4)
            win = 0
            sizes = []
            choices = []
            with path.open("wb") as f:
                f.write(struct.pack("<4sI", b"GN02", len(raw)))
                ix = 0
                for i, x in enumerate(raw):
                    before = f.tell()
                    best, donor = local[i], None
                    if not ok[i]:
                        for j in nearest[ix]:
                            assert ok[j]
                            if (i, j) not in cache:
                                cache[i, j] = compress(x, raw[j])
                            z = cache[i, j]
                            if len(z) + 2 < len(best) + (2 if donor is not None else 0):
                                best, donor = z, j
                        ix += 1
                    if donor is not None:
                        f.write(struct.pack("<IH", len(best) | 0x80000000, donor))
                        f.write(best)
                        win += 1
                    else:
                        put(f, best)
                    choices.append(-1 if donor is None else donor)
                    sizes.append(f.tell() - before)
            assert decode(path) == raw
            np.save(b / (name + ".donors.npy"), choices)
        assert sum(sizes) + 8 == path.stat().st_size
        res = dict(
            raw_B=int(lengths.sum()),
            full_B=path.stat().st_size,
            ratio=100 * (1 - path.stat().st_size / int(lengths.sum())),
            donors=win,
            new_B=int(np.sum(np.array(sizes)[~ok])),
        )
        np.save(b / (name + ".sizes.npy"), sizes)
        (b / (name + ".archive.json")).write_text(json.dumps(res))
        print(name, res, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        sys.argv[2:]
        or [f"N{i}" for i in range(8)]
        + ["M2", "M6", "M7", "N2random", "N2four", "N4four", "N5one", "N6one", "M2four", "M6four"],
    )
