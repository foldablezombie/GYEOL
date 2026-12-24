"""Input for two isolated evaluations. Text lengths in the framing are byte counts."""

import json, sys, gzip, struct, zlib, hashlib
from pathlib import Path
import numpy as np, zstandard as zs

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if __name__ == "__main__" else None


def frames(file):
    with file.open("rb") as f:
        while h := f.read(4):
            (n,) = struct.unpack("<I", h)
            s = f.read(n)
            assert len(s) == n
            yield s


def put(f, s):
    f.write(struct.pack("<I", len(s)))
    f.write(s)


def prefix(s):
    # Split at a line boundary. formula.py excludes straddling answers.
    cut = len(s) * 3 // 4
    j = s.rfind("\n", 0, cut)
    return j if j > 0 else cut


def local(x, k):
    if k == 1:
        return zs.ZstdCompressor(level=3).compress(x)
    z = zlib.compressobj(6, zlib.DEFLATED, 15, 8, zlib.Z_HUFFMAN_ONLY)
    return z.compress(x) + z.flush()


def main(d, b):
    t = d / "arxiv-t1/base"
    ids = (t / "strict/time/ids.txt").read_text().splitlines()
    ok = np.load(t / "strict/time/eligible.npy")
    assert (
        ok.sum() == 8467
        and len(ids) == len(set(ids)) == 10000
        and ids == (t / "corpus/ids.txt").read_text().splitlines()
    )
    assert np.array_equal(ok, [k[:4] <= "1709" for k in ids])
    with (b / "input").open("wb") as f, (b / "unseen").open("wb") as h:
        for i, line in enumerate((t / "corpus/texts.jsonl").open()):
            s = json.loads(line)
            put(f, s.encode())
            if not ok[i]:
                put(h, s[: prefix(s)].encode())
        assert i == 9999
    ok.astype("u1").tofile(b / "past")
    src = d / "iso-v1/0.gz"
    assert (
        hashlib.sha256(src.read_bytes()).hexdigest()
        == "0bac07f4441c5bd38bdb1c5c246a030355e466b1e00c4c707ed98eeca03bc365"
    )
    lookup = set(ids)
    raw = {}
    for line in gzip.open(src):
        doc = json.loads(line)
        if doc["id"] in lookup:
            raw[doc["id"]] = doc["text"].encode()
    print(len(raw), sum(map(len, raw.values())), flush=True)
    with (b / "raw").open("wb") as f:
        for i in ids:
            put(f, raw[i])
    del raw
    for k in [1, 0]:
        path = b / f"N{k}.arc"
        with path.open("wb") as f:
            f.write(struct.pack("<4sI", b"GN01" if k else b"GN00", len(ids)))
            for x in frames(b / "raw"):
                put(f, local(x, k))
        with path.open("rb") as f:
            f.read(8)
            for x in frames(b / "raw"):
                z = f.read(struct.unpack("<I", f.read(4))[0])
                assert x == (zs.ZstdDecompressor().decompress(z) if k else zlib.decompress(z))
            assert not f.read()
        print(k, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main(root, Path(sys.argv[2]))
