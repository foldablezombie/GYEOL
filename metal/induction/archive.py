"""Self-contained grammar + document frames. Only zstandard is external."""

import argparse
import struct
import sys
from pathlib import Path
import zstandard as zstd


def exact(f, n):
    if not 0 <= n <= 200_000_000:
        raise ValueError("bad length")
    s = f.read(n)
    if len(s) != n:
        raise EOFError("short frame")
    return s


def read(f):
    return exact(f, struct.unpack("<I", exact(f, 4))[0])


def write(f, s):
    f.write(struct.pack("<I", len(s)))
    f.write(s)


def pack(home, level, docs):
    src = home / ("s%d" % level) if level else home.parent / "multi-p1/raw"
    dest = home / ("g%d.gyl" % level)
    grammar = (home / ("g%d.tsv" % level)).read_bytes() if level else b""
    compressor = zstd.ZstdCompressor(level=3, write_checksum=True)
    with src.open("rb") as f, dest.open("wb") as out:
        out.write(b"GYL1" + struct.pack("<I", docs))
        write(out, compressor.compress(grammar) if grammar else b"")
        for _ in range(docs):
            write(out, compressor.compress(read(f)))
        if f.read(1):
            raise ValueError("extra documents")
    print(dest, dest.stat().st_size)


def unpack(filename, out):
    dec = zstd.ZstdDecompressor()
    with filename.open("rb") as f:
        if exact(f, 4) != b"GYL1":
            raise ValueError("bad magic")
        (count,) = struct.unpack("<I", exact(f, 4))
        g = read(f)
        write(out, dec.decompress(g) if g else b"")
        for _ in range(count):
            write(out, dec.decompress(read(f)))
        if f.read(1):
            raise ValueError("trailing data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--pack", type=int, choices=[0, 1, 4, 5, 6])
    parser.add_argument("--count", type=int, default=40000)
    args = parser.parse_args()
    if args.pack is None:
        unpack(args.path, sys.stdout.buffer)
    else:
        pack(args.path.resolve(), args.pack, args.count)
