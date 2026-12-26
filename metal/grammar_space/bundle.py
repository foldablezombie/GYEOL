"""Self-contained AA5-7 archives. A directory contains one header plus
the selected view/body files. The reader has no access to reference labels."""

import sys, struct, subprocess as sp, time, json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import zstandard as zstd
from model import ROOT

sys.path.insert(0, str(Path("metal/induction").resolve()))
from archive import read, write, exact, unpack

Z = zstd.ZstdCompressor(level=3, write_checksum=True)
D = zstd.ZstdDecompressor()


def u(v):
    return struct.pack("<I", v)


def num(f):
    return struct.unpack("<I", exact(f, 4))[0]


def meta(p, n, m):
    # No separate weights file is needed for decoding.
    model = (
        (p / "universal").read_bytes()
        if m == 5
        else (p / "basis").read_bytes() + (p / "weights").read_bytes()
    )
    with (p / f"h{m}").open("wb") as f:
        f.write(b"AA01" + u(m) + u(n))
        write(f, Z.compress((p / "g6.tsv").read_bytes()))
        write(f, Z.compress(model))


def load(p, m):
    with (p / f"h{m}").open("rb") as f:
        assert exact(f, 4) == b"AA01" and num(f) == m
        n = num(f)
        g = D.decompress(read(f))
        x = np.frombuffer(D.decompress(read(f)), np.uint8)
        assert not f.read(1)
    if m == 5:
        q = np.broadcast_to(x, (n, 256)).astype("<u4")
    else:
        b = x[:4096].reshape(16, 256)
        w = x[4096:].reshape(n, 16)
        q = (w.astype("i") @ b).astype("<u4")
    return g, q


def simple(p, n):
    with (p / "view.trim").open("rb") as s, (p / "compact.gyl").open("wb") as f:
        f.write(b"GYL1" + u(n))
        for _ in range(n + 1):
            write(f, Z.compress(read(s)))
        assert not s.read(1)


def pack(p, n, k):
    t = time.perf_counter()
    with ExitStack() as x:
        jobs = {}
        for m in (5, 6):
            g, q = load(p, m)
            out = x.enter_context((p / f"{k}{m}.tmp").open("wb"))
            job = x.enter_context(
                sp.Popen(
                    [ROOT / "codec", "encode", "-", str(n)], stdin=sp.PIPE, stdout=out
                )
            )
            write(job.stdin, g)
            jobs[m] = (job, q)
        with (p / f"{k}.parts").open("rb") as s:
            for i in range(n):
                tags = read(s)
                for job, rows in jobs.values():
                    job.stdin.write(rows[i].tobytes())
                    write(job.stdin, tags)
                for j in range(2):
                    s.seek(num(s), 1)
            assert not s.read(1)
        for job, _ in jobs.values():
            job.stdin.close()
            if job.wait():
                raise RuntimeError("ANS encode")
    with ExitStack() as x:
        s = x.enter_context((p / f"{k}.parts").open("rb"))
        src = {m: x.enter_context((p / f"{k}{m}.tmp").open("rb")) for m in (5, 6)}
        outs = {
            m: x.enter_context((p / f"{k}{m}.aa").open("wb"))
            for m in ((5, 6) if k == "view" else (5, 6, 7))
        }
        for m, out in outs.items():
            out.write(b"AAE1" + u(m) + u(n))
        for i in range(n):
            size = u(num(s))
            s.seek(struct.unpack("<I", size)[0], 1)
            args = read(s)
            lit = read(s)
            codes = {m: read(z) for m, z in src.items()}
            kept = Z.compress(u(len(args)) + args + lit) if k == "full" else None
            trimmed = Z.compress(args)
            for m, out in outs.items():
                out.write(size)
                write(out, codes[min(m, 6)])
                write(out, trimmed if k == "view" or m == 7 else kept)
        assert not s.read(1) and all(not z.read(1) for z in src.values())
    for m in (5, 6):
        (p / f"{k}{m}.tmp").unlink()
    print("encoded", p, k, round(time.perf_counter() - t, 3), flush=True)


def decode(p, k, m, dest):
    # Everything read for reconstruction comes from the compressed bundle.
    t = time.perf_counter()
    g, rows = load(p, min(m, 6))
    lossy = k == "view" or m == 7
    with (p / f"{k}{m}.aa").open("rb") as s, dest.open("wb") as out:
        assert exact(s, 4) == b"AAE1" and num(s) == m and num(s) == len(rows)
        with sp.Popen(
            [ROOT / "codec", "lossy" if lossy else "decode", "-", str(len(rows))],
            stdin=sp.PIPE,
            stdout=out,
        ) as job:
            w = job.stdin
            write(w, g)
            for row in rows:
                w.write(row.tobytes() + exact(s, 4))
                write(w, read(s))
                payload = D.decompress(read(s), max_output_size=200000000)
                if lossy:
                    args, lit = payload, b""
                else:
                    count = 4 + struct.unpack("<I", payload[:4])[0]
                    args, lit = payload[4:count], payload[count:]
                write(w, args)
                write(w, lit)
            w.close()
            if job.wait():
                raise RuntimeError("ANS decode")
        assert not s.read(1)
    return time.perf_counter() - t


def check(p, n, k):
    import filecmp

    stats = {}
    if k == "view":
        for src, name in [("g6", "source"), ("compact", "plain")]:
            t = time.perf_counter()
            with (p / name).open("wb") as f:
                unpack(p / (src + ".gyl"), f)
            stats[name] = time.perf_counter() - t
        assert filecmp.cmp(p / "plain", p / "view.trim", shallow=False)
    for m in (5, 6, 7) if k == "full" else (5, 6):
        dst = p / f"{k}.out"
        stats[str(m)] = decode(p, k, m, dst)
        if k == "view" or m == 7:
            assert filecmp.cmp(p / f"{k}.trim", dst, shallow=False)
        else:
            with (ROOT.parent / "induction/g6.gyl").open("rb") as r, dst.open(
                "rb"
            ) as s:
                assert exact(r, 4) == b"GYL1" and num(r) == n
                for i in range(n + 1):
                    assert D.decompress(read(r)) == read(s), i
                assert not r.read(1) and not s.read(1)
        if k == "view" and m == 6:
            dst.replace(p / "restored")
        else:
            dst.unlink()
    (p / f"{k}.checked").write_text(json.dumps(stats))
    print(p, k, "round trips", n, stats, flush=True)


if __name__ == "__main__":
    for name, k in [("sim", "view"), ("real", "view"), ("real", "full")]:
        if len(sys.argv) > 1 and k not in sys.argv[1:]:
            continue
        p = ROOT / name
        n = 512 if name == "sim" else 40000
        if k == "view":
            simple(p, n)
            for m in (5, 6):
                meta(p, n, m)
        pack(p, n, k)
        check(p, n, k)
