"""Self-contained, verified graph stream. Side information is paid even for a text tree."""

import json, struct, sys, time
from pathlib import Path
import numpy as np
import zstandard as zs
from model import Graph, Arithmetic, levels, prior, probs

R = 22
NORM = 1 << R
LOW = 1 << 31


def encode(cdf, i, j):
    state = LOW
    packed = bytearray()
    starts = cdf[i, j]
    widths = cdf[i, j + 1] - starts
    for a, b in zip(starts[::-1].tolist(), widths[::-1].tolist()):
        while state >= ((LOW >> R) << 8) * b:
            packed.append(state & 255)
            state >>= 8
        state = ((state // b) << R) + (state % b) + a
    return struct.pack("<Q", state) + bytes(packed[::-1])


def decode(cdf, rows, payload):
    (state,) = struct.unpack_from("<Q", payload)
    at = 8
    out = []
    for i in rows.tolist():
        a = state & (NORM - 1)
        row = cdf[i]
        j = int(row.searchsorted(a, side="right")) - 1
        out.append(j)
        state = int(row[j + 1] - row[j]) * (state >> R) + a - int(row[j])
        while state < LOW:
            state = (state << 8) + payload[at]
            at += 1
    if state != LOW or at != len(payload):
        raise ValueError("incomplete rANS stream")
    return np.array(out)


def cdf(base, x):
    pr = probs(base, x)
    n = len(base)
    # Reserve one count for each symbol, then round cumulative masses.
    c = np.empty((n, n + 1), "<i4")
    c[:, 0] = 0
    np.cumsum(pr, axis=1, out=pr)
    pr *= NORM - n
    c[:, 1:] = pr
    c[:, 1:] += np.arange(1, n + 1, dtype=np.int32)
    c[:, -1] = NORM
    return c


def zipmeta(raw):
    return zs.ZstdCompressor(level=3).compress(raw)


def address_bytes(a):
    if a is None:
        return b"\0"
    addr = a.addr.copy()
    if a.mode == 1:
        addr[:, 1] = np.minimum(addr[:, 1], a.cap)
        addr[:, 0] &= (1 << (2 * a.cap)) - 1
    else:
        addr[:, 0] &= (1 << (a.cap - 1)) - 1
    return bytes([a.mode + 1, a.cap]) + a.counts.astype("<u2").tobytes() + addr.T.copy().tobytes()


def header(g, i, a, x, scale):
    # A known original vertex order, no data-dependent side information outside the file.
    b = bytearray(struct.pack("<I", g.n))
    b += g.deg.astype("<u2").tobytes()
    b += np.bincount(i, minlength=len(g.active)).astype("<u2").tobytes()
    b += address_bytes(a)
    if x is None:
        b += b"\0"
    else:
        b += struct.pack("<Bf", x.shape[1], scale)
        b += x.T.astype("i1").tobytes()
    return zipmeta(b)


def restore(blob):
    if blob[:4] != b"AGC1":
        raise ValueError("unknown format")
    (size,) = struct.unpack_from("<I", blob, 4)
    b = zs.ZstdDecompressor().decompress(blob[8 : 8 + size])
    at = 0

    def read(t, num):
        nonlocal at
        a = np.frombuffer(b, dtype=t, count=num, offset=at)
        at += a.nbytes
        return a

    total = int(read("<u4", 1)[0])
    deg = read("<u2", total)
    active = np.flatnonzero(deg)
    degree = deg[active].astype(int)
    n = len(degree)
    out = read("<u2", n)
    mode = int(read("u1", 1)[0])
    base = np.broadcast_to(degree + 0.5, (n, n)).copy()
    np.fill_diagonal(base, 0)
    if mode:
        cap = int(read("u1", 1)[0])
        bins = read("<u2", cap + 1)
        addr = read("<u4", n * 2).reshape(2, n).T
        k = levels(addr, addr, mode - 1, cap)
        base *= prior(k, degree, bins)[k]
    dim = int(read("u1", 1)[0])
    x = None
    if dim:
        scale = float(read("<f4", 1)[0])
        x = read("i1", n * dim).reshape(dim, n).T.astype(float) * scale
    assert at == len(b)
    i = np.repeat(np.arange(n), out)
    j = decode(cdf(base, x), i, blob[8 + size :])
    assert (i < j).all() and np.array_equal(np.bincount(np.r_[i, j], minlength=n), degree)
    return np.stack([active[i], active[j]], axis=1)


def raw_layout(g, seed, model, dim=3):
    folder = g.d / str(seed)
    if model in ["mera2", "hierarchy"]:
        file = "coords_3d.bin" if model == "mera2" else "level2.bin"
        pos = (
            np.fromfile(folder / file, "<i2", offset=12)
            .reshape(g.n, 6)[g.active, :dim]
            .astype(float)
        )
        # Use the median nonzero training-edge distance as kernel length unit.
        i, j = g.ij
        r = np.linalg.norm(pos[i] - pos[j], axis=1)
        pos /= np.median(r[r > 0])
    else:
        pos = (
            np.fromfile(folder / (model + str(dim) + ".out"), "<f4")
            .reshape(-1, 4)[:, :dim]
            .astype(float)
        )
    assert np.isfinite(pos).all()
    return pos - pos.mean(axis=0)


def quant(pos, bits):
    limit = (1 << (bits - 1)) - 1
    scale = float(np.float32(np.max(abs(pos)) / limit))
    q = np.clip(np.rint(pos / scale), -limit, limit).astype("i1")
    return q, scale


def test_code(g, i, j, tree, pos, bits):
    if pos is None:
        q = None
        scale = 0
        x = None
    else:
        q, scale = quant(pos, bits)
        x = q.astype(float) * scale
    h = header(g, i, tree, q, scale)
    base = g.unweighted if tree is None else tree.base
    payload = encode(cdf(base, x), i, j)
    blob = b"AGC1" + struct.pack("<I", len(h)) + h + payload
    return blob, len(h) + 8


def sweep(g, seed, model, a):
    start = time.perf_counter()
    folder = g.d / str(seed)
    layout = {"textMera": "mera2", "textHierarchy": "hierarchy"}.get(model, model)
    i, j = np.triu(g.edges, 1).nonzero()
    target = np.stack([g.active[i], g.active[j]], axis=1)
    dims = [3] if layout not in ("text", "graph") else [1, 2, 3]
    sizes = {}
    details = {}
    for dim in [0] + dims:
        pos = raw_layout(g, seed, layout, dim) if dim else None
        for flag in [False, True]:
            name = ("T" if flag else "") + ("Z" + str(dim) if dim else "") or "0"
            best = None
            for bits in [3, 5, 8] if dim else [0]:
                blob, side = test_code(g, i, j, a if flag else None, pos, bits)
                if best is None or len(blob) < len(best[0]):
                    best = blob, side, bits
            blob, side, bits = best
            assert np.array_equal(restore(blob), target)
            (folder / (model + "-" + name + ".agc")).write_bytes(blob)
            sizes[name] = len(blob)
            details[name] = dict(side=side, payload=len(blob) - side, bits=bits)
    allowed = ["T"] + ["TZ" + str(d) for d in dims]
    selected = min(allowed, key=sizes.get)
    return dict(
        bytes=sizes,
        details=details,
        selected=selected,
        best=min(sizes, key=sizes.get),
        T_given_Z=sizes["Z3"] - sizes["TZ3"],
        Z_given_T=sizes["T"] - sizes["TZ3"],
        seconds=time.perf_counter() - start,
    )


def run(d):
    g = Graph(d)
    for seed in (42, 43, 44):
        text = Arithmetic(g, seed, "text")
        graph = Arithmetic(g, seed, "graph")
        out = {}
        for model in ("mera2", "hierarchy", "graph", "text", "plain", "textMera", "textHierarchy"):
            out[model] = sweep(
                g, seed, model, text if model.startswith("text") or model == "plain" else graph
            )
            print(seed, model, out[model]["bytes"], out[model]["seconds"], flush=True)
        (d / str(seed) / "codec.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
