"""Measure the complete I6/I7 inference path, with one dispatch per operation."""

import tempfile, subprocess
import zstandard as zs
from mine import (
    Path,
    sys,
    time,
    np,
    setup,
    select,
    tables,
    states,
    encode,
    context,
    HERE,
    prior,
    PARTS,
    read,
    save,
    extend,
)
from structure import SEEDS, checkpoint
from motion import kernel


def device(root, Z, ok, rows):
    assert Z.shape[1] == 2048 and 0 < len(rows) <= 2048
    n = len(Z)
    bank = np.packbits(Z, axis=1, bitorder="little")
    rules = np.zeros((len(rows), 48), np.uint8)
    names = rules[:, :16].view("<u2")
    for j, axes in enumerate(rows):
        k = len(axes)
        w = states(Z, axes)
        miss, err, cond, _ = tables(np.bincount(w[ok], minlength=2**k), k)
        names[j, 0] = k
        names[j, 1 : 1 + k] = axes
        names[j, 6] = err[0]
        rules[j, 16 : 16 + 2**k] = cond.astype("u1") + 2 * miss
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        src = Path(tmp) / "in"
        out = Path(tmp) / "out"
        with src.open("wb") as f:
            np.array([n, len(rows), 2], "<u4").tofile(f)
            bank.tofile(f)
            rules.tofile(f)
        sec, size, dev = (
            subprocess.check_output(
                [root / "bin/response", HERE / "binary.metal", src, out], text=True
            )
            .strip()
            .split(",")
        )
        values = np.fromfile(out, "u1").reshape(n, len(rows), 4)
    cost = explicit(rules)
    return values, dict(gpu_ms=float(sec) * 1000, buffer_B=int(size), device=dev, law_B=cost)


def explicit(array):
    buf = np.ascontiguousarray(array).tobytes()
    blob = zs.ZstdCompressor(level=3).compress(buf)
    assert zs.ZstdDecompressor().decompress(blob) == buf
    return len(blob)


def checked_features(r, Z, ok, rows):
    values, meta = device(r, Z, ok, rows)
    cpu, info = encode(Z, ok, rows)
    for j, mat in enumerate(cpu):
        assert np.array_equal(values[:, :, j], mat.toarray())
    for key, mask in [("fit", ok), ("new", ~ok)]:
        if mask.any():
            assert info[key]["holes"] == int(values[mask, :, 3].sum())
            meta[key + "_messages_B"] = explicit(np.packbits(values[mask, :, 2], axis=1))
    return values, meta


def profile(t, r, part):
    out = r / part
    g, h, dim, a, X = context(t, part)
    setup_start = time.perf_counter()
    base, (_, Z, laws, _) = setup(g, X, out)
    conf = read(out / "laws.json")["mixed"]
    rows = select(laws, conf["cap"], conf["size"])
    values, meta = checked_features(r, Z, g.eligible, rows)
    from scipy import sparse

    model = extend(base, sparse.csr_matrix(values[:, :, 2]))
    meta["setup_s"] = time.perf_counter() - setup_start
    q = np.unique(np.loadtxt(g.d / "test.tsv", int)[:, 0])
    meta["queries"] = len(q)
    meta["nnz"] = model.z.nnz

    def single(seed, fast, capture=None):
        start = time.perf_counter()
        x = checkpoint(g.d, seed, h, dim)
        B = prior(g, q, "C" + str(h), h, x)
        E = prior(g, q, "E", h, x)
        a = time.perf_counter()
        y, m = model.gpu(r, B, q, trials=1, share=fast, capture=capture)
        b = time.perf_counter()
        p, u = kernel(r, [y.astype("f"), E, B, 0], once=True)
        end = time.perf_counter()
        return p, dict(
            seed=seed,
            shared=fast,
            gpu_ms=m["gpu_ms"] + u["gpu_ms"],
            marginal_batch_ms=1000 * (b - a),
            space_batch_ms=1000 * (end - b),
            wall_ms=1000 * (end - start),
            prior_ms=1000 * (a - start),
            peak_B=max(m["buffer_B"], u["buffer_B"]),
            groups=m.get("groups", len(q)),
            index_ms=m.get("setup_ms", 0),
        )

    # Warm-up and raw byte comparisons are outside the timed loops.
    raw = []
    p, ref = single(SEEDS[0], False, raw)
    v, test = single(SEEDS[0], True, raw)
    assert raw[0] == raw[1] and p.tobytes() == v.tobytes()
    del raw, p, v
    meta.update(groups=test["groups"], identical=True, coords_B=[])
    trials = []
    for seed in SEEDS:
        x = checkpoint(g.d, seed, h, dim)
        assert not x[:, dim:].any()
        meta["coords_B"].append(explicit(x[:, :dim]))
        for j in range(3):
            times = {}
            for mode in (0, 1):
                fast = bool(mode ^ ((seed + j) & 1))
                y, entry = single(seed, fast)
                times["I7" if fast else "I6"] = entry
                if mode == 0:
                    original = y
                else:
                    assert original.tobytes() == y.tobytes()
            assert times["I7"]["groups"] == test["groups"]
            trials.append(times)
    for name in ("I6", "I7"):
        meta[name] = {
            k: float(np.median([row[name][k] for row in trials]))
            for k in ref
            if k.endswith(("_B", "_ms"))
        }
    for key in ["gpu_ms", "wall_ms", "marginal_batch_ms"]:
        meta[key + "_saved_pct"] = 100 * (1 - meta["I7"][key] / meta["I6"][key])
    save(out / "sharing.json", dict(**meta, trials=trials))
    print(part, meta, flush=True)


if __name__ == "__main__":
    t, r = map(Path, sys.argv[1:3])
    for part in sys.argv[3:] or PARTS:
        profile(t, r, part)
