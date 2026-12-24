"""Prospective citation evaluation with a frozen vocabulary and monthly text updates."""

import struct
from reference import (
    np,
    time,
    Path,
    sys,
    json,
    I,
    read,
    save,
    SEEDS,
    PARTS,
    evaluate,
    queries,
    unpack,
    cdf,
    decode,
    checked,
)
from field import SPECS, prepare, base_law


def descriptor(key, h, fields):
    if key == "base":
        return struct.pack("<BBH", 8, h, 4096)
    name = "J6" if key == "J7" else key
    field = fields[SPECS[name][0]]
    # One recipe byte fixes metric, clock and kernel. No extra byte for sharing.
    return struct.pack(
        "<BBHBH", 16 + list(SPECS).index(name), h, 4096, max(map(len, field.rows)), len(field.rows)
    )


def verify(root, g, h, f, fields, y):
    # Reconstruct all queries from the side stream. No target is used for scoring.
    anchor = None
    for key in ["base", *SPECS]:
        messages = []
        for s in SEEDS:
            seed, q, ix, tail = unpack(
                root / str(s) / (key + ".jc"), descriptor(key, h, fields), g.n
            )
            assert seed == s
            if anchor is None:
                anchor = q
                B = f.cpu(base_law(g, h, q), q)
            assert np.array_equal(q, anchor)
            messages.append((ix, tail))
        if key == "base":
            p = B
        else:
            group, mode, moving, _ = SPECS[key]
            p = fields[group].cpu(q, B, mode, moving)
        tab = cdf(p)
        for ix, tail in messages:
            assert np.array_equal(np.c_[q[ix], decode(tab, ix, tail)], y)


def run(t, r, o, part):
    out = o / part
    refs = read(out / "refs.json")
    start = time.perf_counter()
    g, h, f, fields, new = prepare(t, r, part)
    setup_s = time.perf_counter() - start
    y, q, ix, cnt = queries(g)
    st = time.perf_counter()
    P = base_law(g, h, q)
    prior_ms = 1000 * (time.perf_counter() - st)
    B = f.cpu(P, q)
    bank = {}
    for fast in (False, True):
        st = time.perf_counter()
        raw, z = f.gpu(o, P, q, share=fast)
        z["batch_ms"] = 1000 * (time.perf_counter() - st) + prior_ms
        checked(raw, B, z)
        bank[fast] = (raw, z)
    assert np.array_equal(bank[0][0], bank[1][0])
    rows = refs.copy()
    for key in ["base", *SPECS]:
        if key == "base":
            p = B
            gpu, s = bank[0]
            dev = {k: s[k] for k in ["gpu_ms", "batch_ms", "buffer_B", "error"]}
        else:
            group, mode, moving, fast = SPECS[key]
            field = fields[group]
            raw, s = bank[fast]
            gpu, z = field.gpu(o, q, raw, mode, moving, fast)
            p = field.cpu(q, B, mode, moving)
            dev = dict(
                gpu_ms=s["gpu_ms"] + z["gpu_ms"],
                batch_ms=s["batch_ms"] + z["batch_ms"],
                buffer_B=max(z["buffer_B"], s["buffer_B"]),
                error=checked(gpu, p, {})["error"],
            )
        if key == "J6":
            reference = (gpu.tobytes(), p.copy())
        if key == "J7":
            assert reference[0] == gpu.tobytes() and np.array_equal(reference[1], p)
        rule = descriptor(key, h, fields)
        # No coordinate seed enters J2-J7. The three streams use the same prediction.
        for seed in SEEDS:
            root = out / str(seed)
            size = next(z["archive_B"] for z in refs if z["seed"] == seed and z["model"] == "J0")
            row = evaluate(root, key, seed, rule, p, gpu, y, q, ix, cnt, dev, size)
            rows.append(row)
            if key == "J7":
                assert (root / "J6.jc").read_bytes() == (root / "J7.jc").read_bytes()
        print(
            part,
            key,
            round(row["r10"] * 100, 4),
            round(row["event_bits"], 6),
            row["archive_B"],
            round(dev["gpu_ms"], 2),
            flush=True,
        )
        if key.startswith("J"):
            view = I.H.prediction(p, q, ix, y, row)
            (out / (key + ".json")).write_text(json.dumps(view, separators=(",", ":")))
    verify(out, g, h, f, fields, y)
    save(
        out / "eval.json",
        dict(
            rows=rows,
            months=new.tolist(),
            setup_s=setup_s,
            total_s=time.perf_counter() - start,
            queries=len(q),
            events=len(y),
            h=h,
        ),
    )
    print("verified", part, flush=True)


if __name__ == "__main__":
    t, r, o = map(Path, sys.argv[1:4])
    for part in sys.argv[4:] or PARTS:
        run(t, r, o, part)
