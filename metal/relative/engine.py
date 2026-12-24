"""GPU and independent CPU paths. A plan holds the signed coefficients of centered ranks."""

import tempfile, subprocess, struct
from law import (
    ROOT,
    BANK,
    Field,
    dataset,
    rank_cpu,
    table,
    base_law,
    time,
    Path,
    np,
    sys,
    softmax,
    PARTS,
    read,
    save,
)


def gpu(root, base, q, bank, plan, share=False):
    begin = time.perf_counter()
    order = np.argsort(next(iter(bank.values()))[0].period[q], kind="stable")
    reused = 0
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        a, b = Path(tmp) / "in", Path(tmp) / "out"
        last = None
        with a.open("wb") as stream:
            stream.write(struct.pack("<III", base.shape[1], len(q), len(plan)))
            base[order].astype("<f4").tofile(stream)
            for (key, mov), factor in plan.items():
                field, t = bank[key]
                vintage = field.vintage(q[order], mov)
                skip = int((vintage == 0).sum()) if share and mov and last == (key, 0) else 0
                periods = int(vintage.max()) + 1
                reused += skip
                stream.write(struct.pack("<IIIf", field.axes, periods, skip, factor))
                field.ctx.tofile(stream)
                t[:periods].tofile(stream)
                np.column_stack((q[order], vintage)).astype("<u4").tofile(stream)
                last = (key, mov)
        sec, n, device = (
            subprocess.check_output([root / "bin/relative", ROOT / "rank.metal", a, b], text=True)
            .strip()
            .split(",")
        )
        y = np.fromfile(b, "<f4").reshape(base.shape)[np.argsort(order)]
    assert np.allclose(y.sum(1), 1, atol=3e-5) and np.array_equal(y > 0, base > 0)
    return y, dict(
        gpu_ms=float(sec) * 1000,
        buffer_B=int(n),
        device=device,
        reused=reused,
        batch_ms=(time.perf_counter() - begin) * 1000,
    )


def combine(B, R, plan):
    y = B.copy()
    for key, a in plan.items():
        y += B * a * R[key]
    return y


def plans(cfg):
    models = cfg["bank"]
    m = "mixed128"

    def mixed(keys, clocks, null):
        keys = [(k, i) for k in keys for i in clocks]
        laws = [models[k][str(i)] for k, i in keys]
        # Half the prior on no geometry, the remainder uniform on the requested family.
        logs = [a["log_bf"] for a in laws] + ([np.log(len(keys))] if null else [])
        w = softmax(logs)
        return {k: float(x * a["gamma"]) for k, x, a in zip(keys, w, laws)}, dict(
            zip([k + str(i) for k, i in keys] + ["base"], w.tolist())
        )

    p = {
        "K2": {("flat", 0): cfg["gamma"]},
        "K3": {("flat", 1): cfg["gamma"]},
        "matched": {("flat", 1): cfg["control"]},
        "static": {(m, 0): models[m]["0"]["gamma"]},
        "K4": {(m, 1): models[m]["1"]["gamma"]},
    }
    posterior = {}
    for name, keys, times, null in [
        ("K5", [m], [0, 1], False),
        ("K6", BANK, [0, 1], True),
        ("fixed", BANK, [0], True),
        ("moving", BANK, [1], True),
        ("order", ["pair128", m], [0, 1], True),
        ("width", ["mixed64", m], [0, 1], True),
        ("single", [m], [0, 1], True),
    ]:
        p[name], posterior[name] = mixed(keys, times, null)
    p["K7"] = p["K6"]
    return p, posterior


def load(t, r, w, part):
    cfg = read(w / part / "fit.json")
    g, h, f, Z, rows, _, clock, new = dataset(t, r, part)
    bank = {}
    for k, v in rows.items():
        field = Field(Z, v, clock)
        bank[k] = (field, table(field, np.array(cfg["bank"][k]["weights"])))
    bank["flat"] = (field, table(field, np.ones(field.axes)))
    return g, h, f, bank, cfg


def test(w):
    rng = np.random.default_rng(19)
    for n in [381, 10000]:
        z = rng.integers(2, size=(n, 7), dtype="u1")
        field = Field(z, [(0, 1), (0, 2, 4), (0, 3, 5, 6)], np.arange(n) * 3 // n)
        q = np.array([n - 2, 0, n // 2, 5])
        B = rng.random((4, n))
        B[:, ::5] = 0
        B /= B.sum(1, keepdims=True)
        t = table(field, np.ones(field.axes))
        plan = {("a", 0): 0.3, ("a", 1): -0.2}
        R = {k: rank_cpu(field, t, q, B, k[1]) for k in plan}
        p = combine(B, R, plan)
        a, _ = gpu(w, B, q, {"a": (field, t)}, plan)
        b, _ = gpu(w, B, q, {"a": (field, t)}, plan, True)
        assert a.tobytes() == b.tobytes()
        np.testing.assert_allclose(a, p, atol=1e-8, rtol=1e-5)
    print("PASS ties, masks, rank scan, odd sizes, full width and sharing")


if __name__ == "__main__":
    test(Path(sys.argv[1]))
