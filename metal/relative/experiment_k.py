"""Frozen outer evaluation. Only the receiver's side stream contains source counts."""

from engine import gpu, load, plans, combine
from law import (
    time,
    Path,
    sys,
    np,
    json,
    PARTS,
    read,
    save,
    rank_cpu,
    table,
    dataset,
    base_law,
    BANK,
)
import struct
from reference import SEEDS, evaluate, queries, unpack, cdf, decode, checked, I
from experiment_j import descriptor

EXTRA = [
    "base",
    "overlap",
    "matched",
    "static",
    "fixed",
    "moving",
    "order",
    "width",
    "single",
    "shuffle",
    "clock",
    "weights",
]
KEYS = ["K" + str(i) for i in range(8)] + EXTRA


def run(t, r, w, j, part):
    out = w / part
    start = time.perf_counter()
    g, h, f, bank, cfg = load(t, r, w, part)
    plans_k, posterior = plans(cfg)
    y, q, ix, cnt = queries(g)
    old = j / part
    rows = []
    for row in read(out / "refs.json"):
        if row["model"] != "J0":
            continue
        seed = str(row["seed"])
        root = out / seed
        assert (root / "J0.jc").read_bytes() == (old / seed / "J0.jc").read_bytes()
        for ext in (".jc", ".npy"):
            (root / ("K0" + ext)).write_bytes((root / ("J0" + ext)).read_bytes())
        rows.append(dict(row, model="K0"))
    field, table0 = bank["flat"]
    raw_fields = {"mixed": field}
    st = time.perf_counter()
    P = base_law(g, h, q)
    prior_ms = 1000 * (time.perf_counter() - st)
    B = f.cpu(P, q)
    raw = {}
    for fast in (False, True):
        st = time.perf_counter()
        x, z = f.gpu(w, P, q, share=fast)
        z["batch_ms"] = prior_ms + 1000 * (time.perf_counter() - st)
        checked(x, B, z)
        raw[fast] = (x, z)
    assert np.array_equal(raw[0][0], raw[1][0])
    print("ranks", part, flush=True)
    R = {
        (key, mov): rank_cpu(dx, tab, q, B, mov)
        for key, (dx, tab) in bank.items()
        for mov in (0, 1)
    }
    # Randomize the candidate ordering within each eligibility mask.
    rng = np.random.default_rng(801)
    null = np.zeros_like(B)
    for i, b in enumerate(B):
        a = rng.permutation(np.flatnonzero(b))
        null[i, a] = 2 * np.cumsum(b[a]) - b[a] - 1
    from copy import copy

    shuffled = copy(field)
    delta = field.delta.copy()
    # Keep the same number of known texts, randomize their vintage order within
    # the observed prefix. Cumulative histograms must be invariant.
    for month in range(1, len(delta)):
        np.testing.assert_array_equal(
            delta[: month + 1].sum(0), delta[rng.permutation(month + 1)].sum(0)
        )
    # The clock control draws replacement documents only from the past.
    fresh = field.period > 0
    changes = delta.copy()
    # Under a stationary stream draw the same monthly volumes from past texts.
    for m in range(1, len(changes)):
        n = int(changes[m, 0].sum())
        docs = rng.choice(np.flatnonzero(~fresh), n, replace=True)
        changes[m] = 0
        # Recover each masked bit from the count inputs supplied by the training corpus.
        if m == 1:
            _, _, _, Z, _, _, _, _ = dataset(t, r, part)
            bits = np.array([a for row in field.rows for a in row])
        for col, k in enumerate(bits):
            changes[m, col] = np.bincount(
                2 * field.ctx[col, docs] + Z[docs, k], minlength=16
            ).reshape(8, 2)
    totals = changes.cumsum(0)
    shuffled.law = (totals[:, :, :, 1] + 0.5) / (totals.sum(3) + 1)
    R["clock", 1] = rank_cpu(shuffled, table(shuffled, np.ones(field.axes)), q, B, 1)
    R["shuffle", 1] = null
    plans_k["clock"] = {("clock", 1): cfg["gamma"]}
    plans_k["shuffle"] = {("shuffle", 1): cfg["gamma"]}
    # Mix using the K6 posterior but freeze every geometry at its first month.
    plans_k["weights"] = {(k, 0): sum(plans_k["K6"][k, m] for m in (0, 1)) for k in BANK}
    views = {}
    basis = []
    profiles = {}
    for key in ["base", "overlap"] + KEYS[1:8] + EXTRA[2:]:
        fast = key in ("K1", "K7")
        x, s = raw[fast]
        rule = struct.pack(
            "<BBHBH",
            48 + KEYS.index("K6" if key == "K7" else key),
            h,
            4096,
            max(map(len, field.rows)),
            128,
        )
        if key == "base":
            p, ans = B, x
            rule = descriptor("base", h, raw_fields)
            dev = dict(gpu_ms=s["gpu_ms"], buffer_B=s["buffer_B"], batch_ms=s["batch_ms"])
        elif key in ("overlap", "K1"):
            p = field.cpu(q, B, 2, int(fast))
            ans, dev = field.gpu(w, q, x, 2, int(fast), fast)
            rule = descriptor("J7" if fast else "J5", h, raw_fields)
        else:
            p = combine(B, R, plans_k[key])
            if key.startswith("K"):
                ans, dev = gpu(w, x, q, bank, plans_k[key], fast)
            else:
                ans, dev = None, None
        if key == "K6":
            check = (p, ans.tobytes())
        if key == "K7":
            assert np.array_equal(check[0], p) and check[1] == ans.tobytes()
        if dev is not None:
            if key != "base":
                dev["gpu_ms"] += s["gpu_ms"]
                dev["batch_ms"] += s["batch_ms"]
                dev["buffer_B"] = max(dev["buffer_B"], s["buffer_B"])
            stats = {k: dev[k] for k in ["gpu_ms", "batch_ms", "buffer_B"]}
            checked(ans, p, stats)
        else:
            stats = dict(gpu_ms=None, batch_ms=None, buffer_B=None, error=None)
        tab = cdf(p)
        for seed in SEEDS:
            root = out / str(seed)
            ref = next(a["archive_B"] for a in rows if a["model"] == "K0" and a["seed"] == seed)
            row = evaluate(
                root, key, seed, rule, p, ans if ans is not None else p, y, q, ix, cnt, stats, ref
            )
            if ans is None:
                row["delta_bits"] = None
            rows.append(row)
            file = root / (key + ".jc")
            ss, qr, ir, tail = unpack(file, rule, g.n)
            assert ss == seed and np.array_equal(q, qr)
            assert np.array_equal(np.c_[qr[ir], decode(tab, ir, tail)], y)
            if key in ("K1", "overlap", "base", "K7"):
                compare = (
                    (root / "K6.jc")
                    if key == "K7"
                    else (
                        old
                        / str(seed)
                        / ({"K1": "J7", "overlap": "J5", "base": "base"}[key] + ".jc")
                    )
                )
                assert file.read_bytes() == compare.read_bytes()
        print(
            part,
            key,
            round(row["r10"] * 100, 3),
            round(row["event_bits"], 6),
            row["archive_B"],
            row["gpu_ms"],
            flush=True,
        )
        if key == "base":
            I.H.projection(g, q, p, basis)
        if key.startswith("K"):
            view = I.H.prediction(p, q, ix, y, row)
            view["points"] = I.H.projection(g, q, p, basis)
            views[key] = view
        if key in ("K2", "K3", "K6", "fixed", "weights", "K5", "static"):
            profiles[key] = p
    transitions = {}
    for left, right in [("K2", "K3"), ("static", "K5"), ("fixed", "K6"), ("weights", "K6")]:
        a, b = profiles[left], profiles[right]

        def top(p):
            t = np.partition(p, -10, axis=1)[:, -10, None]
            return (p > t) + (p == t) * ((10 - (p > t).sum(1)) / (p == t).sum(1))[:, None]

        A, C = top(a), top(b)
        transitions[left + "->" + right] = dict(
            changed=int(np.any(A != C, axis=1).sum()),
            hits=int((A[ix, y[:, 1]] != C[ix, y[:, 1]]).sum()),
            tv=float(abs(a - b).sum(1).mean() / 2),
        )
    save(
        out / "eval.json",
        dict(
            rows=rows,
            posterior=posterior,
            transitions=transitions,
            seconds=time.perf_counter() - start,
        ),
    )
    (out / "views.json").write_text(json.dumps(views, separators=(",", ":")))
    print("verified", part, flush=True)


if __name__ == "__main__":
    for part in sys.argv[5:] or PARTS:
        run(*map(Path, sys.argv[1:5]), part)
