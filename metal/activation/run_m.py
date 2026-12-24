"""Generate the monthly forecast stream, code it, and decode without outer labels."""

from law_m import (
    np,
    sys,
    Path,
    Memory,
    read,
    save,
    field_for,
    carrier,
    queries,
    checked,
    I,
    metrics,
    cdf,
    unpack,
    LOW,
    NORM,
    PARTS,
    metal as lift,
    schedule,
    restore,
)
from dynamics import LABELS, MAIN, KEYS, rollout, metal
from tune import load
from structure import context
from state import predict
import time, struct


def receive(path, rule, g, q, month, sim):
    seed, qr, ix, tail = unpack(path, rule, g.n)
    assert seed == 42 and np.array_equal(q, qr)
    ptr = 8
    state = struct.unpack_from("<Q", tail)[0]
    reconstructed = np.empty(len(ix), int)

    def reveal(ev, p, local):
        nonlocal state, ptr
        tab = cdf(p)
        for e, k in zip(ev, local):
            row = tab[k]
            a = state & (NORM - 1)
            j = int(row.searchsorted(a, side="right")) - 1
            reconstructed[e] = j
            state = int(row[j + 1] - row[j]) * (state // NORM) + a - int(row[j])
            while state < LOW:
                state = (state << 8) + tail[ptr]
                ptr += 1
        return reconstructed[ev]

    sim(ix, reveal, False)
    assert ptr == len(tail) and state == LOW
    return np.c_[qr[ix], reconstructed]


def run(t, u, out, r, part):
    folder = out / part
    cfg = read(folder / "layout.json")
    rows = cfg["rows"]
    g, h, _, _, feat = context(t, part)
    from law import Rules

    # K2 uses the 4096-column binary-feature base from the I setup.
    from reference import setup

    f = Rules(setup(g, feat, r / part)[0])
    plan = {("flat", 0): cfg["gamma"]}
    z = np.load(folder / "z.npy")
    base = np.load(folder / "base.npy")
    B = np.load(folder / "B.npy")
    clock = np.load(folder / "clock.npy")
    y, q, ix, n = queries(g)
    month = clock[q]
    order = np.argsort(month[ix], kind="stable")
    bank = field_for(z, rows, clock)

    def prior(fast):
        return carrier(out, g, h, f, bank, plan, q, fast)

    raw = {k: prior(k) for k in (False, True)}
    assert raw[0][0].tobytes() == raw[1][0].tobytes()
    bases = []
    I.H.projection(g, q, B, bases)
    scores, tracks, views = {}, {}, {}
    for label in LABELS:
        key = label if label in KEYS else "mixed128"
        X = np.load(folder / (key + ".npy"))

        def init():
            return Memory(z, rows[key], g.arcs)

        def sim(index, reveal, inspect):
            return rollout(init(), X, q, month, index, base, label, reveal, inspect)

        fast = label == "M7"
        x, a = raw[fast]
        st = time.perf_counter()
        if label in MAIN[:3]:
            orig = ["L4", "L6", "fixedTree"][MAIN.index(label)]
            pack, _ = schedule(init(), q, month, ix, orig, lambda evq, events, tab: y[events, 1])
            p = predict(base, *pack)
            ans, b = lift(out, x, pack, False)
        else:
            p, pack, track = sim(ix, lambda events, *_: y[events, 1], label in MAIN or label in KEYS)
            tracks[label] = track
            ans, b = metal(out, x, pack, fast) if label in MAIN else (None, None)
        stats = dict(gpu_ms=None, error=None, bit_error=None, buffer_B=None, stage_ms=None)
        if ans is not None:
            checked(ans, p, stats)
            stats.update(
                gpu_ms=a["gpu_ms"] + b["gpu_ms"],
                buffer_B=max(a["buffer_B"], b["buffer_B"]),
                stage_ms=b["gpu_ms"],
            )
        if label == "M6":
            ref = p, ans
            bench_pack = pack
        if fast:
            assert p.tobytes() == ref[0].tobytes() and ans.tobytes() == ref[1].tobytes()
        rule = struct.pack(
            "<BBHBH",
            144 + LABELS.index("M6" if fast else label),
            h,
            4096,
            max(map(len, rows[key])),
            len(rows[key]),
        )
        file = folder / (label + ".jc")
        row = I.archive(file, 42, rule, p, y[order], ix[order])
        if label in MAIN[:3]:
            back = restore(file, rule, g.n, base, q, clock, orig, init)
        else:
            back = receive(file, rule, g, q, month, sim)
        np.testing.assert_array_equal(back, y)
        per = np.stack([metrics(v, y[ix == i, 1]) for i, v in enumerate(p)])
        if label in MAIN[:3]:
            np.testing.assert_allclose(per, np.load(u / part / (orig + ".npy")), rtol=0, atol=1e-12)
            assert row["archive_B"] == (u / part / (orig + ".jc")).stat().st_size
        if fast:
            assert file.read_bytes() == (folder / "M6.jc").read_bytes()
        np.save(folder / (label + ".per.npy"), per)
        row.update(
            r10=per[:, 0].mean(),
            mrr=per[:, 1].mean(),
            event_bits=np.average(per[:, 2], weights=n),
            **stats
        )
        if ans is not None:
            err = abs(-np.log2(ans[ix, y[:, 1]].astype(float)).mean() - row["event_bits"])
            assert err < 1e-4
            row["bit_error"] = err
        row["net_B"] = scores.get("M0", row)["archive_B"] - row["archive_B"]
        scores[label] = row
        if label in MAIN:
            view = I.H.prediction(p, q, ix, y, row)
            view["points"] = I.H.projection(g, q, p, bases)
            views[label] = view
        print(
            part,
            label,
            round(row["r10"] * 100, 4),
            round(row["event_bits"], 6),
            row["archive_B"],
            round(time.perf_counter() - st, 2),
            flush=True,
        )
    save(folder / "scores.json", dict(scores=scores, tracks=tracks, months=cfg["months"]))
    save(folder / "views.json", views)
    trials = []
    for rep in range(-1, 9):
        trial = {}
        for turn in range(2):
            fast = bool((rep + turn) % 2)
            raw, a = prior(fast)
            ans, b = metal(out, raw, bench_pack, fast)
            assert ans.tobytes() == ref[1].tobytes()
            trial["M7" if fast else "M6"] = dict(
                gpu_ms=a["gpu_ms"] + b["gpu_ms"],
                wall_ms=a["wall_ms"] + b["wall_ms"],
                stage_ms=b["gpu_ms"],
                base_ms=a["gpu_ms"],
                buffer_B=max(a["buffer_B"], b["buffer_B"]),
            )
        if rep >= 0:
            trials.append(trial)
    data = dict(
        trials=trials,
        device=b["device"],
        lookups=len(bench_pack[2]) * g.n,
        entries=len(bench_pack[2]) * 16,
        identical=True,
    )
    for k in ["M6", "M7"]:
        data[k] = {key: float(np.median([x[k][key] for x in trials])) for key in trial[k]}
    for key in ["gpu_ms", "wall_ms", "stage_ms"]:
        data[key + "_wins"] = sum(t["M6"][key] > t["M7"][key] for t in trials)
    save(folder / "timing.json", data)
    print("verified", part, data["M6"], data["M7"], flush=True)


if __name__ == "__main__":
    for part in sys.argv[5:] or PARTS:
        run(*map(Path, sys.argv[1:5]), part)
