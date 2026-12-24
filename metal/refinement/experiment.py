"""L0-L7 and matched controls. Chronological rANS replay only sees decoded prefixes."""

import struct, subprocess, tempfile, time, sys
from pathlib import Path
import numpy as np
from state import Memory, profile, predict, ROOT
from engine import gpu, plans, load, combine
from law import base_law, rank_cpu, dataset, save
from reference import queries, checked, unpack, I, metrics, cdf, decode
from codec import NORM, LOW

NAMES = ["L" + str(i) for i in range(8)] + [
    "fixedTree",
    "coarseMove",
    "pair128",
    "mixed64",
    "fullMove",
    "pair64",
]
SPECS = {"L3": "coarse", "L4": "full", "coarseMove": "coarse", "fullMove": "full"}
STATIC = {"L3", "L4", "L5"}
timer = time.perf_counter


def metal(out, base, pack, share):
    words, indices, cells = pack
    st = timer()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        a, b = Path(tmp) / "in", Path(tmp) / "out"
        with a.open("wb") as f:
            f.write(struct.pack("<5I", base.shape[1], len(base), len(words), len(cells), share))
            for v, dtype in [(base, "<f4"), (words, "u1"), (indices, "<u4"), (cells, "<f4")]:
                v.astype(dtype, copy=False).tofile(f)
        sec, buf, device = (
            subprocess.check_output([out / "bin/refine", ROOT / "refine.metal", a, b], text=True)
            .strip()
            .split(",")
        )
        ans = np.fromfile(b, "<f4").reshape(base.shape)
    assert np.allclose(ans.sum(1), 1, atol=2e-6) and np.array_equal(ans > 0, base > 0)
    return ans, dict(
        gpu_ms=float(sec) * 1000, buffer_B=int(buf), device=device, wall_ms=(timer() - st) * 1000
    )


def make_mem(z, rows, arcs, label):
    return Memory(z, rows[label if label in rows else "mixed128"], arcs)


def schedule(mem, q, month, ix, label, reveal):
    # reveal is called only after constructing ALL lookup tables of that month.
    order = np.arange(len(mem.words))
    indices = np.empty((len(q), len(order)), int)
    tabs = []
    track = []
    old = None
    for m in np.unique(month):
        src = np.flatnonzero(month == m)
        events = np.flatnonzero(month[ix] == m)
        parts = (
            old
            if old is not None and label == "fixedTree"
            else mem.partition(SPECS.get(label, "mdl"))
        )
        cells, offsets, info = mem.table(parts)
        at = offsets[order, mem.words[:, q[src]].T]
        indices[src] = at + sum(map(len, tabs))
        tabs.append(cells)
        info.update(
            period=int(m),
            events=len(events),
            known=int(mem.count[0].sum()),
            changed=0 if old is None else int(np.any(old != parts, axis=1).sum()),
        )
        track.append(info)
        old = parts
        observed = reveal(src, events, (mem.words, at, cells))
        if label not in STATIC:
            mem.observe(np.c_[q[ix[events]], observed])
    return (mem.words, indices, np.vstack(tabs)), track


def restore(path, rule, n, base, expected, clock, label, init):
    seed, q, ix, tail = unpack(path, rule, n)
    assert seed == 42 and np.array_equal(q, expected)
    order = np.argsort(clock[q[ix]], kind="stable")
    if label in NAMES[:3]:
        return np.c_[q[ix], decode(cdf(base), ix[order], tail)[np.argsort(order)]]
    ptr = 8
    state = struct.unpack_from("<Q", tail)[0]
    restored = np.empty(len(ix), int)

    def reveal(src, events, pack):
        nonlocal state, ptr
        tab = cdf(predict(base[src], *pack))
        for e in events:
            row = tab[np.searchsorted(src, ix[e])]
            a = state & (NORM - 1)
            j = int(row.searchsorted(a, side="right")) - 1
            restored[e] = j
            state = int(row[j + 1] - row[j]) * (state // NORM) + a - int(row[j])
            while state < LOW:
                state = (state << 8) + tail[ptr]
                ptr += 1
        return restored[events]

    schedule(init(), q, clock[q], ix, label, reveal)
    assert state == LOW and ptr == len(tail)
    return np.c_[q[ix], restored]


def carrier(out, g, h, f, bank, plan, q, fast=False):
    st = timer()
    raw, a = f.gpu(out, base_law(g, h, q), q, trials=1, share=fast)
    x, b = gpu(out, raw, q, bank, plan, fast)
    return x, dict(
        gpu_ms=a["gpu_ms"] + b["gpu_ms"],
        wall_ms=1000 * (timer() - st),
        buffer_B=max(a["buffer_B"], b["buffer_B"]),
        device=b["device"],
    )


def bench(out, g, h, f, bank, plan, q, pack):
    trials = []
    for rep in range(-1, 9):
        trial = {}
        for turn in range(2):
            fast = bool((rep + turn) % 2)
            raw, a = carrier(out, g, h, f, bank, plan, q, fast)
            ans, b = metal(out, raw, pack, fast)
            if turn == 0:
                ref = ans
            else:
                assert ans.tobytes() == ref.tobytes()
            trial["L7" if fast else "L6"] = dict(
                gpu_ms=a["gpu_ms"] + b["gpu_ms"],
                wall_ms=a["wall_ms"] + b["wall_ms"],
                ratio_gpu_ms=b["gpu_ms"],
                base_gpu_ms=a["gpu_ms"],
                buffer_B=max(a["buffer_B"], b["buffer_B"]),
            )
        if rep >= 0:
            trials.append(trial)
    data = dict(
        trials=trials,
        device=a["device"],
        lookups=len(q) * g.n * len(pack[0]),
        entries=len(pack[2]),
        identical=True,
    )
    for k in ["L6", "L7"]:
        data[k] = {key: float(np.median([x[k][key] for x in trials])) for key in trial[k]}
    for key in ["gpu_ms", "wall_ms", "ratio_gpu_ms"]:
        data[key + "_wins"] = sum(t["L6"][key] > t["L7"][key] for t in trials)
    return data


def run(t, r, w, out, part):
    folder = out / part
    folder.mkdir(parents=True, exist_ok=True)
    print(part, "prepare", flush=True)
    g, h, f, bank, cfg = load(t, r, w, part)
    _, _, _, z, rows, _, clock, months = dataset(t, r, part)
    plan = plans(cfg)[0]
    y, q, ix, n = queries(g)
    chronological = np.argsort(clock[q[ix]], kind="stable")
    B = f.cpu(base_law(g, h, q), q)
    keys = ["K2", "K3", "K6"]
    basis = []
    I.H.projection(g, q, B, basis)
    scores, views, shapes, tracks = {}, {}, {}, {}
    for label in NAMES:
        init = lambda: make_mem(z, rows, g.arcs, label)
        fast = label == "L7"
        if label in NAMES[:3]:
            k = keys[int(label[1])]
            ranks = {(a, b): rank_cpu(*bank[a], q, B, b) for a, b in plan[k]}
            p = combine(B, ranks, plan[k])
            del ranks
            ans, dev = carrier(out, g, h, f, bank, plan[k], q)
            if label == "L0":
                base = p
                metal_base = ans
                base_stats = dev.copy()
            start = p
        else:
            st = timer()
            mem = init()
            pack, track = schedule(
                mem, q, clock[q], ix, label, lambda src, events, table: y[events, 1]
            )
            prep = 1000 * (timer() - st)
            tracks[label] = track
            if not fast:
                mem = init()
                shapes[label] = profile(mem, mem.partition(SPECS.get(label, "mdl")), g.eligible)
            else:
                shapes[label] = shapes["L6"]
            start = base
            p = predict(base, *pack)
            raw, a = (
                carrier(out, g, h, f, bank, plan["K2"], q, True) if fast else (metal_base, base_stats)
            )
            ans, b = metal(out, raw, pack, fast)
            dev = dict(
                gpu_ms=a["gpu_ms"] + b["gpu_ms"],
                wall_ms=a["wall_ms"] + b["wall_ms"],
                buffer_B=max(a["buffer_B"], b["buffer_B"]),
                prep_ms=prep,
                ratio_gpu_ms=b["gpu_ms"],
            )
            if label == "L6":
                ref = p, ans
                bench_pack = pack
            if fast:
                assert ref[0].tobytes() == p.tobytes() and ans.tobytes() == ref[1].tobytes()
        checked(ans, p, dev)
        rule = struct.pack(
            "<BBHBH",
            112 + NAMES.index("L6" if fast else label),
            h,
            4096,
            max(map(len, rows["mixed128"])),
            128,
        )
        file = folder / (label + ".jc")
        row = I.archive(file, 42, rule, p, y[chronological], ix[chronological])
        back = restore(file, rule, g.n, start, q, clock, label, init)
        np.testing.assert_array_equal(back, y)
        per = np.stack([metrics(a, y[ix == i, 1]) for i, a in enumerate(p)])
        if label in NAMES[:3]:
            np.testing.assert_allclose(per, np.load(w / part / "42" / (k + ".npy")), atol=1e-10)

        if fast:
            assert file.read_bytes() == (folder / "L6.jc").read_bytes()
        np.save(folder / (label + ".npy"), per)
        row.update(
            r10=per[:, 0].mean(),
            mrr=per[:, 1].mean(),
            event_bits=np.average(per[:, 2], weights=n),
            **dev
        )
        row["net_B"] = scores.get("L0", row)["archive_B"] - row["archive_B"]
        err = abs(-np.log2(ans[ix, y[:, 1]].astype(float)).mean() - row["event_bits"])
        assert err < 1e-4
        row["bit_error"] = err
        scores[label] = row
        if label.startswith("L"):
            view = I.H.prediction(p, q, ix, y, row)
            view["points"] = I.H.projection(g, q, p, basis)
            views[label] = view
        print(part, label, row["r10"], row["event_bits"], row["archive_B"], row["gpu_ms"], flush=True)
    if not len(months):
        assert scores["L5"]["event_bits"] == scores["L6"]["event_bits"]
    save(
        folder / "scores.json",
        dict(scores=scores, structure=shapes, tracks=tracks, months=months.tolist()),
    )
    save(folder / "views.json", views)
    print("timing", part, flush=True)
    data = bench(out, g, h, f, bank, plan["K2"], q, bench_pack)
    save(folder / "timing.json", data)
    print("verified", part, data["L6"], data["L7"], flush=True)


if __name__ == "__main__":
    for part in sys.argv[5:] or ["strict/time", "time", "random"]:
        run(*map(Path, sys.argv[1:5]), part)
