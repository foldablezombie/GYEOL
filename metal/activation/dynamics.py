"""All decisions are made on the prefix. Decoder supplies each batch's observations."""

import struct, subprocess, tempfile, time
from law_m import HERE, Path, np, Memory, Blocks
from selection import joint, pair, switches

CUMULATIVE = ["A" + str(i) for i in range(1, 7)]
SPECIAL = ("M3", "M4", "M5", "coarse", "full")
CONTROL = ["S" + str(i) for i in range(7)]
KEYS = ("pair64", "pair128", "mixed64")
MAIN = ["M" + str(i) for i in range(8)]
LABELS = MAIN + ["coarse", "full"] + CONTROL + list(KEYS)


def metal(out, base, pack, share):
    words, span, axis, scale, cells = pack
    st = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        a, b = Path(tmp) / "in", Path(tmp) / "out"
        with a.open("wb") as f:
            f.write(struct.pack("<5I", base.shape[1], len(base), len(words), len(axis), share))
            for data, fmt in [
                (base, "<f4"),
                (words, "u1"),
                (span, "<u4"),
                (axis, "<u4"),
                (scale, "<f4"),
                (cells, "<f4"),
            ]:
                data.astype(fmt, copy=False).tofile(f)
        sec, buf, device = (
            subprocess.check_output([out / "bin/activate", HERE / "activate.metal", a, b], text=True)
            .strip()
            .split(",")
        )
        ans = np.fromfile(b, "<f4").reshape(base.shape)
    assert np.allclose(ans.sum(1), 1, atol=2e-6) and np.array_equal(ans > 0, base > 0)
    return ans, dict(
        gpu_ms=float(sec) * 1000,
        buffer_B=int(buf),
        device=device,
        wall_ms=1000 * (time.perf_counter() - st),
    )


def geometry(block, w, old):
    # Gram of scores p_a / P_w - 1 with the actual candidate mask.
    # Include outgoing components for the conditional rank increment.
    keys = np.flatnonzero((w > 0) | (old > 0))
    g = np.zeros((len(keys), len(keys)))
    for i in range(0, len(block.base), 12):
        src = slice(i, i + 12)
        a = np.stack([block.values[src, k, block.words[k % block.k]] for k in keys])
        mix = np.einsum("k,kij->ij", w[keys], a)
        A = ((a - mix) * np.sqrt(block.base[src] / mix)).reshape(len(keys), -1)
        g += np.einsum("ki,ji->kj", A, A)

    def dims(mask):
        h = g[mask][:, mask]
        h = h - h.mean(0) - h.mean(1)[:, None] + h.mean()
        v = np.linalg.eigvalsh(h)
        rank = int((v > 1e-12 * v[-1]).sum()) if v[-1] > 0 else 0
        return rank, float(v.sum() ** 2 / (v * v).sum()) if rank else 0.0

    rank, eff = dims(w[keys] > 0)
    before, _ = dims(old[keys] > 0)
    union, _ = dims(keys >= 0)
    return dict(rank=rank, effective=eff, new_rank=union - before)


def support(w, orders):
    k = len(orders)
    active = np.flatnonzero(w)
    return dict(
        active=len(active),
        full=int((active >= k).sum()),
        order_counts={str(d): int((orders[active % k] == d).sum()) for d in (2, 3, 4)},
        weight_by_order={str(d): float(w[np.tile(orders, 2) == d].sum()) for d in (2, 3, 4)},
        axes=int(np.sum(2 ** orders[active % k])),
        components=active.tolist(),
    )


def solve(X, block):
    # Merge only exact duplicates, with both historical evidence and current
    # forecasts identical. Future tables can separate them again.
    known = {}
    ok = np.ones(X.shape[1], bool)
    for j in range(X.shape[1]):
        sig = (X[:, j].tobytes(), block.words[j % block.k].tobytes(), block.values[:, j].tobytes())
        if sig in known:
            ok[j] = False
        else:
            known[sig] = j
    w, gap = joint(X, ok)
    return w, gap, int((~ok).sum())


def rollout(mem, X, q, month, ix, base, label, reveal, inspect=False):
    p = np.empty_like(base)
    k = mem.words.shape[0]
    track = []
    history = np.zeros(2 * k, bool)
    old = None
    packets = [None] * len(q)
    for m in np.unique(month):
        src = np.flatnonzero(month == m)
        events = np.flatnonzero(month[ix] == m)
        block = Blocks(mem, q[src], base[src])
        gap = 0.0
        merged = 0
        if label in SPECIAL:
            if old is None:
                if label == "M5":
                    new, gap = joint(X)
                elif label.startswith("M"):
                    new = pair(X, label == "M4")
                else:
                    new = np.repeat([1.0, 0.0] if label == "coarse" else [0.0, 1.0], k) / k
            else:
                new = old
        else:
            new, gap, merged = solve(X, block)
        if old is None:
            old = new
            initial = new
        w = new
        if label in CONTROL or label in CUMULATIVE:
            reference = initial if label in CUMULATIVE else old
            w = list(switches(reference, new))[int(label[1])]
        p[src] = block.predict(w)
        if inspect:
            ids = np.flatnonzero(w)
            for i, j in enumerate(src):
                packets[j] = (ids % k, w[ids] / block.norm[i, ids], block.cells[i, ids])
            birth = (new > 0) & (old == 0)
            stay = (new > 0) & (old > 0)
            death = (old > 0) & (new == 0)
            record = dict(
                period=int(m),
                events=len(events),
                known=len(X),
                birth=int(birth.sum()),
                revived=int((birth & history).sum()),
                kept=int(stay.sum()),
                death=int(death.sum()),
                moved=float(abs(w - old).sum() / 2),
                gap=gap,
                merged=merged,
                omega=int(sum(block.omega)),
                **support(w, mem.orders)
            )
            if label in ("M6", *KEYS):
                record.update(geometry(block, w, old))
            track.append(record)
        # No access to the current targets until the entire month's rows exist.
        local = np.searchsorted(src, ix[events])
        y = reveal(events, p[src], local)
        X = np.vstack((X, block.events(local, y)))
        mem.observe(np.c_[q[ix[events]], y])
        history |= new > 0
        old = new
    pack = None
    if inspect:
        span = np.r_[0, np.cumsum([len(a[0]) for a in packets])]
        pack = (mem.words, span, *[np.concatenate(group) for group in zip(*packets)])
    return p, pack, track
