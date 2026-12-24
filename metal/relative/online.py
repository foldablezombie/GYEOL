"""Auxiliary CPU experiments. Train-only clock permutation, and post-prediction monthly releases."""

from engine import load, plans, combine
from law import (
    Path,
    sys,
    np,
    save,
    rank_cpu,
    table,
    dataset,
    base_law,
    BANK,
    period,
    folds,
    Data,
    sample,
    evidence,
    softmax,
)
import struct
from reference import queries, metrics, decode, cdf, I
from codec import LOW, NORM


def stream(t, r, w, part):
    g, h, f, bank, cfg = load(t, r, w, part)
    y, q, ix, cnt = queries(g)
    B = f.cpu(base_law(g, h, q), q)
    plan, post = plans(cfg)
    keys = list(plan["K6"])
    r0 = [rank_cpu(*bank[key], q, B, mov) for key, mov in keys]
    month = bank["flat"][0].period[q]
    assert month.min() == 1
    initial = np.array(list(post["K6"].values()))
    gamma = np.array([cfg["bank"][key][str(m)]["gamma"] for key, m in keys])

    def predict(indices, wts):
        ans = B[indices].copy()
        for a, x in zip(wts[:-1] * gamma, r0):
            ans += B[indices] * a * x[indices]
        return ans

    def update(lw, events, values):
        return lw + np.r_[[np.log1p(a * x[ix[events], values]).sum() for a, x in zip(gamma, r0)], 0]

    # Auxiliary negative control: permute only the text schedule inside the earlier
    # validation block. Outer month order and forecasts always remain causal.
    _, _, _, Z, rows, dates, _, _ = dataset(t, r, part)
    train, val = list(folds(g.d, g.arcs, g.eligible))[1]
    ok = dates <= dates[train.arcs[:, 0]].max()
    graph = Data(g.d, train.arcs[ok[train.arcs[:, 1]]], ok)
    src, b, idx, tar = sample(f, h, graph, val[ok[val[:, 1]]])
    inner = period(dates, ok)[0]
    perm = inner.copy()
    group = (~ok) & g.eligible
    perm[group] = np.random.default_rng(245).permutation(perm[group])
    from copy import copy

    placebo = copy(cfg)
    placebo["bank"] = {}
    for key in BANK:
        obs = Field(Z, rows[key], inner)
        obs.law = Field(Z, rows[key], perm).law
        spec = copy(cfg["bank"][key])
        rank = rank_cpu(obs, table(obs, np.array(spec["weights"])), src, b, 1)
        a, score = evidence(rank[idx, tar])
        spec["1"] = dict(gamma=a, log_bf=score)
        placebo["bank"][key] = spec
    fake = plans(placebo)[0]["K6"]
    shuffled = combine(B, dict(zip(keys, r0)), fake)
    result = {}
    events_sorted = np.argsort(month[ix], kind="stable")
    for code, mode in enumerate(["frozen", "online", "permuted"]):
        lw = np.log(initial)
        p = np.empty_like(B)
        track = []
        for m in np.unique(month):
            at = np.flatnonzero(month == m)
            events = events_sorted[month[ix[events_sorted]] == m]
            weights = softmax(lw)
            p[at] = predict(at, weights) if mode != "permuted" else shuffled[at]
            track.append(
                dict(
                    month=int(cfg["months"][m - 1]),
                    events=len(events),
                    dynamic=float(weights[1:8:2].sum()),
                    pair=float(weights[:4].sum()),
                )
            )
            if mode == "online":
                lw = update(lw, events, y[events, 1])
        file = w / part / (mode + ".stream")
        rule = bytes([80 + code]) + struct.pack(
            "<BHBH", h, 4096, max(map(len, bank["flat"][0].rows)), 128
        )
        sizes = I.archive(file, 42, rule, p, y[events_sorted], ix[events_sorted])
        # Decode the stream in month order. The receiver sees only previous decoded values.
        from reference import unpack

        _, qr, ir, tail = unpack(file, rule, g.n)
        assert np.array_equal(qr, q) and np.array_equal(ir, ix)
        state = struct.unpack_from("<Q", tail)[0]
        pos = 8
        restored = np.zeros(len(y), int)
        lw = np.log(initial)
        for m in np.unique(month):
            at = np.flatnonzero(month == m)
            events = events_sorted[month[ir[events_sorted]] == m]
            prob = predict(at, softmax(lw)) if mode != "permuted" else shuffled[at]
            tab = cdf(prob)
            for e in events:
                row = tab[np.searchsorted(at, ir[e])]
                a = state & (NORM - 1)
                j = int(row.searchsorted(a, side="right")) - 1
                restored[e] = j
                state = int(row[j + 1] - row[j]) * (state // NORM) + a - int(row[j])
                while state < LOW:
                    state = (state << 8) + tail[pos]
                    pos += 1
            if mode == "online":
                lw = update(lw, events, restored[events])
        assert state == LOW and pos == len(tail) and np.array_equal(restored, y[:, 1])
        score = np.array([metrics(u, y[ix == i, 1]) for i, u in enumerate(p)])
        result[mode] = dict(
            r10=score[:, 0].mean(),
            mrr=score[:, 1].mean(),
            event_bits=np.average(score[:, 2], weights=cnt),
            **sizes
        )
        if mode == "online":
            result["track"] = track
    print(part, {k: v for k, v in result.items() if k != "track"}, flush=True)
    save(w / part / "online.json", result)


if __name__ == "__main__":
    for part in ("strict/time", "time"):
        stream(*map(Path, sys.argv[1:4]), part)
