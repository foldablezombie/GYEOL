"""Measure frozen choices against chronological targets, never tune on the suffix."""

from pathlib import Path
import csv, json, sys
import numpy as np
from data_n import frames
from corpus import NAMES
from view_s import build

h, z, r, w = map(Path, sys.argv[1:])
dest = Path(__file__).resolve().parent / "results"
dest.mkdir(exist_ok=True)
P, N = 16902, 40000
V = N - P
rows = json.loads((h / "rows.json").read_bytes())
group = np.array([a["g"] for a in rows])
ok = np.array([not a["repeat"] for a in rows[P:]])
assert ok.sum() == 23090
names = list(NAMES) + ["전체"]
plan = np.load(w / "plan.npz")
rank = plan["ranks"]
refs = plan["refs"]
trace = plan["trace"]
assert np.array_equal(refs[:, :, 2] >= 0, trace[:, :, :, 3] > 0)
assert np.array_equal(
    np.fromfile(w / "share.ids", "i").reshape(V, 4, 32), refs[:, 0][:, [0, 1, 2, 0]]
)
assert np.array_equal(np.fromfile(w / "suffix.ids", "i").reshape(V, 3, 7, 32)[:, :, 3:6], refs)
assert np.array_equal(np.fromfile(w / "js_raw.ids", "i").reshape(V, 32), refs[:, 0, 0])
assert np.array_equal(np.fromfile(w / "js_suffix.ids", "i").reshape(V, 3, 32), refs[:, :, 0])

rrefs = np.load(r / "pred.npz")["chosen"][:, :, -1]
assert np.array_equal(rank[:, :, 6], rank[:, :, 7])


def write(name, records):
    with open(dest / (name + ".csv"), "w", newline="") as fp:
        c = csv.DictWriter(fp, fieldnames=list(records[0]), lineterminator="\n")
        c.writeheader()
        c.writerows(records)


def ci(x):
    if len(x) < 2:
        return [None, None]
    rng = np.random.default_rng(781)
    means = np.concatenate([x[rng.integers(len(x), size=(64, len(x)))].mean(1) for _ in range(32)])
    return [float(j) for j in np.quantile(means, [0.025, 0.975])]


def bysource(g):
    return group == g if g < 5 else np.ones(N, bool)


def sizes(name, *shape):
    return np.fromfile(w / (name + ".sizes"), "i").reshape(*shape, 7).astype("i8")


def targets(s):
    rec = np.zeros((V, 8))
    mrr = np.zeros_like(rec)
    n = np.zeros(V, int)
    assert rank.min() >= 0 and rank.max() < P
    if s:
        assert (group[rank[:, s]] != group[P:, None, None]).all()
    for i, q in enumerate(rows[P:]):
        true = [j for j in q["target"] if not s or group[j] != q["g"]]
        if ok[i] and true:
            n[i] = len(true)
            hit = np.isin(rank[i, s], true)
            rec[i] = hit.sum(1) / n[i]
            mrr[i] = hit.any(1) / (hit.argmax(1) + 1)
    assert ((n > 0).sum(), n.sum()) == ((420, 517) if s else (4738, 9547))
    return n, rec, mrr


def timing():
    lines = (w / "gpu.log").read_text().splitlines()

    def line(prefix):
        return list(
            map(
                float, next(k for k in lines if k.startswith(prefix)).split()[len(prefix.split()) :]
            )
        )

    count, unique, mixed = map(int, line("counts"))
    assert count == V * 3 * 32 * 128 and 0 < mixed <= unique <= count
    sec, pack, dedup, err, peak = line("seconds")
    result = []
    for m in [0, 1]:
        gpu = line("gpu " + str(m))
        wall = line("wall " + str(m))
        result.append(
            dict(
                model="S" + str(6 + m),
                cells=[count, unique][m],
                mixed_cells=[count // 3, mixed][m],
                gpu_ms=float(np.median(gpu)),
                dispatch_ms=float(np.median(wall)),
                dedup_ms=1000 * dedup * m,
                **{"gpu" + str(i): x for i, x in enumerate(gpu)},
                **{"dispatch" + str(i): x for i, x in enumerate(wall)},
            )
        )
    write("performance", result)
    logs = {
        name: (w / (name + ".log")).read_text().strip().splitlines()[-1]
        for name in ("solo", "share", "suffix", "js_raw", "js_suffix", "select", "control")
    }
    logs["select"] = "seconds " + logs["select"].split()[-1]
    info = dict(
        gpu=lines[0],
        pack_s=pack,
        total_gpu_job_s=sec,
        max_error=err,
        buffers_B=int(peak),
        runs=logs,
    )
    (dest / "timing.json").write_text(json.dumps(info, indent=2) + "\n")
    return result


def controls():
    pairs = np.fromfile(w / "pairs", "i").reshape(-1, 8)
    res = np.fromfile(w / "tests", "i").reshape(-1, 2, 4)
    assert len(pairs) == len(res)
    assert (pairs[:, 5] < pairs[:, 6]).all()
    detail = {}
    for (i, k, j, c, pos, yr, yr2, num), v in zip(pairs.tolist(), res.tolist()):
        assert (
            j == refs[i, 0, 2, k]
            and j not in rows[i + P]["target"]
            and c not in rows[i + P]["target"]
        )
        assert group[j] == group[c] and abs(rows[j]["year"] - rows[c]["year"]) <= 2
        detail[i] = [j, c, yr, yr2, num, *[a[3] - a[1] for a in v], v[0][2] - v[0][1]]
    results = []
    for g, src in enumerate(names):
        subset = bysource(g)[pairs[:, 0] + P]
        for f, label in enumerate(["full", "masked"]):
            x = res[subset, f, :]
            x = x[x[:, 0] > 0]
            if not len(x):
                continue
            a = x[:, 2] - x[:, 1]
            b = x[:, 3] - x[:, 1]
            lo, hi = ci(b)
            results.append(
                dict(
                    source=src,
                    stream=label,
                    n=len(x),
                    bytes=int(x[:, 0].sum()),
                    remove_B=float(a.mean()),
                    vs_match_B=float(b.mean()),
                    low=lo,
                    high=hi,
                    won=int((b > 0).sum()),
                    lost=int((b < 0).sum()),
                    tie=int((b == 0).sum()),
                    median_B=float(np.median(b)),
                    earlier_years=float((pairs[subset, 6] - pairs[subset, 5]).mean()),
                )
            )
    write("controls", results)
    print("controls", results[-2:])
    return detail, results, pairs, res


detail, ctrl, pairs, tests = controls()
truths = [targets(s) for s in range(3)]
for n, rec, mrr in truths:
    print("Recall", rec[n > 0].mean(0), "MRR", mrr[n > 0].mean(0))

raw = np.array([len(x) for x in frames(h / "raw")])
future = np.array([len(x) for x in frames(h / "future")])
assert raw.sum() == 1954383109
solo = sizes("solo", N, 3)
share = sizes("share", V, 4)
full = np.concatenate([solo, np.concatenate([solo[:P, [2, 2, 2, 0]], share])], 1)
suf = sizes("suffix", V, 3, 7)
assert (full[:, :, 2:6].sum(-1) == raw[:, None]).all()
assert (suf[:, :, :, 2:6].sum(-1) == future[:, None, None]).all()
assert np.array_equal(tests[:, 0, 1], suf[pairs[:, 0], 0, 5, 0])
for i, key in enumerate(["S1", "S2", "S3", "S4", "S5", "S6", "fixed"]):
    assert full[:, i, 0].sum() == (w / (key + ".arc")).stat().st_size
rh = np.fromfile(r / "history.sizes", "i").reshape(P, 3, 6)[:, 2]
ra = np.fromfile(r / "archive.sizes", "i").reshape(V, 10, 6)[:, 4]
rf = np.fromfile(r / "suffix.sizes", "i").reshape(V, 3, 10, 6)
r0 = np.concatenate([rh, ra])
assert r0[:, 0].sum() == (r / "R6.arc").stat().st_size
archive = np.column_stack([r0[:, 0], full[:, [0, 1, 2, 3, 4, 5, 5], 0]])
suffix = np.concatenate([rf[:, :, 4:5, 0], suf[:, :, [0, 1, 2, 3, 4, 5, 5], 0]], 2)
gain = suf[:, :, 2, 0, None] - suffix
refs8 = np.full((V, 3, 8, 32), -1, "i")
refs8[:, :, 0] = rrefs
refs8[:, :, 4:7] = refs
refs8[:, :, 7] = refs[:, :, 2]


audit = np.loadtxt(w / "r7.txt", dtype=int)
assert np.array_equal(audit[:, 2:], r0[:, 1:3])
js_raw = np.r_[solo[:P, 1, 0], sizes("js_raw", V)[:, 0]]
js_suffix = sizes("js_suffix", V, 3)[:, :, 0]


def effects(x, js):
    a, b, c, d, e, f, j = x.T
    return dict(
        JS_B=int(a.sum() - b.sum()),
        JS_shared_B=int(j.sum() - js.sum()),
        share_JS_B=int(b.sum() - js.sum()),
        interaction_JS_B=int((b - js - a + j).sum()),
        adapt_B=int(b.sum() - c.sum()),
        geometry_B=int(a.sum() - c.sum()),
        geometry_shared_B=int(j.sum() - d.sum()),
        share_B=int(c.sum() - d.sum()),
        share_fixed_B=int(a.sum() - j.sum()),
        interaction_B=int((c - d - a + j).sum()),
        multi_B=int(d.sum() - e.sum()),
        time_B=int(e.sum() - f.sum()),
    )


ab = []
lineage = []
stats = []
intervals = []
for s, label in enumerate(["mixed", "restricted", "omitted"]):
    n, rec, mrr = truths[s]
    for g, src in enumerate(names):
        sel = bysource(g)
        test = sel[P:] & ok
        mask = test & (n > 0)
        tr = trace[test, s]
        active = tr[:, :, 3] > 0
        lineage.append(
            dict(
                source=src,
                split=label,
                papers=int(test.sum()),
                candidates=int(test.sum() * 32),
                references=int(active.sum()),
                with_recurrence=int(active.any(1).sum()),
                mean_positive_positions=float(tr[:, :, 3][active].mean()) if active.any() else None,
                mean_gap_years=(
                    float((tr[:, :, 2] - tr[:, :, 1])[active].mean()) if active.any() else None
                ),
                temporal_vs_multi_B=int((suf[test, s, 4, 0] - suf[test, s, 5, 0]).sum()),
            )
        )
        if not s:
            ab.append(dict(source=src, stream="archive", **effects(full[sel, :, 0], js_raw[sel])))
        ab.append(dict(source=src, stream=label, **effects(suf[test, s, :, 0], js_suffix[test, s])))
        for i in range(8):
            a = archive[sel, i].sum()
            subset = full[sel, min(5, i - 1)]
            depth = subset[:, 2:5].sum(0) if i else np.r_[r0[sel, 1:3].sum(0), 0]
            size = int(suffix[test, s, i].sum())
            delta = int(gain[test, s, i].sum())
            mean = lambda x: float(x.mean()) if len(x) else None
            stats.append(
                dict(
                    source=src,
                    split=label,
                    model="S" + str(i),
                    papers=int(sel.sum()),
                    raw_B=int(raw[sel].sum()),
                    archive_B=int(a),
                    ratio=float(1 - a / raw[sel].sum()),
                    order=float(1 + depth @ np.arange(1, 4) / depth.sum()),
                    states=mean(subset[:, 1]) if i else mean(audit[sel, 0]),
                    capacity=5376 if i else 4352,
                    changes=mean(subset[:, 6]) if i else mean(audit[sel, 1]),
                    depth1=int(depth[0]),
                    depth2=int(depth[1]),
                    depth3=int(depth[2]),
                    test=int(test.sum()),
                    queries=int(mask.sum()),
                    citations=int(n[mask].sum()),
                    recall=mean(rec[mask, i]),
                    mrr10=mean(mrr[mask, i]),
                    suffix_B=size,
                    vs_S3_B=delta,
                    bpb=float(size * 8 / future[test].sum()),
                    mean_refs=mean((refs8[test, s, i] >= 0).sum(1)),
                )
            )
        if g == 5:
            for i, j in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (0, 6)]:
                for key, d in [
                    ("recall", rec[mask, j] - rec[mask, i]),
                    ("suffix_B", suffix[test, s, i] - suffix[test, s, j]),
                ]:
                    lo, hi = ci(d)
                    intervals.append(
                        dict(
                            split=label,
                            change=f"S{i}_S{j}",
                            metric=key,
                            n=len(d),
                            mean=float(d.mean()),
                            low=lo,
                            high=hi,
                        )
                    )
write("metrics", stats)
write("effects", ab)
write("recurrence", lineage)
write("intervals", intervals)
perf = timing()
for row in stats:
    if row["source"] == "전체" and row["split"] == "mixed":
        print(row)
print("effects", ab[10:12], ab[-1])
build(dest, w, z, rows, stats, names, ctrl, detail, perf, ab, rank, gain, refs8)
