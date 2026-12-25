"""Paired contrasts on the frozen plans. Never read labels in the selector."""

import csv, json, sys, re, statistics
from pathlib import Path
import numpy as np
from view_t import build

d = Path(sys.argv[1])
a = d / "multi-t1"
h = d / "multi-p1"
s = d / "multi-s1"
dest = Path(__file__).resolve().parent / "results"
dest.mkdir(exist_ok=True)
P, N, V = 16902, 40000, 23098
sources = ["arXiv", "PMC", "peS2o", "ACL-OCL", "DHQ·Janeway", "전체"]
models = ["S6", "S7", "T0"] + ["T" + str(i) for i in range(1, 8)]
arms = list(json.loads((a / "arms.json").read_text()))
assert arms == models[3:] + ["L", "D", "Y", "Shuffle"]
K = len(arms)
names = ["T0"] + arms + ["G"]


def read(p):
    return json.loads(p.read_text())


def save(key, items):
    with (dest / (key + ".csv")).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(items)


def lines(f):
    with f.open() as fp:
        return list(csv.DictReader(fp))


def ci(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return [None, None]
    if np.all(x == x[0]):
        return [float(x[0])] * 2
    g = np.random.default_rng(915)
    means = np.concatenate(
        [x[g.integers(len(x), size=(32, len(x)))].mean(1) for _ in range(32)]
    )
    return list(map(float, np.quantile(means, [0.025, 0.975])))


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) * np.std(y) > 0 else None


def by(g):
    return group == g if g < 5 else np.ones(N, bool)


def rss(f):
    t = f.read_text()
    return int(re.search(r"(\d+)\s+maximum resident set size", t)[1])


def run(f):
    t = f.read_text()
    return float(re.search(r"([.\d]+)\s+real\s+", t)[1])


assert "verified 40000" in (a / "pass").read_text()
rows = read(h / "rows.json")
group = np.array([r["g"] for r in rows])
ok = np.array([not r["repeat"] for r in rows[P:]])
assert ok.sum() == 23090
raw = np.fromfile(a / "raw.bytes", "i")
future = np.fromfile(a / "future.bytes", "i")
plan = np.load(a / "t0/plan.npz")
pool = plan["pool"]
base = plan["ranks"][:, :, 6]
sids = plan["refs"][:, :, 2]
ids = np.memmap(a / "ids", "i", "r", shape=(V, 3, K, 32))
rank = np.memmap(a / "rank", "i", "r", shape=(V, 3, K, 10))
assert np.array_equal(ids[:, :, 5], ids[:, :, 6]) and np.array_equal(
    rank[:, :, 5], rank[:, :, 6]
)
for j in range(K):
    assert (np.diff(np.sort(rank[:, :, j], axis=-1), axis=-1) > 0).all()
    assert (group[rank[:, 1:, j]] != group[P:, None, None]).all()
solo = np.fromfile(s / "solo.sizes", "i").reshape(N, 3, 7)
sh = np.fromfile(s / "share.sizes", "i").reshape(V, 4, 7)
suf = np.fromfile(s / "suffix.sizes", "i").reshape(V, 3, 7, 7)
prefix = solo[:P, 2, 0].copy()
assert prefix.sum() == (s / "past3").stat().st_size
new = np.fromfile(a / "raw.sizes", "i").reshape(V, K + 1, 3)
later = np.fromfile(a / "future.sizes", "i").reshape(V, K + 1, 3)
assert np.array_equal(new[:, 5], new[:, 6]) and np.array_equal(later[:, 5], later[:, 6])
cr = np.empty((N, len(names)), np.int64)
cr[:P] = prefix[:, None]
cr[P:, 0] = sh[:, 2, 0]
cr[P:, 1:] = new[:, :, 0]
# Assign the single four-byte format marker once, to the first paper.
cr[0, 1:] += 4
fl = np.column_stack((suf[:, 0, 5, 0], later[:, :, 0])).astype("i8")
refbytes = np.column_stack(((sids[:, 0] >= 0).sum(1) * 2, new[:, :, 1]))
assert np.all(refbytes[:, 1:-1] == (ids[:, 0] >= 0).sum(2) * 2)
assert np.array_equal(refbytes[:, 0], refbytes[:, -1])
assert np.array_equal(new[:, :, 1], later[:, :, 1])
assert cr[:, 0].sum() == (s / "S6.arc").stat().st_size == 623861860
assert cr[:, 7].sum() == (a / "T7.arc").stat().st_size
assert np.array_equal(cr[:, 6], cr[:, 7])


def col(m):
    return 0 if m in ["S6", "S7", "T0"] else names.index(m)


rec = np.zeros((3, V, K + 1))
mrr = np.zeros_like(rec)
n = np.zeros((3, V), int)
for i, q in enumerate(rows[P:]):
    if not ok[i] or not q["target"]:
        continue
    for split in range(3):
        truth = [j for j in q["target"] if not split or group[j] != q["g"]]
        if not truth:
            continue
        n[split, i] = len(truth)
        hit = np.isin(np.vstack([base[i, split], rank[i, split]]), truth)
        rec[split, i] = hit.sum(1) / len(truth)
        mrr[split, i] = hit.any(1) / (hit.argmax(1) + 1)
assert (n > 0).sum(1).tolist() == [4738, 420, 420] and n.sum(1).tolist() == [
    9547,
    517,
    517,
]
assert abs(rec[0, n[0] > 0, 0].mean() - 0.38385609324901776) < 1e-12
metrics = []
intervals = []
for g, source in enumerate(sources):
    mask = by(g)
    test = mask[P:] & ok
    ref = test & (n[0] > 0)
    for m in models:
        c = col(m)
        r = int(raw[mask].sum())
        x = int(cr[mask, c].sum())
        metric = dict(
            source=source,
            model=m,
            papers=int(mask.sum()),
            raw_B=r,
            archive_B=x,
            ratio=1 - x / r,
            vs_S6_B=int(cr[mask, 0].sum() - x),
            refs_B=int(refbytes[mask[P:], c].sum()),
            test=int(test.sum()),
            suffix_B=int(fl[test, c].sum()),
            bpb=float(fl[test, c].sum() * 8 / future[test].sum()),
            queries=int(ref.sum()),
            citations=int(n[0, ref].sum()),
            recall=float(rec[0, ref, c].mean()) if ref.any() else None,
            mrr=float(mrr[0, ref, c].mean()) if ref.any() else None,
            gain_recall_r=(
                corr(fl[ref, 0] - fl[ref, c], rec[0, ref, c] - rec[0, ref, 0])
                if ref.any()
                else None
            ),
        )
        for split, key in [(1, "cross"), (2, "excluded")]:
            sub = mask[P:] & (n[split] > 0)
            metric[key + "_n"] = int(sub.sum())
            metric[key] = float(rec[split, sub, c].mean()) if sub.any() else None
        metrics.append(metric)
        if g == 5:
            for key, zv in [
                ("recall", rec[0, ref, c] - rec[0, ref, 0]),
                ("suffix_gain_B", fl[test, 0] - fl[test, c]),
            ]:
                lo, hi = ci(zv)
                intervals.append(
                    dict(
                        model=m,
                        metric=key,
                        vs="S6",
                        mean=float(zv.mean()),
                        low=lo,
                        high=hi,
                        n=int(len(zv)),
                    )
                )
save("metrics", metrics)
save("intervals", intervals)
effects = []
for stream, mat, mask in [("archive", cr, np.ones(N, bool)), ("suffix", fl, ok)]:

    def delta(i, j):
        return mat[:, col(i)] - mat[:, col(j)]

    contrasts = {
        "grammar_fixed": delta("T0", "G"),
        "phrase": delta("G", "T1"),
        "role": delta("T1", "T2"),
        "observed": delta("T2", "T3"),
        "shuffled": delta("T2", "Shuffle"),
        "aligned_path": delta("T3", "T4"),
        "relation_only": delta("T2", "T4"),
        "law_only": delta("T2", "L"),
        "relation_given_law": delta("L", "T5"),
        "law_given_relation": delta("T4", "T5"),
        "RL_interaction": delta("T4", "T5") - delta("T2", "L"),
        "RL_joint": delta("T2", "T5"),
        "defect_only": delta("T5", "D"),
        "time_only": delta("T5", "Y"),
        "defect_given_time": delta("Y", "T6"),
        "time_given_defect": delta("D", "T6"),
        "DY_interaction": delta("Y", "T6") - delta("T5", "D"),
        "DY_joint": delta("T5", "T6"),
        "sharing": delta("T6", "T7"),
        "all": delta("T0", "T7"),
    }
    assert np.array_equal(
        contrasts["relation_only"]
        + contrasts["law_only"]
        + contrasts["RL_interaction"],
        contrasts["RL_joint"],
    )
    for k, v in contrasts.items():
        x = v[mask]
        lo, hi = ci(x)
        effects.append(
            dict(
                stream=stream,
                contrast=k,
                n=len(x),
                net_B=int(x.sum()),
                mean_B=float(x.mean()),
                low=lo,
                high=hi,
                won=int((x > 0).sum()),
                lost=int((x < 0).sum()),
            )
        )
save("effects", effects)
variants = []
for i, key in enumerate(names):
    variants.append(
        dict(
            model=key,
            raw_B=int(cr[:, i].sum()),
            suffix_B=int(fl[ok, i].sum()),
            ref_B=int(refbytes[:, i].sum()),
            recall=(
                float(rec[0, n[0] > 0, i].mean())
                if i < len(names) - 1
                else float(rec[0, n[0] > 0, 0].mean())
            ),
        )
    )
save("variants", variants)
pairs = np.fromfile(a / "pairs", "i").reshape(-1, 6)
control = np.fromfile(a / "control", "i").reshape(len(pairs), 8, 2, 4)
assert np.array_equal(control[:, :, 0, 1], fl[pairs[:, 0], :8])
assert np.array_equal(control[:, 6], control[:, 7])
assert (control[:, :, 0, 0] == future[pairs[:, 0], None]).all()
for i, j, b, slot, _, _ in pairs:
    assert (
        j not in rows[P + i]["target"]
        and b not in rows[P + i]["target"]
        and group[j] == group[b]
    )
    assert abs(rows[j]["year"] - rows[b]["year"]) <= 2 and pool[i, 0, slot] == j
control_rows = []
for g, src in enumerate(sources):
    for m in models:
        c = col(m)
        for k, label in enumerate(["full", "masked"]):
            for sel, sub in [
                ("all", np.ones(len(pairs), bool)),
                ("joint", (pairs[:, 4] > 0) & (pairs[:, 5] > 0)),
            ]:
                if sel != "all" and g < 5:
                    continue
                valid = by(g)[P + pairs[:, 0]] & sub & (control[:, c, k, 0] > 0)
                v = control[valid, c, k]
                if not len(v):
                    continue
                remove = v[:, 2] - v[:, 1]
                replace = v[:, 3] - v[:, 1]
                lo, hi = ci(replace)
                lo2, hi2 = ci(remove)
                control_rows.append(
                    dict(
                        source=src,
                        model=m,
                        stream=label,
                        subset=sel,
                        n=len(v),
                        remove_B=float(remove.mean()),
                        remove_low=lo2,
                        remove_high=hi2,
                        replace_B=float(replace.mean()),
                        low=lo,
                        high=hi,
                        won=int((replace > 0).sum()),
                        lost=int((replace < 0).sum()),
                        tie=int((replace == 0).sum()),
                    )
                )
save("controls", control_rows)
perf = []
for width in [32, 96]:
    records = lines(a / f"reps{width}.csv")
    for m in ["T6", "T7"]:
        filt = [v for v in records if v["model"] == m]
        assert len(filt) == 10
        summary = {
            k: statistics.median(float(r[k]) for r in filt)
            for k in [
                "pairs",
                "build_ms",
                "gpu_ms",
                "dispatch_ms",
                "total_ms",
                "buffer_B",
            ]
        }
        vals = [float(r["total_ms"]) for r in filt]
        perf.append(
            dict(
                conditions=width // 32,
                model=m,
                **summary,
                rss_peak=max(int(r["rss_B"]) for r in filt),
                min_ms=min(vals),
                max_ms=max(vals),
            )
        )
    save("runs" + str(width), records)
save("performance", perf)
times = []
for name in [
    "t0/gpu",
    "t0/select",
    "t0/replay",
    "features",
    "ane",
    "select",
    "raw",
    "future",
    "unpack",
    "control",
]:
    path = a / (name + ".time")
    times.append(dict(stage=name, wall_s=run(path), rss_B=rss(path)))
save("timing", times)
devices = lines(a / "devices.csv")
assert len(devices) == 3 and all(int(x["values"]) == 81920000 for x in devices)
save("devices", devices)
info = read(a / "ane.json")
info["bench_s"] = {
    key: statistics.median(float(r[key]) for r in devices)
    for key in ["cpu_coreml_s", "cpu_ne_coreml_s", "cpu_compact_s", "pack_s"]
}
summary = dict(
    stages={k["stage"]: k["wall_s"] for k in times},
    contract=info,
    audit=read(a / "audit.json"),
    null=read(a / "null.json"),
    raw=lines(a / "raw.csv")[0],
    suffix=lines(a / "future.csv")[0],
    baseline=lines(a / "t0/replay.csv")[0],
    selection=read(a / "select.json"),
    t0=(a / "t0/gpu.log").read_text().splitlines()[-6:],
    memory_peak=max(q["rss_B"] for q in times),
    matched=len(pairs),
)
(dest / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
build(
    dest,
    a,
    rows,
    metrics,
    effects,
    control_rows,
    perf,
    summary,
    pairs,
    control,
    fl,
    base,
    rank,
    sids,
    ids,
)
