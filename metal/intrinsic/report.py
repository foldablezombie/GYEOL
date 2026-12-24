"""Report paired held-out effects. PCA is for display only and never enters scoring."""

import base64, csv
from collections import Counter
from reference import ROOT, SEEDS, PARTS, save, read, np, json, Path, sys
from field import prepare, SPECS

LABELS = ["J0", "J1", "base", *SPECS]
PAIRS = [("J0", "J" + str(i)) for i in range(1, 8)] + [
    ("J1", "J7"),
    ("base", "J2"),
    ("base", "J3"),
    ("base", "J6"),
    ("J2", "J3"),
    ("J2", "widePair"),
    ("widePair", "J3"),
    ("J3", "J4"),
    ("J4", "J5"),
    ("J3", "J5"),
    ("J3", "rawMoving"),
    ("J4", "angleMoving"),
    ("rawMoving", "angleMoving"),
    ("angleMoving", "J6"),
    ("J5", "J6"),
    ("rawMoving", "J6"),
    ("J3", "J6"),
    ("J6", "J7"),
]


def geometry(f, eligible, angle, animate):
    x = f.coords(0, angle)
    mu = x[eligible].mean(0)
    center = x[eligible] - mu
    cov = np.einsum("ni,nj->ij", center, center) / len(center)
    e, u = np.linalg.eigh(cov)
    axes = u[:, -3:][:, ::-1]
    stats = dict(
        orders=dict(Counter(map(len, f.rows))),
        variables=len(set().union(*f.rows)),
        axes=f.axes,
        rank=int((e > 1e-12 * e[-1]).sum()),
        effective=float(e.sum() ** 2 / np.dot(e, e)),
        top3=float(e[-3:].sum() / e.sum()),
    )
    frames = []
    trajectory = []
    ii = np.random.default_rng(42).permutation(np.flatnonzero(eligible))
    jj = np.roll(ii, 1)
    for t in range(len(f.delta) if animate else 1):
        y = f.coords(t, angle)
        d = np.linalg.norm(y[ii] - y[jj], axis=1)
        if not t:
            initial = d
        shift = np.linalg.norm(y[eligible] - x[eligible], axis=1)
        trajectory.append(
            dict(
                t=t,
                added=int(f.delta[t, 0].sum()) if t else 0,
                rms=float(np.mean(shift**2) ** 0.5),
                shorter=int((d < initial).sum()),
                longer=int((d > initial).sum()),
                mean_abs_change=float(np.abs(d - initial).mean()),
            )
        )
        points = np.rint(8191 * np.einsum("ij,jk->ik", y - mu, axes))
        assert abs(points).max() < 32768
        frames.append(base64.b64encode(points.astype("<i2").tobytes()).decode())
    stats["trajectory"] = trajectory
    return stats, frames


def aggregate(t, r, o, part):
    root = o / part
    tag = part.split("/")[0]
    data = read(root / "eval.json")
    rows = data["rows"]
    assert len(rows) == len(LABELS) * len(SEEDS)
    y = np.loadtxt(t / "base" / part / "test.tsv", int)
    q, cnt = np.unique(y[:, 0], return_counts=True)
    boot = np.random.default_rng(782).integers(len(q), size=(5000, len(q)))
    avg, per, comparisons = {}, {}, {}
    for k in LABELS:
        sample = [row for row in rows if row["model"] == k]
        assert [row["seed"] for row in sample] == list(SEEDS)
        avg[k] = {
            c: float(np.mean([row[c] for row in sample]))
            for c in sample[0]
            if c not in ("model", "seed")
        }
        for item in ["rule_B"]:
            avg[k][item] = int(avg[k][item])
        per[k] = np.mean([np.load(root / str(s) / (k + ".npy")) for s in SEEDS], axis=0)
        print(
            tag,
            k,
            *(
                round(avg[k][key], 5)
                for key in ["r10", "mrr", "event_bits", "archive_B", "net_B", "gpu_ms"]
            )
        )
    for a, b in PAIRS:
        delta = per[b] - per[a]
        left, right = avg[a], avg[b]
        net = left["archive_B"] - right["archive_B"]
        gross = left["payload_B"] - right["payload_B"]
        extra = right["rule_B"] - left["rule_B"]
        assert abs(net - gross + extra) < 1e-9
        comparisons[a + "->" + b] = dict(
            net_B=net,
            gross_B=gross,
            extra_B=extra,
            ideal_bits=(left["event_bits"] - right["event_bits"]) * len(y),
            recall_pp=100 * delta[:, 0].mean(),
            recall_ci=np.percentile(100 * delta[boot, 0].mean(1), [2.5, 97.5]).tolist(),
            bits_saved_ci=np.percentile(
                (-delta[:, 2] * cnt)[boot].sum(1) / cnt[boot].sum(1), [2.5, 97.5]
            ).tolist(),
        )
    g, h, _, fields, new = prepare(t, r, part)
    assert new.tolist() == data["months"]
    structure = {}
    frames = {}
    for key, name, angle in [
        ("J2", "pair", False),
        ("J3", "mixed", False),
        ("widePair", "wide", False),
        ("J4", "mixed", True),
    ]:
        structure[key], frames[key] = geometry(fields[name], g.eligible, angle, angle)
    sharing = read(root / "timing.json")
    assert sharing["identical"] and len(sharing["trials"]) == 9
    assert comparisons["J6->J7"]["net_B"] == 0
    if not len(new):
        for a, b in [("J3", "rawMoving"), ("J4", "angleMoving"), ("J5", "J6")]:
            assert np.array_equal(per[a], per[b])
    report = dict(
        queries=len(q),
        events=len(y),
        models=avg,
        comparisons=comparisons,
        structure=structure,
        sharing=sharing,
        months=new.tolist(),
        h=h,
        setup_s=data["setup_s"],
        total_s=data["total_s"],
        max_error=max(z["error"] for z in rows),
        max_bit_error=max(z["delta_bits"] for z in rows),
    )
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    save(dest / (tag + ".json"), report)
    with (dest / (tag + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    runs = {k: read(root / (k + ".json")) for k in SPECS if k.startswith("J")}
    assert runs["J6"] == runs["J7"]
    for k, v in runs.items():
        v["points"] = frames[k if k in frames else "J4"][0]
    controls = {
        k: dict(zip(map(str, q), (per[k][:, 2] * cnt).tolist()))
        for k in ["J2", "J3", "J4", "J5", "J6", "rawMoving"]
    }
    return tag, dict(
        test=y.tolist(),
        scores={k: v for k, v in avg.items() if k.startswith("J")},
        runs=runs,
        controls=controls,
        structure=structure,
        effects=comparisons,
        months=new.tolist(),
        frames=frames["J4"],
        sharing={k: v for k, v in sharing.items() if k != "trials"},
    )


if __name__ == "__main__":
    t, r, o, viewer = map(Path, sys.argv[1:])
    data = dict(aggregate(t, r, o, part) for part in PARTS)
    (viewer / "intrinsic.json").write_text(json.dumps(data, separators=(",", ":")))
