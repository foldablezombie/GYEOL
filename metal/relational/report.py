"""Aggregate paired seed runs. Preserve actual byte differences and separate ideal codelengths."""

from structure import np, Path, sys, json, SEEDS, save, PARTS, here
import csv
from motion import posterior, collapse, MODES


def trajectory(t, out, part, queries, meta):
    addr = np.fromfile((t / "base" / part).parent / "new.addr", "<u4").reshape(-1, 2)
    history = np.load(out / "motion.npz")
    obs, src = history["obs"], history["src"]
    result = {}
    for n in np.linspace(0, len(src), 9, dtype=int):
        glob, local, _ = posterior(addr, src[:n], obs[0, :n])
        _, cold, _ = posterior(addr, src[:n], obs[1, :n])
        states = [glob, local, cold, collapse(cold, MODES[meta["code"]])]
        if n == len(src):
            np.testing.assert_allclose(states, history["weights"][1:], atol=1e-12)
        result[int(n)] = [np.rint(z[queries] * 1000).astype(int).tolist() for z in states]
    return dict(ids=queries.tolist(), steps=result)


def read(p):
    return json.loads(p.read_text())


def aggregate(t, r, part):
    out = r / part
    tag = part.split("/")[0]
    data = read(out / "eval.json")
    rows = data["results"] + read(out / "control.json")
    assert len(rows) == 30
    split = read(out / "split.json")
    motion = read(out / "motion.json")
    y = np.loadtxt(t / "base" / part / "test.tsv", int)
    q, cnt = np.unique(y[:, 0], return_counts=True)
    assert len(q) == data["queries"]
    boot = np.random.default_rng(782).integers(len(q), size=(5000, len(q)))
    avg = {}
    per = {}
    comparisons = {}
    for label in ["H" + str(i) for i in range(8)] + ["frequency", "pairFull"]:
        reps = [v for v in rows if v["model"] == label]
        assert [v["seed"] for v in reps] == list(SEEDS)
        avg[label] = {
            k: float(np.mean([v[k] for v in reps])) for k in reps[0] if k not in ["model", "seed"]
        }
        for k in ["d", "order", "rule_B"]:
            avg[label][k] = int(avg[label][k])
        parent = out / "cross" if label == "pairFull" else out
        per[label] = np.mean([np.load(parent / str(s) / (label + ".npy")) for s in SEEDS], axis=0)
    for k, v in avg.items():
        print(
            tag,
            k,
            *(
                round(v[b], 4)
                for b in [
                    "r10",
                    "mrr",
                    "event_bits",
                    "archive_B",
                    "rule_B",
                    "payload_B",
                    "net_B",
                    "gpu_ms",
                    "batch_ms",
                    "buffer_B",
                ]
                if b in v
            ),
        )
    for a, b in [
        ("H0", "frequency"),
        ("frequency", "H1"),
        ("H0", "pairFull"),
        ("pairFull", "H2"),
        ("H1", "H2"),
        ("H3", "H4"),
        ("H4", "H5"),
        ("H3", "H5"),
        ("H5", "H6"),
        ("H6", "H7"),
    ] + [("H0", f"H{i}") for i in range(1, 8)]:
        delta = per[b] - per[a]
        x, z = avg[a], avg[b]
        saved = x["archive_B"] - z["archive_B"]
        comparisons[a + "->" + b] = dict(
            net_B=saved,
            gross_B=x["payload_B"] - z["payload_B"],
            extra_B=z["rule_B"] - x["rule_B"],
            ideal_bits=(x["event_bits"] - z["event_bits"]) * len(y),
            recall_pp=100 * delta[:, 0].mean(),
            recall_ci=np.percentile(100 * delta[boot, 0].mean(1), [2.5, 97.5]).tolist(),
            bits_saved_ci=np.percentile(
                (-delta[:, 2] * cnt)[boot].sum(1) / cnt[boot].sum(1), [2.5, 97.5]
            ).tolist(),
        )
    report = dict(
        queries=len(q),
        events=len(y),
        models=avg,
        comparisons=comparisons,
        selection=split,
        motion=motion,
        features_s=data["features_s"],
        max_error=max(row["error"] for row in data["results"]),
        max_bit_error=max(row["delta_bits"] for row in data["results"]),
    )
    path = here / "results"
    save(path / (tag + ".json"), report)
    with (path / (tag + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    bundle = dict(
        trace=trajectory(t, out, part, q, motion),
        test=y.tolist(),
        scores={k: v for k, v in avg.items() if k.startswith("H")},
        rank=motion["rank"],
        effects={k: round(v["net_B"], 3) for k, v in comparisons.items()},
        seeds={str(s): read(out / str(s) / "view.json") for s in SEEDS},
    )
    return tag, bundle


if __name__ == "__main__":
    t, r, folder = map(Path, sys.argv[1:4])
    result = dict(aggregate(t, r, p) for p in sys.argv[4:] or PARTS)
    if len(result) == 3:
        dest = folder / "motion.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
        tmp.replace(dest)
