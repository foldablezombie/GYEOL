"""Compare archives under the same side information. Bootstrap across papers."""

import csv
from family import sys, Path, save, json, np, SEEDS
from select_tensor import PARTITIONS


def read(p):
    return json.loads(p.read_text())


def avg(records, key):
    return float(np.mean([r[key] for r in records]))


def collect(root, part):
    d = root / part
    base = root / "base" / part
    out = root / "results"
    tag = part.split("/")[0]
    raw = read(d / "scores.json")
    baseline = read(base / "benchmark.json")
    selection = read(d / "plan.json")
    profile = read(d / "profile.json")
    records = [r for r in baseline["results"] if r["model"].startswith("G")] + raw["results"]
    tests = raw["plan"]
    names = list(dict.fromkeys([f"G{i}" for i in range(6)] + list(tests.values())))
    summary = {}
    mat = {}
    for name in names:
        rs = [r for r in records if r["model"] == name]
        assert sorted(r["seed"] for r in rs) == list(SEEDS)
        prof = [r for r in profile["records"] if r["model"] == name]
        data = {
            key: avg(rs, key)
            for key in (
                "archive_B",
                "payload_B",
                "rule_B",
                "r10",
                "mrr",
                "event_bits",
                "macro_bits",
            )
        }
        if prof:
            data.update({k: avg(prof, k) for k in ("gpu_ms", "batch_ms", "buffer_B")})
        if not name.startswith("G"):
            data.update({k: rs[0][k] for k in ("order", "contexts", "d", "explicit_pi_B")})
        summary[name] = data
        data["net_B"] = summary["G0"]["archive_B"] - data["archive_B"]
        data["gross_B"] = summary["G0"]["payload_B"] - data["payload_B"]
        assert abs(data["net_B"] - data["gross_B"] + data["rule_B"]) < 1.0e-7
        if name.startswith("G"):
            files = [base / str(seed) / (name + ".scores.npy") for seed in SEEDS]
        else:
            files = [d / str(seed) / (name + ".npy") for seed in SEEDS]
        mat[name] = np.mean([np.load(p) for p in files], axis=0)
    keys = "seed model r10 mrr event_bits macro_bits payload_B rule_B archive_B gpu_bits".split()
    with (out / (tag + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(records, key=lambda z: (z["seed"], names.index(z["model"]))))
    count = np.unique(np.loadtxt(base / "test.tsv", int)[:, 0], return_counts=True)[1]
    n = len(count)
    ix = np.random.default_rng(209).integers(n, size=(5000, n))

    def ci(delta, w):
        return [delta.sum() / w.sum(), *np.percentile(delta[ix].sum(1) / w[ix].sum(1), [2.5, 97.5])]

    def compare(a, b):
        x, y = summary[a], summary[b]
        r, m, bits = (mat[a] - mat[b]).T
        return dict(
            models=[a, b],
            saving_B=y["archive_B"] - x["archive_B"],
            r10_pp=ci(r * 100, np.ones(n)),
            mrr=ci(m, np.ones(n)),
            bits_per_event=ci(-bits * count, count),
        )

    comparison = {name: compare(tests["auto"], name) for name in names}
    comparison["partition_at_1024"] = compare(tests["fixed_dimension"], tests["matched_top"])
    online = {
        k: avg(raw["online"], k)
        for k in ("archive_B", "payload_B", "rule_B", "bits", "regret_bits")
    }
    online["net_B"] = summary["G0"]["archive_B"] - online["archive_B"]
    result = dict(
        part=part,
        events=int(count.sum()),
        sources=n,
        plan=tests,
        selection_scores=selection["costs"],
        selection_s=selection["wall_s"],
        selection_gpu_s=selection["gpu_s"],
        matrix_B=profile["matrix_B"],
        archive_checks=read(d / "verified.json")["archives"],
        models=summary,
        auto_relative_to=comparison,
        online=online,
        online_seeds=raw["online"],
        max_error=max(v["error"] for v in raw["results"]),
        max_loss_error=max(abs(v["event_bits"] - v["gpu_bits"]) for v in raw["results"]),
        profile=profile["records"],
    )
    save(out / (tag + ".json"), result)
    print(part, tests["auto"], summary[tests["auto"]], comparison["G0"], flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "results").mkdir(exist_ok=True)
    for part in PARTITIONS:
        collect(root, part)
