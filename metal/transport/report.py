"""Paired resampling over source papers, keeping all their citations together."""

from pathlib import Path
import csv, json, sys, shutil
import numpy as np
from paths import names, SEEDS, save


def summary(d, output):
    raw = json.loads((d / "benchmark.json").read_text())
    rows = raw.pop("results")
    assert {(v["seed"], v["model"]) for v in rows} == {(a, b) for a in SEEDS for b in names}
    raw["step"] = json.loads((d / "step.json").read_text())
    raw["max_error"] = max(v["max_error"] for v in rows)
    raw["max_bits_error"] = max(abs(v["gpu_bits"] - v["event_bits"]) for v in rows)
    raw["device"] = rows[0]["device"]
    fit = json.loads((d / "fits.json").read_text())
    raw["shared_fit_ms"] = 1000 * np.mean(
        [v["gpu"] for v in fit if (v["depth"], v["dim"]) == (raw["h"], raw["dim"])]
    )
    with output.with_suffix(".csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda z: (z["seed"], names.index(z["model"]))))
    avg = {}
    scores = {}
    for key in names:
        subset = [v for v in rows if v["model"] == key]
        a = {
            k: np.mean([v[k] for v in subset])
            for k in subset[0]
            if k not in ["seed", "model", "sha256", "device", "max_error"]
        }
        avg[key] = a
        a["gross_B"] = avg["G0"]["payload_B"] - a["payload_B"]
        a["net_B"] = avg["G0"]["archive_B"] - a["archive_B"]
        a["net_with_table_B"] = a["net_B"] - a["table_B"]
        a["route_and_batch_ms"] = a["batch_ms"] + (raw["route_ms"] if key != "G0" else 0)
        assert np.isclose(a["net_B"], a["gross_B"] - a["rule_B"])
        scores[key] = np.mean(
            [np.load(d / str(seed) / (key + ".scores.npy")) for seed in SEEDS], axis=0
        )
    _, count = np.unique(np.loadtxt(d / "test.tsv", int)[:, 0], return_counts=True)
    n = len(count)
    rng = np.random.default_rng(1211)
    weights = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(3000)])
    denominator = weights @ count

    def interval(x):
        return [x.mean(), *np.percentile(np.einsum("ij,j->i", weights, x) / n, [2.5, 97.5])]

    pairs = {}
    for model, baseline in [(k, "G0") for k in names[1:]] + [
        ("PT", "G1"),
        ("G2", "PT"),
        ("G3", "PT"),
        ("G3", "G4"),
        ("G5", "PT"),
        ("G5", "REV"),
        ("G5", "G3"),
    ]:
        r, m, b = (scores[model] - scores[baseline]).T
        events = -b * count
        bounds = [
            events.sum() / count.sum(),
            *np.percentile((np.einsum("ij,j->i", weights, events)) / denominator, [2.5, 97.5]),
        ]
        extra = avg[model]["rule_B"] - avg[baseline]["rule_B"]
        pairs[model + " vs " + baseline] = dict(
            event_saving=bounds,
            macro_saving=interval(-b),
            r10_pp=interval(100 * r),
            mrr=interval(m),
            extra_rule_B=extra,
            net_B=avg[model]["net_B"] - avg[baseline]["net_B"],
            ideal_net_bits_per_event=[v - 8 * extra / count.sum() for v in bounds],
        )
    save(output.with_suffix(".json"), dict(**raw, models=avg, paired=pairs))


if __name__ == "__main__":
    o = Path(sys.argv[1])
    output = o / "results"
    output.mkdir(exist_ok=True)
    shutil.copyfile(o / "run.json", output / "run.json")
    for part in ("random", "time", "strict/time"):
        summary(o / part, output / part.split("/")[0])
