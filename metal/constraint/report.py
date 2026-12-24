"""Report paired effects in bytes and uncertainty over source papers."""

import csv
from mine import np, sys, json, Path, HERE, PARTS, read, save
from compare import SEEDS, LABELS

PAIRS = [
    ("N", "I5"),
    ("N", "S"),
    ("S", "I6"),
    ("I5", "I6"),
    ("N", "I6"),
    ("N", "I2"),
    ("I2", "I3"),
    ("I3", "W"),
    ("I3", "I4"),
    ("I4", "I5"),
    ("F", "I5"),
    ("I6", "I7"),
    ("I1", "I6"),
] + [("I0", k) for k in LABELS[1:8]]


def aggregate(t, r, part):
    root = r / part
    tag = part.split("/")[0]
    data = read(root / "eval.json")
    rows = data["results"]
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
        for item in ["d", "order", "rule_B"]:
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
    gain = {k: round(v["net_B"], 6) for k, v in comparisons.items()}
    interaction = gain["N->I6"] - gain["N->I5"] - gain["N->S"]
    sharing = read(root / "sharing.json")
    summary = {k: v for k, v in sharing.items() if k != "trials"}
    assert summary["identical"] and len(sharing["trials"]) == 9
    explicit = dict(
        arithmetic_B=gain["N->I5"] - sharing["law_B"],
        spatial_B=gain["N->S"] - np.mean(sharing["coords_B"]),
        both_B=gain["N->I6"] - sharing["law_B"] - np.mean(sharing["coords_B"]),
    )
    report = dict(
        queries=len(q),
        events=len(y),
        models=avg,
        comparisons=comparisons,
        interaction_B=interaction,
        structure=data["info"],
        selection=read(root / "laws.json"),
        base_width=read(root / "split.json"),
        sharing=sharing,
        with_tables=explicit,
        seconds=data["seconds"],
        max_error=max(x["error"] for x in rows),
        max_bit_error=max(x["delta_bits"] for x in rows),
    )
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    save(dest / (tag + ".json"), report)
    with (dest / (tag + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    seeds = {}
    controls = {}
    for seed in map(str, SEEDS):
        seed_data = read(root / seed / "view.json")
        # Source losses come directly from the FP64 evaluation. Tiny arithmetic
        # differences would disappear in the rounded per-edge display values.
        controls[seed] = {}
        for name in ("N", "S", "I5", "I6"):
            per_source = np.load(root / seed / (name + ".npy"))[:, 2] * cnt
            controls[seed][name] = dict(zip(map(str, q), per_source.round(8).tolist()))
        for name in ("N", "S"):
            del seed_data[name]
        assert seed_data["I6"] == seed_data["I7"]
        seeds[seed] = seed_data
    return tag, dict(
        test=y.tolist(),
        scores={k: v for k, v in avg.items() if k.startswith("I")},
        constraint=dict(
            structure=data["info"],
            effects=gain,
            sharing=summary,
            controls=controls,
            factorial={k: avg[k] for k in ["N", "I5", "S", "I6"]},
            interaction=interaction,
        ),
        seeds=seeds,
    )


if __name__ == "__main__":
    t, r, folder = map(Path, sys.argv[1:4])
    result = dict(aggregate(t, r, part) for part in PARTS)
    target = folder / "constraint.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
    tmp.replace(target)
