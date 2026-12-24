"""Paired effects and viewer bundle without paper bodies or fitted tensors."""

from pathlib import Path
import csv, sys, json
import numpy as np
from experiment import NAMES, ROOT
from law import read, save

PAIRS = [
    "L0 L1",
    "L0 L2",
    "L0 L3",
    "L0 L4",
    "L0 L5",
    "L0 L6",
    "L2 L6",
    "L3 L4",
    "L4 L5",
    "L5 L6",
    "L6 L7",
    "L3 L5",
    "L3 coarseMove",
    "L4 fullMove",
    "coarseMove fullMove",
    "coarseMove L6",
    "fullMove L6",
    "L5 fixedTree",
    "fixedTree L6",
    "pair64 mixed64",
    "pair128 L6",
    "pair64 pair128",
    "mixed64 L6",
]


def report(t, out, part):
    tag = part.split("/")[0]
    folder = out / part
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    source = read(folder / "scores.json")
    timing = read(folder / "timing.json")
    scores = source["scores"]
    y = np.loadtxt(t / "base" / part / "test.tsv", int)
    q, n = np.unique(y[:, 0], return_counts=True)
    per = {k: np.load(folder / (k + ".npy")) for k in NAMES}
    views = read(folder / "views.json")
    assert views["L6"] == views["L7"]
    boot = np.random.default_rng(782).integers(len(q), size=(5000, len(q)))
    effects = {}
    for pair in PAIRS:
        a, b = pair.split()
        diff = per[b] - per[a]
        bits = -diff[:, 2] * n
        net = scores[a]["archive_B"] - scores[b]["archive_B"]
        assert abs(bits.sum() - len(y) * (scores[a]["event_bits"] - scores[b]["event_bits"])) < 1e-7
        assert net == scores[a]["payload_B"] - scores[b]["payload_B"]
        e = dict(
            net_B=net,
            ideal_bits=bits.sum(),
            recall_pp=100 * diff[:, 0].mean(),
            mrr=diff[:, 1].mean(),
            recall_ci=np.percentile(100 * diff[boot, 0].mean(1), [2.5, 97.5]).tolist(),
            bits_per_event_ci=np.percentile(bits[boot].sum(1) / n[boot].sum(1), [2.5, 97.5]).tolist(),
            better=int((diff[:, 0] > 0).sum()),
            worse=int((diff[:, 0] < 0).sum()),
        )
        effects[a + "->" + b] = e
    interaction = {
        k: effects["coarseMove->fullMove"][k] - effects["L3->L4"][k]
        for k in ["net_B", "ideal_bits", "recall_pp"]
    }
    dates = np.array([int(i[:4]) for i in (t / "base" / part / "ids.txt").read_text().splitlines()])
    for month, point in zip(source["months"], source["tracks"]["L6"]):
        at = dates[q] == month
        assert int(n[at].sum()) == point["events"]
        point["movement_bits"] = float(((per["L5"] - per["L6"])[at, 2] * n[at]).sum())
        point["partition_bits"] = float(((per["fixedTree"] - per["L6"])[at, 2] * n[at]).sum())
        point["recall_pp"] = float(100 * (per["L6"] - per["L5"])[at, 0].mean())
    if source["months"]:
        assert (
            abs(
                sum(x["movement_bits"] for x in source["tracks"]["L6"])
                - effects["L5->L6"]["ideal_bits"]
            )
            < 1e-8
        )
    data = dict(
        queries=len(q),
        events=len(y),
        effects=effects,
        interaction=interaction,
        sharing=timing,
        **source
    )
    save(dest / (tag + ".json"), data)
    with (dest / (tag + ".csv")).open("w", newline="") as f:
        fields = list(dict.fromkeys(k for row in scores.values() for k in row))
        writer = csv.DictWriter(f, ["model"] + fields, lineterminator="\n")
        writer.writeheader()
        for k, row in scores.items():
            writer.writerow(dict(model=k, **row))
    data["controls"] = {
        k: dict(zip(map(str, q), (per[k][:, 2] * n).tolist()))
        for k in ["L0", "L3", "L4", "L5", "L6", "fixedTree"]
    }
    data["scores"] = {k: scores[k] for k in NAMES[:8]}
    data["runs"] = views
    data["test"] = y.tolist()
    return tag, data


if __name__ == "__main__":
    t, out, viewer = map(Path, sys.argv[1:])
    data = dict(report(t, out, p) for p in ["strict/time", "time", "random"])
    (viewer / "refinement.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
