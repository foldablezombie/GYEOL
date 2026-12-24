"""Paired comparisons over held-out sources, weighted angular dimensions and offline viewer."""

import csv
from collections import Counter
from experiment_k import KEYS, SEEDS
from engine import load
from law import ROOT, Path, np, sys, json, PARTS, read, save

PAIRS = [("K0", "K" + str(m)) for m in range(1, 8)] + [
    ("base", "overlap"),
    ("base", "K2"),
    ("base", "K6"),
    ("overlap", "K1"),
    ("overlap", "K2"),
    ("K1", "K3"),
    ("K1", "K4"),
    ("K1", "K7"),
    ("K2", "K3"),
    ("K3", "K4"),
    ("matched", "K4"),
    ("static", "K4"),
    ("static", "K5"),
    ("K4", "K5"),
    ("K5", "K6"),
    ("single", "order"),
    ("single", "width"),
    ("width", "K6"),
    ("order", "K6"),
    ("fixed", "K6"),
    ("moving", "K6"),
    ("fixed", "weights"),
    ("weights", "K6"),
    ("K6", "K7"),
    ("shuffle", "K3"),
    ("clock", "K3"),
]


def dimensions(t, r, w, part):
    g, h, f, bank, cfg = load(t, r, w, part)
    structure = {}
    for name, (field, _) in bank.items():
        weights = np.ones(field.axes) if name == "flat" else np.array(cfg["bank"][name]["weights"])
        x = field.coords(0)[g.eligible] * np.sqrt(weights)
        x -= x.mean(0)
        cov = np.einsum("ni,nj->ij", x, x)
        e = np.linalg.eigvalsh(cov)
        structure[name] = dict(
            orders=dict(Counter(map(len, field.rows))),
            axes=field.axes,
            variables=len(set().union(*field.rows)),
            rank=int((e > 1e-12 * e[-1]).sum()),
            effective=float(e.sum() ** 2 / np.dot(e, e)),
        )
    print(part, structure, flush=True)
    save(w / part / "dimensions.json", structure)


def aggregate(t, r, w, part):
    root = w / part
    tag = part.split("/")[0]
    data = read(root / "eval.json")
    rows = data["rows"]
    y = np.loadtxt(t / "base" / part / "test.tsv", int)
    q, cnt = np.unique(y[:, 0], return_counts=True)
    boot = np.random.default_rng(782).integers(len(q), size=(5000, len(q)))
    avg, per, comparisons = {}, {}, {}
    for k in KEYS:
        sample = [z for z in rows if z["model"] == k]
        assert [z["seed"] for z in sample] == list(SEEDS)
        avg[k] = {
            c: None if sample[0][c] is None else float(np.mean([z[c] for z in sample]))
            for c in sample[0]
            if c not in ("seed", "model")
        }
        per[k] = np.mean([np.load(root / str(s) / (k + ".npy")) for s in SEEDS], axis=0)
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
    interaction = {
        k: comparisons["K1->K3"][k] - comparisons["overlap->K2"][k]
        for k in ["ideal_bits", "net_B", "recall_pp"]
    }
    sharing = read(root / "timing.json")
    assert sharing["identical"] and len(sharing["trials"]) == 9
    assert comparisons["K6->K7"]["net_B"] == 0
    if tag == "random":
        for a, b in [("K2", "K3"), ("K4", "static"), ("fixed", "moving")]:
            assert np.allclose(per[a], per[b], atol=1e-10)
    cfg = read(root / "fit.json")
    shape = read(root / "dimensions.json")
    online = read(root / "online.json") if tag != "random" else None
    if online:
        assert abs(online["frozen"]["event_bits"] - avg["K6"]["event_bits"]) < 1e-9
    report = dict(
        queries=len(q),
        events=len(y),
        models=avg,
        comparisons=comparisons,
        interaction=interaction,
        structure=shape,
        fit=cfg,
        sharing=sharing,
        posterior=data["posterior"],
        transitions=data["transitions"],
        seconds=data["seconds"],
        online=online,
        max_error=max(z["error"] or 0 for z in rows),
        max_bit_error=max(z["delta_bits"] or 0 for z in rows),
    )
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    save(dest / (tag + ".json"), report)
    with (dest / (tag + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    runs = read(root / "views.json")
    assert runs["K6"] == runs["K7"]
    controls = {
        k: dict(zip(map(str, q), (per[k][:, 2] * cnt).tolist()))
        for k in ["K1", "K2", "K3", "K4", "K6", "fixed", "weights", "matched"]
    }
    return tag, dict(
        test=y.tolist(),
        scores={k: avg[k] for k in KEYS[:8]},
        runs=runs,
        structure=shape,
        effects=comparisons,
        controls=controls,
        posterior=data["posterior"],
        online=online,
        transitions=data["transitions"],
        sharing={k: v for k, v in sharing.items() if k != "trials"},
    )


if __name__ == "__main__":
    t, r, w = map(Path, sys.argv[1:4])
    if sys.argv[4] == "--dimensions":
        for part in PARTS:
            dimensions(t, r, w, part)
    else:
        data = dict(aggregate(t, r, w, p) for p in PARTS)
        (Path(sys.argv[4]) / "relative.json").write_text(json.dumps(data, separators=(",", ":")))
