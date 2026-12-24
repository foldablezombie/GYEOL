"""Paired outer comparisons. Three-factor attribution on previous-month weights."""

import csv, json, sys
from itertools import permutations
from law_m import HERE, read, save, np, Path, PARTS
from dynamics import LABELS, MAIN, CUMULATIVE
from selection import pair, joint


def effects(scores, per, n):
    pairs = [("M0", k) for k in MAIN[1:]] + [("M" + str(i), "M" + str(i + 1)) for i in range(1, 7)]
    pairs += [(k, "M6") for k in ["M1", "M2", "S0", "S3", "S5", "S6", "pair128", "mixed64"]]
    pairs += [("coarse", "M3"), ("full", "M3"), ("pair64", "mixed64"), ("pair64", "pair128")]
    pairs += [(k, "M6") for k in ["A3", "A5", "A6"]]
    pairs += [("S0", k) for k in ["S1", "S2", "S4"]]
    boot = np.random.default_rng(782).integers(len(n), size=(5000, len(n)))

    def diff(a, b):
        d = per[b] - per[a]
        bits = -d[:, 2] * n
        return dict(
            net_B=scores[a]["archive_B"] - scores[b]["archive_B"],
            ideal_bits=bits.sum(),
            recall_pp=100 * d[:, 0].mean(),
            mrr=d[:, 1].mean(),
            recall_ci=np.percentile(100 * d[boot, 0].mean(1), [2.5, 97.5]).tolist(),
            bits_per_event_ci=np.percentile(bits[boot].sum(1) / n[boot].sum(1), [2.5, 97.5]).tolist(),
            better=int((d[:, 0] > 0).sum()),
            worse=int((d[:, 0] < 0).sum()),
        )

    result = {a + "->" + b: diff(a, b) for a, b in pairs}
    return (
        result,
        attribute(scores, per, n, boot, result, False),
        attribute(scores, per, n, boot, result, True),
    )


def attribute(scores, per, n, boot, result, cumulative):
    def code(bits):
        if bits == 7:
            return "M6"
        if cumulative:
            return "M5" if bits == 0 else "A" + str(bits)
        return "S" + str(bits)

    keys = ["birth", "maintenance", "death"]
    share = {}
    for key in keys:
        marginal = []
        for order in permutations(keys):
            i = sum(1 << keys.index(z) for z in order[: order.index(key)])
            j = i + (1 << keys.index(key))
            marginal.append((code(i), code(j)))
        share[key] = {
            s: np.mean([scores[a][s] - scores[b][s] for a, b in marginal]) for s in ["archive_B"]
        }
        d = np.mean([per[b] - per[a] for a, b in marginal], axis=0)
        bits = -d[:, 2] * n
        share[key].update(
            ideal_bits=bits.sum(),
            recall_pp=100 * d[:, 0].mean(),
            bits_per_event_ci=np.percentile(bits[boot].sum(1) / n[boot].sum(1), [2.5, 97.5]).tolist(),
        )
    for a, b in [("ideal_bits", "ideal_bits"), ("recall_pp", "recall_pp"), ("archive_B", "net_B")]:
        assert abs(sum(v[a] for v in share.values()) - result[code(0) + "->M6"][b]) < 1e-8
    return share


def report(t, u, out, part):
    folder = out / part
    tag = part.split("/")[0]
    s = read(folder / "scores.json")
    scores = s["scores"]
    scores.update(read(folder / "cumulative.json"))
    models = s["tracks"]
    data = read(folder / "timing.json")
    for k, score in scores.items():
        assert score["archive_B"] == (folder / (k + ".jc")).stat().st_size
        assert score["rule_B"] == 7
    views = read(folder / "views.json")
    assert views["M6"] == views["M7"]
    d = t / "base" / part
    y = np.loadtxt(d / "test.tsv", int)
    q, n = np.unique(y[:, 0], return_counts=True)
    per = {k: np.load(folder / (k + ".per.npy")) for k in LABELS + CUMULATIVE}
    contrasts, share, cumulative = effects(scores, per, n)
    period = np.load(folder / "clock.npy")[q]
    for key in ["M6", "M7", "pair128", "mixed64", "pair64"]:
        actual = len(np.load(folder / (("mixed128" if key.startswith("M") else key) + ".npy")))
        for a in models[key]:
            assert a["known"] == actual and a["gap"] <= 1e-8
            actual += a["events"]
        assert actual == len(np.load(folder / "mixed128.npy")) + len(y)
    for rec in models["M6"]:
        at = period == rec["period"]
        assert int(n[at].sum()) == rec["events"]
        rec["bits"] = float(((per["S0"] - per["M6"])[at, 2] * n[at]).sum())
        rec["recall_pp"] = float(100 * (per["M6"] - per["S0"])[at, 0].mean())
    assert abs(sum(v["bits"] for v in models["M6"]) - contrasts["S0->M6"]["ideal_bits"]) < 1e-8
    # Comparable local Fisher rank on the same calibration rows for all mixtures.
    X = np.load(folder / "mixed128.npy")
    init = {k: pair(X, k == "M4") for k in ["M3", "M4"]}
    init["M5"] = joint(X)[0]
    init["M6"] = init["M7"] = init["M5"]
    structure = {}
    old = read(u / part / "scores.json")["structure"]
    for k, ref in zip(MAIN, ["L4", "L6", "fixedTree"]):
        structure[k] = old[ref]
    for k, w in init.items():
        V = X[:, w > 0]
        D = V / np.einsum("ni,i->n", V, w[w > 0])[:, None] - 1
        e = np.linalg.eigvalsh(np.einsum("ni,nj->ij", D, D))
        a = models[k][0]
        assert a["components"] == np.flatnonzero(w).tolist()
        structure[k] = dict(
            axes=a["axes"],
            active=a["active"],
            orders=a["order_counts"],
            full=a["full"],
            partial=int(((w[:128] > 0) & (w[128:] > 0)).sum()),
            rank=int((e > 1e-12 * e[-1]).sum()),
            effective=float(e.sum() ** 2 / np.square(e).sum()),
        )
    life = {
        k: sum(v[k] for v in models["M6"][1:])
        for k in ("birth", "kept", "death", "revived", "new_rank")
    }
    assert life["birth"] - life["death"] == models["M6"][-1]["active"] - models["M6"][0]["active"]
    if tag == "random":
        assert np.array_equal(per["M5"], per["M6"])
    payload = dict(
        queries=len(q),
        events=len(y),
        calibration=len(X),
        life=life,
        structure=structure,
        sharing=data,
        contributions=share,
        cumulative=cumulative,
        effects=contrasts,
        **s
    )
    dest = HERE / "results"
    save(dest / (tag + ".json"), payload)
    with (dest / (tag + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, ["model", *scores["M0"]], lineterminator="\n")
        writer.writeheader()
        for k, v in scores.items():
            writer.writerow(dict(model=k, **v))
    print(tag, life, share, flush=True)
    payload["controls"] = {
        k: dict(zip(map(str, q), (per[k][:, 2] * n).tolist()))
        for k in ["M6", "M0", "S6", "S5", "S3", "S0"]
    }
    payload["scores"] = {k: scores[k] for k in MAIN}
    payload.update(test=y.tolist(), runs=views)
    return tag, payload


if __name__ == "__main__":
    t, u, out, viewer = map(Path, sys.argv[1:])
    data = dict(report(t, u, out, p) for p in PARTS)
    (viewer / "activation.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
