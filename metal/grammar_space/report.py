"""Join citation labels only after the rankings have been frozen."""

import csv, json
from statistics import median
from pathlib import Path
import numpy as np
from model import ROOT as o
from measure_space import catalog, metadata, agree, b64

out = Path(__file__).parent / "results"
d = o.parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def size(path):
    return path.stat().st_size


def select(tab, name):
    return next(r for r in tab if r["model"] == name)


def med(tab, k):
    return median(float(r[k]) for r in tab)


def js(name):
    return json.loads((o / name).read_text())


def cost(ds, m):
    f = o / ds
    real = ds == "real"
    if m == "Z7":
        h = d / "multi-z1" / ds
        r = read(h / "archive.csv")[0]
        assert int(r["archive_B"]) == size(h / "Z4.gzm")
        return size(h / "Z4.gzm"), 0, int(r["header_B"])
    if m == "G6" and not real:
        return size(f / "native/g6.gyl"), 0, 12
    extra = 0 if real or m == "AA7" else size(f / "alphabet")
    i = int(m[-1]) if m != "G6" else 0
    if i <= 4:
        base = d / "induction/g6.gyl" if real else f / "g6.gyl"
        with base.open("rb") as g:
            g.seek(8)
            header = 12 + int.from_bytes(g.read(4), "little")
        return (
            size(base) + extra,
            (size(f / ("g6.gyl" if i == 0 else "compact.gyl")) if real else 0),
            header,
        )
    h = size(f / f"h{min(i,6)}")
    view = size(f / f"view{min(i,6)}.aa")
    return (
        h + extra + (size(f / f"full{i}.aa") if real else view),
        view if real else 0,
        h,
    )


def main():
    names = ["Z7", "G6"] + ["AA" + str(i) for i in range(8)]
    meta = json.loads((d / "multi-p1/rows.json").read_bytes())
    p = 16902
    assert len(meta) == 40000 and all(
        (r["year"] <= 2017) == (i < p) for i, r in enumerate(meta)
    )
    test = np.array(
        [
            i
            for i, r in enumerate(meta)
            if i >= p and r["target"] and not r.get("repeat")
        ]
    )
    gold = [set(meta[i]["target"]) for i in test]
    assert test.min() >= p and len(test) == 4738 and sum(map(len, gold)) == 9547
    papers = catalog()["papers"]
    assert len(papers) == len(meta)
    assert all(p[:2] == [m["year"], m["g"]] for p, m in zip(papers, meta))
    labels = dict(zip(["source", "pmc", "arxiv"], metadata()))
    subs = np.random.default_rng(4320).integers(
        0, len(test), (2000, len(test)), dtype=np.int32
    )
    scores = {}
    ranks = {}
    metrics = []
    timing = []
    reuse = []
    groups = []
    devices = []
    controls = []
    plans = js("plan.json")
    for ds, n, p, raw in [
        ("real", 40000, 16902, 1954383109),
        ("sim", 512, 256, 4194304),
    ]:
        f = o / ds
        z = o / "base" / ds
        decoded = js(ds + "/view.checked")
        if ds == "real":
            assert len(js("real/full.checked")) == 3
        tables = read(f / "paired.csv")
        gpu = read(f / "gpu.csv")
        r = read(f / "reuse.csv")
        assert len(r) == 10 and len({x["checksum"] for x in r}) == 1
        for v in r:
            reuse.append(dict(dataset=ds, **v))
        for m in names:
            real = ds == "real"
            full, view, header = cost(ds, m)
            total = full + view
            base = cost(ds, "G6")[0]
            rank = np.fromfile((z if m == "Z7" else f) / (m + ".top"), "<i4").reshape(
                n - p, 10
            )
            assert (rank >= -1).all() and (rank < p).all()
            row = dict(
                dataset=ds,
                model=m,
                lossy=m == "AA7",
                raw_B=raw,
                body_B=full,
                header_in_body_B=header,
                masked_B=view,
                total_B=total,
                extra_vs_G6_B=total - base,
                body_saving=1 - full / raw,
                saving=1 - total / raw,
                coverage=float((rank[:, 0] >= 0).mean()),
            )
            if real:
                test_rank = rank[test - p]
                vals = np.array(
                    [
                        [
                            len(t.intersection(a)) / len(t),
                            next((1 / (j + 1) for j, k in enumerate(a) if k in t), 0),
                        ]
                        for a, t in zip(test_rank, gold)
                    ]
                )
                scores[m] = vals[:, 0]
                ranks[m] = b64(test_rank.astype("<u2"))
                row.update(
                    recall=float(vals[:, 0].mean()), mrr=float(vals[:, 1].mean())
                )
                for key, y in labels.items():
                    row["retrieval_" + key] = agree(rank, y, np.arange(p, n))
                for j, src in enumerate(
                    ["arXiv", "PMC", "peS2o", "ACL-OCL", "DHQ-Janeway"]
                ):
                    ix = labels["source"][test] == j
                    groups.append(
                        dict(
                            model=m,
                            source=src,
                            n=int(ix.sum()),
                            recall=float(vals[ix, 0].mean()),
                            mrr=float(vals[ix, 1].mean()),
                        )
                    )
            else:
                hit = (rank[:, 0] >= 0) & (rank[:, 0] % 32 == np.arange(256) % 32)
                row.update(same=int(hit[:128].sum()), renamed=int(hit[128:].sum()))
            metrics.append(row)
            if m == "Z7":
                c = select(read(z / "cpu.csv"), m)
                reps = [v for v in read(z / "times.csv") if v["model"] == m]
                g = [
                    v
                    for v in read(z / "gpu.csv")
                    if v["model"] == m and v["mode"] == "full"
                ]
                assert all(int(v["errors"]) == 0 for v in g)
                times = dict(
                    index_ms=float(c["preparation_ms"]),
                    rank_ms=med(reps, "full_ms"),
                    postings=int(c["postings"]),
                    visits=int(c["visits"]),
                    device_ms=med(g, "gpu_ms"),
                    wall_ms=med(g, "total_ms"),
                    replay_ms=med(g, "replay_ms"),
                    errors=0,
                    prep_ms=med(g, "prepare_ms"),
                    posting_B=int(g[0]["index_B"]),
                    query_B=int(g[0]["query_B"]),
                    out_B=int(g[0]["output_B"]),
                )
            else:
                c = select(tables, m)
                g = select(gpu, m)
                times = {
                    k: (float(v) if k.endswith("_ms") else int(v))
                    for r in (c, g)
                    for k, v in r.items()
                    if k != "model"
                }
                assert times["errors"] == 0
                code = (
                    "source"
                    if m in ["G6", "AA0"]
                    else (
                        "plain"
                        if m in ["AA1", "AA2", "AA3", "AA4"]
                        else ("5" if m == "AA5" else "6")
                    )
                )
                if m != "G6" or real:
                    times["read_ms"] = decoded[code] * 1000
            times["gpu_buffers_B"] = sum(
                times[k] for k in ["posting_B", "query_B", "out_B"]
            )
            timing.append(dict(dataset=ds, model=m, **times))
        for pair in [("AA2", "AA3"), ("AA6", "AA7")] + (
            [("G6", "AA0")] if real else []
        ):
            x, y = [(f / (m + ".top")).read_bytes() for m in pair]
            assert x == y
        for device in ["CPU", "Metal", "MLCPU", "NE"]:
            tab = read(o / ("ne.csv" if device in ["MLCPU", "NE"] else "dev.csv"))
            for mode in ["direct", "shared"]:
                g = [
                    r
                    for r in tab
                    if r["dataset"] == ds
                    and r["mode"] == mode
                    and r["device"] == device
                ]
                assert len(g) == (20 if device in ["NE", "MLCPU"] else 42) and all(
                    int(r["mismatches"]) == 0 for r in g
                )
                rec = {
                    k: int(g[0][k]) for k in ("rows", "input_B", "output_B", "lookup_B")
                }
                buf = rec["input_B"] + rec["output_B"] + rec["lookup_B"]
                devices.append(
                    dict(
                        dataset=ds,
                        device=device,
                        mode=mode,
                        **rec,
                        core_ms=med(g, "core_ms"),
                        wall_ms=med(g, "wall_ms"),
                        p25_ms=float(
                            np.quantile([float(r["wall_ms"]) for r in g], 0.25)
                        ),
                        p75_ms=float(
                            np.quantile([float(r["wall_ms"]) for r in g], 0.75)
                        ),
                        buffer_B=buf,
                        final_B=4 * 256 * n,
                        runs=len(g),
                        mismatches=0,
                    )
                )
    for a, b in [
        ("AA2", "Z7"),
        ("AA2", "AA1"),
        ("AA4", "AA3"),
        ("AA5", "AA4"),
        ("AA6", "AA5"),
        ("AA7", "AA6"),
    ]:
        diff = scores[a] - scores[b]
        low, high = np.quantile(diff[subs].mean(1), [0.025, 0.975])
        controls.append(
            dict(
                model=a,
                reference=b,
                delta=diff.mean(),
                low=low,
                high=high,
                better=(diff > 0).sum(),
                worse=(diff < 0).sum(),
            )
        )
    assert ranks["AA6"] == ranks["AA7"]
    # Equal rankings refer to one byte array.
    keep = {k: v for k, v in ranks.items() if k.startswith("AA") and k not in ["AA3", "AA7"]}
    relation = read(o / "verified.csv")[0]
    assert int(relation["mismatches"]) == 0 and int(relation["documents"]) == 40000
    geom = js("geometry.json")
    preserved = [
        dict(dataset="real", **relation),
        dict(dataset="sim", **read(o / "sim-verified.csv")[0]),
    ]
    for row in preserved:
        row["oracle_B"] = row.pop("raw_bytes")
    for name, rows in [
        ("metrics", metrics),
        ("search", timing),
        ("geometry", geom),
        ("devices", devices),
        ("groups", groups),
        ("paired", controls),
        ("reuse", reuse),
        ("projection_runs", read(o / "dev.csv") + read(o / "ne.csv")),
        ("preserved", preserved),
    ]:
        write(name, rows)
    fits = {ds: js(ds + "/fit.json") for ds in ["real", "sim"]}
    (out / "models.json").write_text(json.dumps(dict(fits=fits, plans=plans), indent=2))
    # Full reports retain the control models. The page and downloads use AA only.
    aa_metrics = [
        {k: v for k, v in row.items() if k != "extra_vs_G6_B"}
        for row in metrics if row["model"].startswith("AA")
    ]
    aa_search = [row for row in timing if row["model"].startswith("AA")]
    write("aa-metrics", aa_metrics)
    write("aa-search", aa_search)
    web = dict(
        tests=[[int(i), meta[i]["target"]] for i in test],
        metrics=aa_metrics,
        search=aa_search,
        devices=devices,
        queries=b64(test.astype("<u2")),
        ranks=keep,
        maps=js("maps.json"),
        relation=relation,
    )
    (out / "web.js").write_text(
        "const AASPACE="
        + json.dumps(web, separators=(",", ":"), allow_nan=False, ensure_ascii=False).replace("</", r"<\/")
        + ";\n"
    )


if __name__ == "__main__":
    main()
