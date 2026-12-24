"""Summaries, coverage and paired paper-level confidence intervals."""

import csv, json, sys
from pathlib import Path
import numpy as np
from experiment import ROOT, MODELS
from corpus import NAMES, SIZE, YEAR


def write(dest, name, records):
    with (dest / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)


def summarize(h, dest):
    dest.mkdir(exist_ok=True)
    rows = json.loads((h / "rows.json").read_bytes())
    train = sum(r["year"] <= YEAR for r in rows)
    names = NAMES + ["전체"]
    group = np.array([r["g"] for r in rows])
    assert np.bincount(group).tolist() == SIZE
    assert all(r["year"] <= YEAR for r in rows[:train])
    ok = np.array([not r["repeat"] for r in rows[train:]])
    a = np.load(h / "account.npz")
    raw = a["sizes"]
    ranks = a["ranks"]
    costs = a["result"]
    assert len(raw) == sum(SIZE) and len(ok) == len(ranks)
    stats = []
    intervals = []
    controls = {}
    coverage = []
    for g, name in enumerate(names):
        mask = (group == g) if g < 5 else np.ones(len(group), bool)
        sub = mask[train:] & ok
        coverage.append(
            dict(
                source=name,
                all=int(mask.sum()),
                history=int(mask[:train].sum()),
                test=int(sub.sum()),
                possible_repeat=int((~ok & mask[train:]).sum()),
                with_OA=sum("oa" in r for r, v in zip(rows[train:], sub) if v),
                bytes=int(raw[mask, 0].sum()),
            )
        )
    write(dest, "sources.csv", coverage)
    for j, tag in enumerate(["mixed", "restricted", "omitted"]):
        counts = np.zeros(len(ok), int)
        hits = np.zeros((len(ok), len(MODELS)))
        first = np.zeros_like(hits)
        for d, r in enumerate(rows[train:]):
            truth = [u for u in r["target"] if not j or group[u] != r["g"]]
            ids = ranks[d, j]
            if j:
                assert not np.any((ids >= 0) & (group[ids] == r["g"]))
            counts[d] = len(truth)
            if truth:
                match = np.isin(ids, truth)
                hits[d] = match.sum(1)
                first[d] = match.any(1) / (1 + match.argmax(1))
        B, S, K, SK = costs[:, j].transpose(2, 0, 1)
        for g, name in enumerate(names):
            mask = (group == g) if g < 5 else np.ones(len(group), bool)
            sub = mask[train:] & ok
            eligible = sub & (counts > 0)
            n = int(eligible.sum())
            ids = ranks[sub, j, :, 0]
            differently = (group[ids] != group[train:][sub, None]) & (ids >= 0)
            rs = hits[eligible] / counts[eligible, None]
            for m, model in enumerate(MODELS):
                base, s, k, sk = [float(a[sub, m].sum()) for a in (B, S, K, SK)]
                local = int(raw[mask, 1].sum())
                used = int(raw[mask, 2 + m].sum())
                size = int(raw[mask, 0].sum())
                stats.append(
                    dict(
                        split=tag,
                        source=name,
                        model=model,
                        test=int(sub.sum()),
                        queries=n,
                        citations=int(counts[eligible].sum()),
                        hits=int(hits[eligible, m].sum()),
                        recall=float(rs[:, m].mean()) if n else None,
                        mrr10=float(first[eligible, m].mean()) if n else None,
                        style_B=k - sk,
                        knowledge_proxy_B=s - sk,
                        joint_gain_B=base - sk,
                        K_gain_B=base - k,
                        K_rate=(base - k) / base,
                        base_B=base,
                        S_B=s,
                        K_B=k,
                        SK_B=sk,
                        cross_donor=float(differently[:, m].mean()),
                        no_donor=int((ids[:, m] < 0).sum()),
                        raw_B=None if j else size,
                        archive_B=None if j else used,
                        ratio=None if j else 1 - used / size,
                        vs_local_B=None if j else local - used,
                    )
                )

            # Same sampled documents for each pair. No interval for tiny citation pools.
            def ci(label, sample):
                if len(sample) < 20:
                    return
                rng = np.random.default_rng(81)
                boot = np.concatenate(
                    [
                        sample[rng.integers(len(sample), size=(32, len(sample)))].mean(1)
                        for _ in range(32)
                    ]
                )
                lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
                for m, model in enumerate(MODELS):
                    intervals.append(
                        dict(
                            split=tag,
                            source=name,
                            model=model,
                            measure=label,
                            n=len(sample),
                            mean=sample[:, m].mean(),
                            low=lo[m],
                            high=hi[m],
                        )
                    )

            ci("recall_minus_O2", rs - rs[:, 0:1])
            if j == 1:
                controls[g] = (eligible.copy(), rs)
            elif j == 2:
                same, restricted = controls[g]
                assert np.array_equal(eligible, same)
                ci("recall_omitted_minus_restricted", rs - restricted)
            if g == 5:
                if j == 2:
                    ci("body_B_omitted_minus_restricted", (costs[:, 1, :, 2] - K)[sub])
                ci("conditional_style_B_per_paper", (K - SK)[sub])
                ci("conditional_body_B_per_paper", (S - SK)[sub])
                ci("body_B_minus_O2", (K[:, 0:1] - K)[sub])
            if g == 5:
                print(tag, n, counts[eligible].sum(), flush=True)
    write(dest, "metrics.csv", stats)
    write(dest, "intervals.csv", intervals)
    fits = {
        key: json.loads((h / key / "timing.json").read_bytes())
        for key in ["mix"] + [f"omit{g}" for g in range(5)]
    }
    perf = []
    speed = []
    for job, x in fits.items():
        for model in MODELS:
            t = x[model]
            deps = {"P4": MODELS[:5], "P5": ["P3"], "P6": ["P3"], "P7": ["P3"]}.get(model, [])
            chain = deps + [model]
            if job == "mix":
                for g, source in enumerate(NAMES):
                    q = int((group[train:] == g).sum())
                    ms = sum(x[v]["source_ms"][g] for v in chain if v != "P4")
                    speed.append(
                        dict(
                            source=source,
                            model=model,
                            ranked=q,
                            gpu_queries_ms=ms,
                            queries_per_s=q * 1000 / ms,
                            shared_graph_ms=sum(x[v]["source_ms"][5] for v in chain if v != "P4"),
                        )
                    )
            perf.append(
                dict(
                    fit=job,
                    model=model,
                    train=x["train"],
                    test=x["test"],
                    device=x["O2"]["device"],
                    features_s=t["features_s"],
                    gpu_ms=t["ms"] if model != "P4" else None,
                    gpu_total_ms=sum(x[v]["ms"] for v in chain),
                    search_wall_s=t["wall_s"],
                    products=t["products"],
                    roots=t["roots"],
                    buffer_B=t["buffer_B"],
                    max_check_err=t["max_err"],
                    original_grammar_s=x["original_s"] if "O2" in chain else 0,
                    plain_grammar_s=(
                        x["plain_s"] if any(v in chain for v in ["P1", "P2", "P3"]) else 0
                    ),
                )
            )
    write(dest, "source_speed.csv", speed)
    write(dest, "performance.csv", perf)
    for r in perf[: len(MODELS)]:
        r["source_query_ms"] = [
            row["gpu_queries_ms"] for row in speed if row["model"] == r["model"]
        ]
    fits["coding"] = dict(verified_suffixes=int(a["checks"]), wall_s=float(a["wall"]))
    (dest / "timing.json").write_text(json.dumps(fits, indent=2))
    with (dest / "manifest.tsv").open("w") as f:
        print("uid", "repository", "year", "openalex", "sha256", "split", sep="\t", file=f)
        for i, r in enumerate(rows):
            print(
                r["uid"],
                NAMES[r["g"]],
                r["year"],
                r.get("oa", ""),
                r["sha"],
                "train" if i < train else ("archive_only" if r["repeat"] else "test"),
                sep="\t",
                file=f,
            )
    with (dest / "targets.tsv").open("w") as f:
        print("query_row", "candidate_row", sep="\t", file=f)
        for i in range(train, len(rows)):
            for j in rows[i]["target"]:
                print(i, j, sep="\t", file=f)
    return rows, train, stats, perf[:9]


if __name__ == "__main__":
    h = Path(sys.argv[1])
    dest = ROOT / "results"
    rows, p, stats, perf = summarize(h, dest)
    from view_p import build

    build(h, dest, rows, p, stats, perf)
