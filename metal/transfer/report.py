"""Build public aggregate tables and an offline, title-only viewer."""

from pathlib import Path
import numpy as np
import json, sys, csv, collections, shutil
from prepare import ROOT, names, frames
from evaluate import MODELS, P


def summarize(a):
    i, n, h, r, b, s, k, j, dup, cross = a.T
    valid = n > 0

    def mean(x):
        return float(np.mean(x)) if len(x) else None

    return dict(
        test=len(a),
        queries=int(valid.sum()),
        citations=int(n.sum()),
        hits=int(h.sum()),
        recall=mean(h[valid] / n[valid]),
        mrr10=mean(r[valid]),
        suffix_B=b.sum(),
        S_B=s.sum(),
        K_B=k.sum(),
        SK_B=j.sum(),
        style_B=(k - j).sum(),
        knowledge_proxy_B=(s - j).sum(),
        joint_gain_B=(b - j).sum(),
        interaction_B=(s + k - j - b).sum(),
        K_rate=(b - k).sum() / b.sum(),
        K_win=mean(k < b),
        same=mean(dup),
        outside=mean(cross),
    )


def writecsv(dest, rows):
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(b):
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    rows = json.loads((b / "rows.json").read_bytes())
    groups = np.array([r["group"] for r in rows])
    sizes = np.array([len(x) for x in frames(b / "raw")])
    full = np.load(b / "bytes.npz")
    mixed = np.load(b / "all/metrics.npy")
    cross = np.concatenate([np.load(b / f"omit{i}/metrics.npy") for i in range(6)])
    for a in (mixed, cross):
        assert a.shape == (2400, 8, 10) and np.array_equal(a[:, 6], a[:, 7])
        assert np.all(a[:, :, 0] == np.arange(P, 12000)[:, None])
    assert np.all(cross[:, :, 9] == 1)
    timing = json.loads((b / "all/timing.json").read_bytes())
    shutil.copyfile(b / "manifest.tsv", dest / "manifest.tsv")
    (dest / "timing.json").write_text(json.dumps(timing, indent=2))
    out = []
    eff = []
    for m, tag in enumerate(MODELS):
        # Same 547 queries and same candidates as the omit run, retaining the
        # representation learned on the entire historical sample.
        from search import top

        mixed_scores = np.load(b / "all" / (tag + ".npy"), mmap_mode="r")
        restrict = np.full(2400, np.nan)
        for f in range(6):
            cand = np.where(groups[:P] != f)[0]
            for j in np.where((groups[P:] == f) & (cross[:, m, 1] > 0))[0]:
                ranked = cand[top(mixed_scores[j, cand], 10)]
                restrict[j] = np.isin(ranked, rows[P + j]["target"]).sum() / cross[j, m, 1]
        t = timing[tag]
        eff.append(
            dict(
                model=tag,
                feature_s=t["feature_s"],
                query_s=t["query_s"],
                gpu_ms=t["median_ms"],
                ops=t["ops"],
                buffers=t["buffer_B"],
                max_abs=t["abs_error"],
                support=t["support"],
                empty=t["empty"],
            )
        )
        for g, name in enumerate(names + ["전체"]):
            mask = groups == g if g < 6 else groups >= 0
            test = mask[P:]
            raw = int(sizes[mask].sum())
            arc = int(full["costs"][m, mask].sum())
            base = int(full["base"][mask].sum())
            entry = dict(
                model=tag,
                group=name,
                raw_B=raw,
                archive_B=arc,
                ratio=1 - arc / raw,
                vs_local_B=base - arc,
                **summarize(mixed[test, m]),
            )
            entry.update({"omit_" + k: v for k, v in summarize(cross[test, m]).items()})
            v = test & np.isfinite(restrict)
            diffs = cross[v, m, 2] / cross[v, m, 1] - restrict[v]
            if m < 2:
                assert np.all(diffs == 0)
            lo, hi = (
                np.quantile(
                    np.random.default_rng(1549).choice(diffs, (2000, len(diffs))).mean(1),
                    [0.025, 0.975],
                )
                if len(diffs)
                else (None, None)
            )
            entry.update(
                restricted_recall=float(np.mean(restrict[v])) if len(diffs) else None,
                refit_delta=float(diffs.mean()) if len(diffs) else None,
                refit_lo=lo,
                refit_hi=hi,
            )
            out.append(entry)
    writecsv(dest / "metrics.csv", out)
    writecsv(dest / "performance.csv", eff)
    sub = collections.Counter((names[r["group"]], r["field"], r["subfield"]) for r in rows)
    writecsv(
        dest / "composition.csv",
        [
            dict(group=g, field=f, subfield=s, n=n)
            for (g, f, s), n in sorted(sub.items(), key=lambda x: (x[0][0], -x[1]))
        ],
    )
    for x in out:
        if x["group"] == "전체" or x["model"] == "O4":
            print(
                *[
                    f"{k}={x[k]}"
                    for k in (
                        "model",
                        "group",
                        "ratio",
                        "vs_local_B",
                        "queries",
                        "citations",
                        "style_B",
                        "knowledge_proxy_B",
                        "joint_gain_B",
                        "recall",
                        "omit_queries",
                        "omit_citations",
                        "omit_recall",
                        "omit_K_rate",
                    )
                ]
            )
    return rows, out, eff


if __name__ == "__main__":
    b = Path(sys.argv[1])
    rows, out, eff = report(b)
    from view import build

    build(b, rows, out, eff)
    from view import standalone

    standalone(b)
    if (b.parent / "arxiv-pred/viewer").is_dir():
        standalone(b.parent / "arxiv-pred")
