"""Compare paired predictions. Only this stage reads withheld citation labels."""

import csv, json, sys
from pathlib import Path
import numpy as np
from baselines import TAGS, P
from corpus import NAMES, SIZE
from report_p import write
from data_n import frames

ROOT = Path(__file__).resolve().parent
MODELS = TAGS + ["Q" + str(j) for j in range(2, 8)]
SPLITS = ["mixed", "restricted", "omitted"]


def ranks_for(z):
    cand = np.fromfile(z / "candidates", "i").reshape(-1, 3, 20)
    new = np.fromfile(z / "top", "i").reshape(-1, 3, 6, 10)
    assert np.array_equal(new[:, :, 4], new[:, :, 5]) and np.all(new >= 0)
    assert (np.diff(np.sort(new, axis=-1), axis=-1) > 0).all()
    for i in range(6):
        assert (new[:, :, i, :, None] == cand[:, :, None, :]).any(-1).all()
    return np.concatenate((np.load(z / "base.npy"), new), axis=2)


def bootstrap(a, b, split, measure, label):
    d = a - b
    rng = np.random.default_rng(20261225)
    dist = np.concatenate([d[rng.integers(len(d), size=(64, len(d)))].mean(1) for _ in range(64)])
    lo, hi = np.quantile(dist, [0.025, 0.975])
    return dict(
        split=split,
        measure=measure,
        contrast=label,
        n=len(d),
        mean=float(d.mean()),
        low=float(lo),
        high=float(hi),
    )


def score(rows, group, ranks, s, ok):
    refs = np.zeros(len(ok), int)
    hits = np.zeros((len(ok), len(MODELS)), int)
    rr = np.zeros_like(hits, float)
    for i, r in enumerate(rows[P:]):
        truth = [j for j in r["target"] if not s or group[j] != r["g"]]
        ids = ranks[i, s]
        if s:
            assert not np.any((ids >= 0) & (group[ids] == r["g"]))
        refs[i] = len(truth)
        if truth:
            match = np.isin(ids, truth)
            hits[i] = match.sum(1)
            rr[i] = match.any(1) / (1 + match.argmax(1))
    eligible = ok & (refs > 0)
    assert (eligible.sum(), refs[eligible].sum()) == [(4738, 9547), (420, 517), (420, 517)][s]
    rec = hits / np.maximum(refs[:, None], 1)
    print(SPLITS[s], np.round(rec[eligible].mean(0) * 100, 3), flush=True)
    return refs, hits, rec, rr


def effects(split, src, kind, c):
    # Same donors in all factorial arms. Raw archive allows shorter fallback, future does not.
    fixed, auto, one, two, fisher, shared, zero, z1, z2, no_fixed, no_auto, f1 = map(int, c.sum(0))
    return dict(
        split=split,
        source=src,
        stream=kind,
        documents=len(c),
        zero_B=zero,
        fixed_B=no_fixed,
        auto_B=no_auto,
        zero_one_B=z1,
        zero_two_B=z2,
        tensor_one_B=one,
        tensor_two_B=two,
        tensor_solo_gain_B=zero - no_auto,
        order_selection_gain_B=no_fixed - no_auto,
        first_gain_B=no_auto - one,
        tensor_given_one_B=z1 - one,
        tensor_given_two_B=z2 - two,
        second_given_zero_B=z1 - z2,
        second_given_tensor_B=one - two,
        joint_B=z1 - two,
        interaction_B=(one - two) - (z1 - z2),
        fisher_second_B=f1 - fisher,
    )


def timing(z, dest):
    lines = (z / "gpu.log").read_text().splitlines()

    def get(name):
        return next(x.split() for x in lines if x.startswith(name + " "))

    a = get("pairs")
    b = get("cpu")
    t = np.array([list(map(float, x.split()[2:])) for x in lines if x.startswith("mode ")])
    result = dict(
        device=lines[0],
        packed_input_s=float(b[1]),
        gpu_pipeline_wall_s=float(b[3]),
        max_allocated_buffer_B=int(b[5]),
        max_cpu_error_per_event=float(b[7]),
        batches=int(b[9]),
        fixed_and_auto_ms=t[0, 0],
        joint_ms=t[1, 0],
    )
    for name in ["choice", "solo", "archive", "suffix", "audit", "base"]:
        result[name] = (z / (name + ".log")).read_text().splitlines()
    measures = []
    for j in range(2):
        raw = t[2 + j]
        measures.append(
            dict(
                model="Q" + str(j + 6),
                pairs=int(a[1 + 2 * j]),
                cells=int(a[5 + 2 * j]),
                root_evaluations=2 * 8193 * result["batches"] if j else 4 * int(a[5]),
                gpu_median_ms=float(np.median(raw)),
                **{"trial_" + str(k + 1) + "_ms": float(x) for k, x in enumerate(raw)}
            )
        )
    assert len(result["audit"]) == 7
    write(dest, "performance.csv", measures)
    (dest / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
    return measures


def report(h, z):
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    rows = json.loads((h / "rows.json").read_bytes())
    group = np.array([r["g"] for r in rows])
    ok = np.array([not r["repeat"] for r in rows[P:]])
    assert np.bincount(group).tolist() == SIZE and ok.sum() == 23090
    ranks = ranks_for(z)
    scores = [score(rows, group, ranks, s, ok) for s in range(3)]
    if "predict" in sys.argv:
        return
    prev = np.load(h / "account.npz")
    raw = prev["sizes"][:, 0]
    future = np.array([len(x) for x in frames(h / "future")])
    full = np.fromfile(z / "archive.sizes", "i").reshape(40000, 12).astype("i8")
    cond = np.fromfile(z / "suffix.sizes", "i").reshape(len(ok), 3, 12).astype("i8")
    archive = np.column_stack((np.load(z / "zsize.npy"), full[:, :6]))
    past = prev["result"]
    suffix = np.concatenate(
        [past[:, :, [2, 5, 0], 2], np.load(z / "q1suffix.npy")[:, :, None], cond[:, :, :6]], axis=2
    ).astype("i8")
    base = np.concatenate(
        [np.repeat(past[:, :, 0, 0, None], 4, axis=2), cond[:, :, [9, 10, 10, 10, 10, 10]]], axis=2
    ).astype("i8")
    assert np.array_equal(archive[:, -1], archive[:, -2]) and np.array_equal(
        suffix[:, :, -1], suffix[:, :, -2]
    )
    for i, name in enumerate(MODELS):
        assert (
            int(archive[:, i].sum()) == (z / (name + (".zarc" if i < 4 else ".arc"))).stat().st_size
        )
    assert int(raw.sum()) == 1954383109
    modes = np.fromfile(z / "modes", "i").reshape(40000, 8)
    stats = []
    eff = []
    ci = []
    selection = []
    for s, split in enumerate(SPLITS):
        refs, hits, rec, rr = scores[s]
        for g, src in enumerate(NAMES + ["전체"]):
            mask = group == g if g < 5 else np.ones(len(group), bool)
            sub = mask[P:] & ok
            test = sub & (refs > 0)
            if s == 0:
                eff.append(effects(split, src, "archive", full[mask]))
                for j, (k, d) in enumerate(
                    [(1, 256), (2, 1024), (2, 4096), (3, 1024), (3, 4096)], 1
                ):
                    sel = mask & (modes[:, 0] == j)
                    selection.append(
                        dict(
                            source=src,
                            order=k,
                            tensor_axes=k + 1,
                            buckets=d,
                            selected=int(sel.sum()),
                            selected_eval=int((sel[P:] & ok).sum()),
                            active_rows_median=(
                                float(np.median(modes[sel, 6])) if sel.any() else None
                            ),
                            active_cells_median=(
                                float(np.median(modes[sel, 7])) if sel.any() else None
                            ),
                        )
                    )
            eff.append(effects(split, src, "suffix", cond[sub, s]))
            for i, name in enumerate(MODELS):
                used = int(archive[mask, i].sum())
                size = int(raw[mask].sum())
                orig = int(base[sub, s, i].sum())
                stored = int(suffix[sub, s, i].sum())
                stats.append(
                    dict(
                        split=split,
                        source=src,
                        model=name,
                        test=int(sub.sum()),
                        queries=int(test.sum()),
                        citations=int(refs[test].sum()),
                        hits=int(hits[test, i].sum()),
                        recall=float(rec[test, i].mean()) if test.any() else None,
                        mrr10=float(rr[test, i].mean()) if test.any() else None,
                        raw_B=None if s else size,
                        archive_B=None if s else used,
                        ratio=None if s else 1 - used / size,
                        suffix_raw_B=int(future[sub].sum()),
                        base_B=orig,
                        suffix_B=stored,
                        K_gain_B=orig - stored,
                        K_rate=1 - stored / orig,
                        suffix_bpb=8 * stored / float(future[sub].sum()),
                    )
                )
        eligible = ok & (refs > 0)
        for i, j in [(3, 0), (3, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6), (8, 7), (8, 0)]:
            label = MODELS[i] + "-" + MODELS[j]
            ci.append(
                bootstrap(100 * rec[eligible, i], 100 * rec[eligible, j], split, "recall_pp", label)
            )
            ci.append(
                bootstrap(
                    suffix[ok, s, j], suffix[ok, s, i], split, "suffix_saved_B_per_doc", label
                )
            )
    write(dest, "metrics.csv", stats)
    write(dest, "ablation.csv", eff)
    write(dest, "orders.csv", selection)
    write(dest, "intervals.csv", ci)
    perf = timing(z, dest)
    from view_q import build

    build(h, z, dest, rows, P, stats, perf, ranks, base - suffix, eff, modes)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:3]))
