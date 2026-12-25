"""Paired retrospective evaluation. Only this module consults later labels."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.stats import rankdata
from report_p import write
from corpus import NAMES, SIZE
from data_n import frames
from report import bootstrap
from baselines import P
from view_r import build

ROOT = Path(__file__).resolve().parent
MODELS = ["R" + str(i) for i in range(8)]
SPLITS = ["mixed", "restricted", "omitted"]
V = 40000 - P


def corr(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def outcome(rows, groups, pred, ok, old, s):
    counts = np.zeros(V, int)
    hits = np.zeros((V, 8), int)
    rr = np.zeros_like(hits, float)
    ceiling = np.zeros((V, 4))
    bits = np.zeros((V, 2))
    ids = pred["ranks"][:, s]
    assert np.all((ids >= 0) & (ids < P))
    if s:
        assert (groups[ids] != groups[P:, None, None]).all()
    assert (np.diff(np.sort(ids, axis=2), axis=2) > 0).all()
    pools = pred["pool"][:, s]
    weights = pred["probs"][:, s]
    rest = pred["outside"][:, s]
    for i, r in enumerate(rows[P:]):
        truth = [j for j in r["target"] if not s or groups[j] != r["g"]]
        if not truth:
            continue
        counts[i] = len(truth)
        match = np.isin(ids[i], truth)
        hits[i] = match.sum(1)
        rr[i] = match.any(1) / (match.argmax(1) + 1)
        K = int((old[i, s] >= 0).sum())
        for m, pool in enumerate((old[i, s], pools[i], pools[i, :K], pools[i, :20])):
            ceiling[i, m] = min(10, int(np.isin(pool, truth).sum())) / len(truth)
        mask = np.isin(pools[i], truth)
        unlisted = P - 32 - (int((groups[:P] == r["g"]).sum()) if s else 0)
        bits[i] = -(
            np.log2(weights[i][:, mask].astype(float)).sum(1)
            + (len(truth) - mask.sum()) * np.log2(rest[i] / unlisted)
        ) / len(truth)
    test = ok & (counts > 0)
    assert (test.sum(), counts[test].sum()) == [(4738, 9547), (420, 517), (420, 517)][s]
    rec = hits / np.maximum(1, counts[:, None])
    assert np.isfinite(bits).all()
    print(SPLITS[s], rec[test].mean(0), ceiling[test].mean(0), bits[test].mean(0), flush=True)
    return counts, hits, rec, rr, ceiling, bits


def load_bytes(h, z, y):
    history = np.fromfile(y / "history.sizes", "i").reshape(P, 3, 6).astype("i8")
    archive = np.fromfile(y / "archive.sizes", "i").reshape(V, 10, 6).astype("i8")
    future = np.fromfile(y / "suffix.sizes", "i").reshape(V, 3, 10, 6).astype("i8")
    full = np.concatenate([history[:, [0, 2, 2, 2, 2, 1, 1, 2, 0, 0]], archive])
    a = np.load(h / "account.npz")
    raw = a["sizes"][:, 0]
    old = np.fromfile(z / "archive.sizes", "i").reshape(40000, 12)
    oldtest = np.fromfile(z / "suffix.sizes", "i").reshape(V, 3, 12)
    ix = [0, 1, 2, 3, 4, 4]
    saved = np.column_stack([np.load(z / "zsize.npy")[:, 3], old[:, 0], full[:, ix, 0]])
    for j in range(7):
        file = [z / "Q1.zarc", z / "Q2.arc"][j] if j < 2 else y / f"R{j}.arc"
        assert saved[:, j].sum() == file.stat().st_size
    assert raw.sum() == 1954383109
    cond = np.concatenate(
        [np.load(z / "q1suffix.npy")[:, :, None], oldtest[:, :, [0]], future[:, :, ix, 0]], 2
    )
    base = np.concatenate(
        [
            a["result"][:, :, 0, 0, None].astype("i8"),
            oldtest[:, :, [9]],
            future[:, :, [8, 7, 7, 7, 7, 7], 0],
        ],
        2,
    )
    lengths = np.array([len(x) for x in frames(h / "future")])
    assert np.all(full[:, :, 1] + full[:, :, 2] + full[:, :, 4] == raw[:, None])
    assert np.array_equal(saved[:, -1], saved[:, -2]) and np.array_equal(
        cond[:, :, -1], cond[:, :, -2]
    )
    return raw, saved, full, future, cond, base, lengths


def effects(s, g, kind, x):
    vals = x[:, :, 0].sum(0)
    _, one, variable, _, _, fixed_one, fixed_var, solo, _, plain = map(int, vals)
    return dict(
        split=s,
        source=g,
        stream=kind,
        n=len(x),
        fixed_one_B=fixed_one,
        fixed_auto_B=fixed_var,
        adaptive_one_B=one,
        adaptive_auto_B=variable,
        context_B=fixed_one - one,
        relations_B=one - variable,
        joint_B=fixed_one - variable,
        relations_fixed_B=fixed_one - fixed_var,
        context_variable_B=fixed_var - variable,
        interaction_B=one - variable - fixed_one + fixed_var,
        copy_B=plain - one,
        all_refs_B=solo - variable,
    )


def paired_ci(a, b, split, label):
    """Percentile interval for paired paper-level Pearson correlation."""
    rng = np.random.default_rng(20261225)
    out = []
    for _ in range(64):
        ix = rng.integers(len(a), size=(64, len(a)))
        x = a[ix].astype(float)
        y = b[ix].astype(float)
        x -= x.mean(1, keepdims=True)
        y -= y.mean(1, keepdims=True)
        denom = np.sqrt((x * x).sum(1) * (y * y).sum(1))
        good = denom > 0
        out.extend((x * y).sum(1)[good] / denom[good])
    low, high = np.quantile(out, [0.025, 0.975])
    return dict(
        split=split,
        measure="paired_pearson",
        contrast=label,
        n=len(a),
        mean=corr(a, b),
        low=float(low),
        high=float(high),
    )


def timing(y, dest):
    times = []
    logs = {}
    for name in ("prep", "retrieve", "gpu", "cohort", "selection", "history", "archive", "suffix"):
        lines = (y / (name + ".log")).read_text().splitlines()
        logs[name] = lines if name not in ("history", "archive", "suffix") else lines[-1]
        if name not in ("gpu", "cohort"):
            continue
        for tag, line in zip(("direct", "shared"), lines[-3:-1]):
            ns = line.split()
            a = list(map(float, ns[2:]))
            assert len(a) == 5
            times.append(
                dict(
                    scope=name,
                    mode=tag,
                    pairs=int(ns[1]),
                    cells=128 * int(ns[1]),
                    gpu_median_ms=float(np.median(a)),
                    **{f"ms{k+1}": x for k, x in enumerate(a)},
                )
            )
    write(dest, "performance.csv", times)
    (dest / "timing.json").write_text(json.dumps(logs, indent=2) + "\n")
    return times[-2:]


def report(h, z, y):
    rows = json.loads((h / "rows.json").read_bytes())
    group = np.array([r["g"] for r in rows])
    ok = np.array([not r["repeat"] for r in rows[P:]])
    assert np.bincount(group).tolist() == SIZE and ok.sum() == 23090
    model = np.load(y / "pred.npz")
    ranks = model["ranks"]
    chosen = model["chosen"]
    assert np.array_equal(np.fromfile(y / "choices", "i").reshape(chosen.shape), chosen)
    assert np.array_equal(ranks[:, :, 6], ranks[:, :, 7])
    old = np.fromfile(z / "candidates", "i").reshape(V, 3, 20)
    outcomes = [outcome(rows, group, model, ok, old, s) for s in range(3)]
    if "predict" in sys.argv:
        return
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    perf = timing(y, dest)
    raw, archive, full, future, suffix, base, lengths = load_bytes(h, z, y)
    gain = base - suffix
    k = (chosen >= 0).sum(-1)
    nref = np.concatenate([np.ones((V, 3, 2), int), k[:, :, [0, 1, 2, 3, 4, 4]]], 2)
    stats = []
    ab = []
    paired = []
    ci = []
    usage = []
    for s, label in enumerate(SPLITS):
        counts, hits, rec, rr, oracle, bits = outcomes[s]
        for g, src in enumerate(NAMES + ["전체"]):
            a = group == g if g < 5 else np.ones(len(group), bool)
            sub = a[P:] & ok
            test = sub & (counts > 0)
            if not s:
                ab.append(effects(label, src, "archive", full[a]))
            ab.append(effects(label, src, "suffix", future[sub, s]))
            for i, name in enumerate(MODELS):
                n = nref[sub, s, i]
                basic = int(base[sub, s, i].sum())
                used = int(suffix[sub, s, i].sum())
                compressed = int(archive[a, i].sum())
                size = int(raw[a].sum())
                x = gain[test, s, i]
                r = rec[test, i]
                stats.append(
                    dict(
                        split=label,
                        source=src,
                        model=name,
                        test=int(sub.sum()),
                        queries=int(test.sum()),
                        citations=int(counts[test].sum()),
                        hits=int(hits[test, i].sum()),
                        recall=float(r.mean()),
                        mrr10=float(rr[test, i].mean()),
                        ceiling=float(oracle[test, int(i >= 5)].mean()),
                        matched_ceiling=float(oracle[test, 2 if i >= 5 else 0].mean()),
                        top20_ceiling=float(oracle[test, 3 if i >= 5 else 0].mean()),
                        bits_per_cite=float(bits[test, int(i > 5)].mean()) if i >= 5 else None,
                        raw_B=None if s else size,
                        archive_B=None if s else compressed,
                        ratio=None if s else 1 - compressed / size,
                        suffix_raw_B=int(lengths[sub].sum()),
                        base_B=basic,
                        suffix_B=used,
                        K_gain_B=basic - used,
                        K_rate=1 - used / basic,
                        suffix_bpb=8 * used / float(lengths[sub].sum()),
                        mean_refs=float(n.mean()),
                        pearson=corr(x, r),
                        spearman=corr(rankdata(x), rankdata(r)),
                        rate_corr=corr(x / base[test, s, i], r),
                    )
                )
                if i >= 2:
                    j = min(i - 2, 4)
                    _, short, long, events, copied, seed = map(int, future[sub, s, j].sum(0))
                    usage.append(
                        dict(
                            split=label,
                            source=src,
                            model=name,
                            n=len(n),
                            zero=int(sum(n == 0)),
                            one=int(sum(n == 1)),
                            two=int(sum(n == 2)),
                            three_plus=int(sum(n >= 3)),
                            mean_refs=float(n.mean()),
                            max_refs=int(n.max()),
                            short_literals=short,
                            split_literals=long,
                            events=events,
                            copy_B=copied,
                            seed_copy_B=seed,
                        )
                    )
                    assert short + long + copied == int(lengths[sub].sum())
            for i, j in [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (6, 0), (6, 1)]:
                diff = suffix[test, s, j] - suffix[test, s, i]
                dr = rec[test, i] - rec[test, j]
                contrast = f"R{i}-R{j}"
                paired.append(
                    dict(
                        split=label,
                        source=src,
                        contrast=contrast,
                        n=len(diff),
                        pearson=corr(diff, dr),
                        spearman=corr(rankdata(diff), rankdata(dr)),
                        saved_B_per_doc=float(diff.mean()),
                        recall_pp=100 * float(dr.mean()),
                        both_improve=int(((diff > 0) & (dr > 0)).sum()),
                        shorter_worse=int(((diff > 0) & (dr < 0)).sum()),
                        longer_better=int(((diff < 0) & (dr > 0)).sum()),
                        both_worse=int(((diff < 0) & (dr < 0)).sum()),
                        either_tie=int(((diff == 0) | (dr == 0)).sum()),
                    )
                )
                if g == 5:
                    if i in (4, 6) and j in (3, 5):
                        ci.append(paired_ci(diff, dr, label, contrast))
                        ci.append(
                            bootstrap(
                                suffix[ok, s, j],
                                suffix[ok, s, i],
                                label,
                                "suffix_B_saved_per_paper",
                                contrast,
                            )
                        )
                    ci.append(
                        bootstrap(
                            100 * rec[test, i], 100 * rec[test, j], label, "recall_pp", contrast
                        )
                    )
        test = ok & (counts > 0)
        ci.append(bootstrap(bits[test, 0], bits[test, 1], label, "citation_bits_saved", "R6-R5"))
    for file, table in [
        ("metrics", stats),
        ("usage", usage),
        ("ablation", ab),
        ("paired", paired),
        ("intervals", ci),
    ]:
        write(dest, file + ".csv", table)
    build(h, z, dest, rows, P, stats, perf, ranks, gain, ab, nref, chosen, paired, suffix)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:4]))
