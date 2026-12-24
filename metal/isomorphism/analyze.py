"""Target-wise trends, two-way fixed effects and disjoint-block bootstrap."""

from pathlib import Path
import sys, csv, shutil, json
import numpy as np


def pack(folder, dest):
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / "manifest.tsv", dest / "manifest.tsv")
    shutil.copyfile(folder / "validation.json", dest / "validation.json")
    scores = np.loadtxt(folder / "scores.tsv")
    assert len(scores) % 100 == 0 and scores.shape[1] == 19
    n = len(scores) // 100
    assert np.all(scores[:, 0] == np.arange(len(scores)) // 100)
    assert np.all(scores[:, 1] == np.arange(len(scores)) % 100)
    sizes = np.array([np.loadtxt(folder / ("sizes-%d.tsv" % i), dtype=np.int32) for i in range(n)])
    assert sizes.shape == (n, 20, 52)
    np.savez_compressed(
        dest / "measurements.npz", sizes=sizes, scores=scores[:, 2:].reshape(n, 10, 10, 17)
    )


def directions(ab, ba):
    # [block, target side, target ordinal, donor ordinal]
    return np.stack([ab, ba.swapaxes(1, 2)], axis=1)


def symmetric(z):
    return directions(z, z)


def divide(x, n):
    return x / np.maximum(n, 1)


def quantiles(scores):
    # Each candidate occupies one rank. Split ties evenly over all ranks they span.
    left = (scores[..., None, :] < scores[..., :, None]).sum(axis=-1)
    right = 10 - (scores[..., None, :] > scores[..., :, None]).sum(axis=-1)
    cut = np.arange(0, 11, 2)
    return np.diff(np.clip(cut - left[..., None], 0, (right - left)[..., None]), axis=-1) / (
        2 * (right - left)[..., None]
    )


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def resample(weights, x):
    return np.einsum("nb,b...->n...", weights, x)


def trends(w, y, valid, weights):
    values = (y[..., None] * w).sum(axis=3)
    z = (values * valid[..., None]).sum(axis=(1, 2))
    n = valid.sum(axis=(1, 2))
    if not n.sum():
        return None
    means = z.sum(axis=0) / n.sum()
    draws = resample(weights, np.stack([n, z[:, 0], z[:, -1]], axis=-1))
    draws = draws[draws[:, 0] > 0]
    return dict(
        targets=int(n.sum()),
        quintiles=means.tolist(),
        delta=float(means[-1] - means[0]),
        ci=interval((draws[:, 2] - draws[:, 1]) / draws[:, 0]),
        top_ci=interval(draws[:, 2] / draws[:, 0]),
        increasing=bool(np.all(np.diff(means) > 0)),
    )


def residual_effect(x, y, valid, weights):
    # Remove both target and donor main effects in each block and direction.
    # Availability depends on target alone, preserving rectangular submatrices.
    a = np.stack([*x, y], axis=-1)
    a -= a.mean(axis=3, keepdims=True)
    a *= valid[..., None, None]
    a -= (
        a.sum(axis=2, keepdims=True)
        / np.maximum(valid.sum(axis=2, keepdims=True), 1)[..., None, None]
    )
    a *= valid[..., None, None]
    cp = np.einsum("bijkm,bijkn->bmn", a, a)

    def solve(mat):
        cov = mat[..., :-1, :-1]
        rhs = mat[..., :-1, -1:]
        return np.einsum("...ij,...jk->...ik", np.linalg.pinv(cov), rhs)[..., 0, 0]

    # Scale predictor by one pooled within-matrix SD before adjustment.
    scale = np.sqrt(cp[:, 0, 0].sum() / (valid.sum() * 10))
    beta = solve(cp.sum(axis=0)) * scale
    draws = solve(resample(weights, cp)) * scale
    return dict(effect=float(beta), ci=interval(draws), within_sd=float(scale))


def analyze(dest):
    with (dest / "manifest.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    data = np.load(dest / "measurements.npz", allow_pickle=False)
    a = data["sizes"].astype(float)
    s = data["scores"]
    n = len(s)
    assert np.isfinite(s).all() and a.shape == (n, 20, 52)
    assert (
        len(set(r["arxiv_id"] for r in rows))
        == len(set(r["body_sha256"] for r in rows))
        == n * 20
        == len(rows)
    )
    categories = np.array([r["category"] for r in rows]).reshape(n, 20)
    assert np.all(categories == categories[:, :1])
    math = np.char.startswith(categories[:, 0], "math.")
    yr = np.array([2000 + int(r["arxiv_id"][:2]) for r in rows]).reshape(n, 20)

    def diff(z):
        return symmetric(abs(z[:, :10, None] - z[:, None, 10:]))

    year = diff(yr)
    length = diff(np.log(a[:, :, 1]))
    density = diff(np.log((1 + a[:, :, 3]) / a[:, :, 1]))
    d, shuf, lex, gram, k = [symmetric(s[..., j]) for j in range(5)]
    sims = {
        "formula": d * k,
        "shuffled": shuf * k,
        "prose": lex,
        "grammar": gram * k,
        "motifs_only": d,
        "tensor_only": k,
    }
    solo = a[:, :10, None, 2] + a[:, None, 10:, 2]
    conditional = a[:, :10, 10:20] + a[:, 10:, 10:20].swapaxes(1, 2)
    full = symmetric(100 * (1 - conditional / solo))
    hidden = 100 * (
        1
        - directions(a[:, 10:, 20:30].swapaxes(1, 2), a[:, :10, 20:30])
        / a[:, :, 9].reshape(n, 2, 10, 1)
    )
    holdout = {}
    for label, off in [("byte", 5), ("symbol", 11)]:
        count, base, gain = [directions(s[..., off + j], s[..., off + 3 + j]) for j in range(3)]
        assert np.all(count == count[..., :1])
        if label == "symbol":
            assert np.all(count[..., 0] == a[:, :, 5].reshape(n, 2, 10))
        else:
            assert np.all(count[..., 0] == (a[:, :, 0] - a[:, :, 1] - 1).reshape(n, 2, 10))
        holdout[label] = (count, base, gain)
    by, sy = holdout.values()
    allrows = np.ones((n, 2, 10), dtype=bool)
    sufficient = sy[0][..., 0] >= 100

    def precision(idx):
        # Unlike conditional lengths, novel type hits are target-major.
        return 10 * a[:, :, idx + 1 : idx + 11].reshape(n, 2, 10, 10)

    outcomes = {
        "full_pct": (full, allrows),
        "hidden_pct": (hidden, allrows),
        "byte_bits": (divide(by[2], by[0]), allrows),
        "symbol_bits": (divide(sy[2], sy[0]), sufficient),
        "new_formula_pct": (precision(30), allrows),
        "new_word_pct": (precision(41), allrows),
        "symbol_all": (divide(sy[2], sy[0]), sy[0][..., 0] > 0),
        "net_byte_bits": (divide(by[2] - 16, by[0]), allrows),
        "net_symbol_bits": (divide(sy[2] - 16, sy[0]), sufficient),
    }
    report = dict(
        papers=len(rows),
        pairs=n * 100,
        math=int(20 * math.sum()),
        physics=int(20 * (~math).sum()),
        years=[int(yr.min()), int(yr.max())],
        categories=len(set(categories.flat)),
        bytes=int(a[:, :, 0].sum()),
        solo=int(a[:, :, 2].sum()),
        prefix_fraction=float(a[:, :, 1].sum() / a[:, :, 0].sum()),
        grammar_id_savings=float(1 - a[:, :, 7].sum() / a[:, :, 6].sum()),
        new_formula_targets=int((a[:, :, 30] > 0).sum()),
        new_word_targets=int((a[:, :, 41] > 0).sum()),
        no_motifs=int((a[:, :, 3] == 0).sum()),
        no_hidden_math=int((sy[0][..., 0] == 0).sum()),
        zero_overlap=float((d == 0).mean()),
        mean_fisher=float(k.mean()),
        full_positive=float((full > 0).mean()),
        hidden_positive=float((hidden > 0).mean()),
        median_year_gap=float(np.median(year)),
        median_length_ratio=float(np.exp(np.median(length))),
        bootstraps=3000,
        seed=7301,
    )
    for name, (c, b, g) in holdout.items():
        valid = allrows if name == "byte" else sufficient
        report[name + "_base_loss"] = float(divide(b, c)[valid].mean())
        report[name + "_transitions"] = int(c[..., 0][valid].sum())
    rng = np.random.default_rng(7301)
    weights = rng.multinomial(n, [1 / n] * n, size=3000)
    # Post hoc sensitivity. Drop both endpoints of the most lexically similar
    # 1% of pairs as targets, keeping all ten candidates for every retained row.
    report["prose_p99"] = float(np.quantile(lex[:, 0], .99))
    ordinary = lex.max(axis=-1) < report["prose_p99"]
    result = {}
    for label, score in sims.items():
        w = quantiles(score)
        assert np.allclose(w.sum(axis=3), 1) and np.allclose(w.sum(axis=-1), 0.5)
        row = {"score": trends(w, score, allrows, weights)}
        for name, (y, v) in outcomes.items():
            row[name] = trends(w, y, v, weights)
            if label in ["formula", "grammar"] and name in list(outcomes)[:6]:
                for part, mask in [("math", math), ("physics", ~math)]:
                    row[name + "_" + part] = trends(w, y, v & mask[:, None, None], weights)
                row[name + "_trimmed"] = trends(w, y, v & ordinary, weights)
                row[name + "_adjusted"] = residual_effect(
                    [score, lex, shuf * k, year, length, density], y, v, weights
                )
        result[label] = row
    # Bootstrap paired differences of the high-low contrast across scoring rules.
    differences = {}
    w = quantiles(sims["formula"])
    for comparator in ["shuffled", "prose", "motifs_only", "grammar"]:
        other = quantiles(sims[comparator])
        diff_weights = w - other
        differences[comparator] = {}
        for name in list(outcomes)[:6]:
            y, v = outcomes[name]
            contrast = trends(diff_weights, y, v, weights)
            differences[comparator][name] = {k: contrast[k] for k in ["delta", "ci"]}
    report["formula_minus_control"] = differences
    report["results"] = result
    (dest / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({key: v for key, v in report.items() if key not in ["results", "formula_minus_control"]})
    for label, row in result.items():
        print(label, *(name + " %.6g" % row[name]["delta"] for name in list(outcomes)[:4]))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        pack(Path(sys.argv[1]), Path(sys.argv[2]))
    analyze(Path(sys.argv[-1]))
