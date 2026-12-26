"""Audit v0.6 citation retrieval with geometry alone. See README.md for inputs."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

RESULTS = Path(__file__).resolve().parent / "results"
INPUT = RESULTS / "distance_inputs.npz"
P, N, K = 16902, 40000, 10


def unpack(text, dtype):
    return np.frombuffer(base64.b64decode(text, validate=True), dtype)


def read_local(src, rows):
    # Only the optional original-run check needs the Zstandard reader.
    from bundle import load

    _, q = load(src, 6)
    basis = np.fromfile(src / "basis", "u1").reshape(16, 256)
    weights = np.fromfile(src / "weights", "u1").reshape(N, 16)
    assert np.array_equal(weights.astype("i") @ basis, q)
    assert np.array_equal(q, np.fromfile(src / "metal.q", "<u4").reshape(N, 256))
    raw = np.fromfile(src / "view.hist", "<u4").reshape(N, 256)[rows]
    posterior = np.fromfile(src / "posterior", "<f4").reshape(N, 16)[rows]
    assert raw.max() <= 65535
    return dict(
        rows=rows.astype("<u2"),
        observed=raw.T.astype("<u2"),
        posterior=posterior,
        basis=basis,
        weights=weights,
    )


def probabilities(inputs):
    # Same integer CDF rounding as ANS in codec.cpp.
    weights, basis = inputs["weights"], inputs["basis"]
    assert weights.shape == (N, 16) and np.all(weights.sum(1) == 16)
    assert basis.shape == (16, 256)
    cdf = (weights.astype("i") @ basis).cumsum(1, dtype=np.int64)
    freq = 1 + np.diff(3840 * cdf // cdf[:, -1:], axis=1, prepend=0)
    assert np.all(freq > 0) and np.all(freq.sum(1) == 4096)
    return freq / 4096


def reconstruct(prob):
    # Refit without access to stored coordinates, citation edges or fields.
    x = np.sqrt(prob)
    ev, u = np.linalg.eigh(np.cov(x[:P].T))
    r = (x - x[:P].mean(0)) @ u[:, -3:][:, ::-1]
    r -= np.median(r, axis=0)
    r /= np.quantile(np.linalg.norm(r, axis=1), 0.90)
    packed = np.rint(r / (np.abs(r).max() / 32766)).astype("<i2")
    return packed, float(ev.sum() ** 2 / (ev @ ev))


def top10(x, kl=False):
    """First P rows are candidates. Subsequent rows are queries in test order."""
    candidates = x[:P]
    if kl:
        # Query entropy is constant across candidates.
        cost = -np.log2(candidates).T
    pred = []
    ties = 0
    for start in range(P, len(x), 192):
        u = x[start : start + 192]
        if kl:
            with np.errstate(all="ignore"):
                d = u @ cost
        else:
            d = cdist(u, candidates, metric="sqeuclidean")
        assert np.isfinite(d).all()
        cutoffs = np.partition(d, K - 1, axis=1)[:, K - 1]
        for row, cutoff in zip(d, cutoffs):
            ids = np.flatnonzero(row <= cutoff)
            ties += int(len(ids) > K)
            pred.append(ids[np.argsort(row[ids], kind="stable")[:K]])
    return np.array(pred), ties


def score(gold, name, pred, ties=None):
    assert pred.shape == (len(gold), K)
    assert np.all((pred >= 0) & (pred < P))
    assert np.all(np.diff(np.sort(pred.astype(int), axis=1), axis=1) > 0)
    hit = np.array([[j in g for j in row] for row, g in zip(pred, gold)])
    recall = hit.sum(1) / np.array(list(map(len, gold)))
    return dict(
        method=name,
        recall=float(recall.mean()),
        mrr=float((hit / np.arange(1, K + 1)).max(1).mean()),
        anyhit=float(hit.any(1).mean()),
        matched=int(hit.sum()),
        ties=ties,
    )


def run(args):
    text = (RESULTS / "web.js").read_text(encoding="utf-8").strip()
    assert text.startswith("const AASPACE=") and text.endswith(";")
    data = json.loads(text[len("const AASPACE=") : -1])
    ids = np.array([i for i, _ in data["tests"]])
    gold = [set(g) for _, g in data["tests"]]
    assert np.array_equal(ids, unpack(data["queries"], "<u2"))
    assert len(np.unique(ids)) == len(ids) == 4738 and P <= ids.min() <= ids.max() < N
    assert sum(map(len, gold)) == 9547 and all(
        g and min(g) >= 0 and max(g) < P for g in gold
    )
    rows = np.r_[np.arange(P), ids]
    if args.real:
        inputs = read_local(args.real, rows)
        if args.export:
            np.savez_compressed(args.export, **inputs)
    else:
        with np.load(INPUT, allow_pickle=False) as f:
            inputs = dict(f)
    assert np.array_equal(inputs["rows"], rows)
    prob = probabilities(inputs)
    rebuilt, dimension = reconstruct(prob)
    coords = {
        key: unpack(m["x"], "<i2").reshape(N, 3) for key, m in data["maps"].items()
    }
    ref = coords["coded"]
    exact = int(np.all(rebuilt == ref, axis=1).sum())
    # Eigenvectors may flip signs across LAPACK implementations.
    delta = np.minimum(
        np.abs(rebuilt.astype(int) - ref).max(0),
        np.abs(rebuilt.astype(int) + ref).max(0),
    )
    print(f"Exact coordinates {exact}/{N}, max error up to axis signs {delta.max()}")
    assert delta.max() <= 1, "unexpected PCA discrepancy"
    print(f"Effective dimension {dimension:.9f}, uniform Recall@10 {K/P:.9f}")

    scores = []
    for m, key in [("AA1", "AA1"), ("AA3", "AA2"), ("AA6", "AA6"), ("AA7", "AA6")]:
        # The viewer deduplicates identical lists for AA2/3 and AA6/7.
        rank = unpack(data["ranks"][key], "<u2").reshape(-1, K)
        if args.real:
            original = np.fromfile(args.real / (m + ".top"), "<i4").reshape(N - P, K)
            assert np.array_equal(rank, original[ids - P])
        scores.append(score(gold, m, rank))
    raw = inputs["observed"].T.astype(float)
    raw[raw.sum(1) == 0] = 1
    mix = np.einsum("ij,jk->ik", inputs["posterior"], inputs["basis"].astype(float))
    for name, vec in [("empirical", raw), ("continuous", mix), ("coded", prob[rows])]:
        x = np.sqrt(vec / vec.sum(1, keepdims=True))
        scores.append(score(gold, name + "-256", *top10(x)))
        # One global scale per map. Integer distances give the published order.
        scores.append(
            score(gold, name + "-3D", *top10(coords[name][rows].astype(float)))
        )
    scores.append(score(gold, "KL-coded", *top10(prob[rows], kl=True)))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(scores[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(scores)
    result = output.getvalue()
    print(result, end="")
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        expected = (RESULTS / "distance_audit.csv").read_text(encoding="utf-8")
        if result != expected:
            raise SystemExit(
                "Ranks or metrics differ. Check ties and numerical precision."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, help="original multi-aa1/real directory")
    parser.add_argument(
        "--export", type=Path, help="save compact numerical inputs (.npz)"
    )
    parser.add_argument(
        "--output", type=Path, help="write CSV instead of checking the published one"
    )
    args = parser.parse_args()
    if args.export and not args.real:
        parser.error("--export requires --real")
    run(args)
