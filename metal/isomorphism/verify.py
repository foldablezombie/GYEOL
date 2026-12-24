"""Independent float64 reference for the GPU output, recomputed from text."""

from pathlib import Path
from collections import Counter
import csv, json, sys
import numpy as np
import features as ft
from grammar import induce
from analyze import quantiles, directions


def tensor(hist):
    levels = []
    for size in [1, 2, 4, 8]:
        a = np.add.reduceat(hist, np.arange(0, len(hist), size), axis=0).astype(float)
        p = a / np.maximum(a.sum(axis=1, keepdims=True), 1)
        levels.append(np.diag(p.mean(axis=0)) - np.einsum("ij,ik->jk", p, p) / len(p))
    g = np.ravel(levels)
    return g / max(np.linalg.norm(g), 1e-10)


def dice(a, b):
    return 2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values()))


def predict(target, donor, held):
    v = int(np.sqrt(len(target)))
    t, d, h = (x.reshape(v, v).astype(float) for x in [target, donor, held])
    u = (t.sum(axis=0) + 0.5) / (t.sum() + v * 0.5)

    def model(counts, prior):
        return (counts + 16 * prior) / (counts.sum(axis=1, keepdims=True) + 16)

    p0 = model(t, u)
    p1 = model(t, model(d, u))
    return [h.sum(), -np.sum(h * np.log2(p0)), np.sum(h * np.log2(p1 / p0))]


def test():
    def keys(s):
        return list(ft.fragments([t for t, k in next(ft.formulas("$" + s + "$"))]))

    assert keys("x+y=x") == keys("a+b=a") != keys("a+b=b")
    assert keys("x+y=x") != keys("x-y=x")
    assert keys(r"\alpha+\beta=\alpha") == keys("a+b=a")
    a = induce("one two three " * 18, True)
    assert a == induce("cat dog bird " * 18, True) and a[0] and a[2] < a[1]
    p = "$x+y=x$ some prose " * 10
    u, v = (ft.arrays(p, h, "id")[0] for h in ["xxx $b$", "yyyyyy $c+d$"])
    assert all(np.array_equal(u[k], v[k]) for k in [0, 1, 2, 3, 4, 5, 7])
    assert (
        ft.novel([("word", "next")] * 10 + [("next", "absent")] * 10, str.split)[0]
        == [1] + [1] * 10
    )
    assert dice(Counter([1, 1, 2]), Counter([1, 2])) == 0.8
    assert np.allclose(quantiles(np.zeros((1, 10))), 0.1)
    assert np.allclose(quantiles(np.arange(10)[None, :])[0, :, 4], [0] * 8 + [0.5, 0.5])
    mixed = quantiles(np.array([[0, 0, 0, 0, 0, 1, 2, 3, 4, 5]]))
    assert np.allclose(mixed[0, 0], [0.2, 0.2, 0.1, 0, 0])
    matrix = np.arange(100).reshape(1, 10, 10)
    ordered = directions(matrix, 100 + matrix)
    assert ordered[0, 0, 3, 8] == 38 and ordered[0, 1, 8, 3] == 138
    assert np.array_equal(ft.counts([1], 2), np.zeros(4))


def run(folder, blocks):
    test()
    with (folder / "manifest.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    scores = np.loadtxt(folder / "scores.tsv")
    errors = []
    for b in blocks:
        sizes = np.loadtxt(folder / f"sizes-{b}.tsv", dtype=int)
        documents = []
        data = []
        features = []
        g = []
        for r in rows[20 * b : 20 * b + 20]:
            p, h = ft.text(dict(r, folder=folder))
            documents.append((p.encode(), h.encode()))
            x, _, _ = ft.arrays(p, h, r["arxiv_id"])
            data.append(x)
            features.append([Counter(t) for t in x[:4]])
            g.append(tensor(x[4]))
        for i in range(10):
            for j in range(10, 20):
                for donor, target in [(i, j), (j, i)]:
                    pre, post = documents[donor]
                    head, tail = documents[target]
                    assert (
                        ft.compress(pre + post, [head + tail])[0] == sizes[donor, 10 + target % 10]
                    )
                    assert ft.compress(pre, [tail])[0] == sizes[donor, 20 + target % 10]
                expected = [dice(a, c) for a, c in zip(features[i], features[j])] + [g[i] @ g[j]]
                for k in [5, 7]:
                    for t, d in [(i, j), (j, i)]:
                        expected += predict(data[t][k], data[d][k], data[t][k + 1])
                actual = scores[b * 100 + i * 10 + j - 10, 2:]
                errors.append(np.abs(actual - expected))
    err = np.array(errors)
    result = dict(
        blocks=blocks,
        pairs=len(err),
        max_similarity_error=err[:, :5].max(),
        max_count_error=err[:, 5::3].max(),
        max_loss_error_bits=err[:, 6::3].max(),
        max_gain_error_bits=err[:, 7::3].max(),
    )
    print(json.dumps(result, indent=2))
    assert np.all(np.isfinite(err)) and result["max_similarity_error"] < 0.00005
    assert (
        result["max_count_error"] == 0
        and max(result["max_loss_error_bits"], result["max_gain_error_bits"]) < 0.2
    )
    (folder / "validation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), list(map(int, sys.argv[2:] or [0])))
