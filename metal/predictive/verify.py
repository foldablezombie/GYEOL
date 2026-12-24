"""Decode again from disk without passing labels or the encoder's probabilities."""

from pathlib import Path
import numpy as np
import sys
from arms import Experiment, ARMS
from setup_data import SEEDS
import measure, storage
from train import folds
from geometry import Tree, Fit


def gradient_check(exp):
    g = exp.g
    tr = Tree(g, exp.h)
    fit = Fit(tr, 42, exp.dim)
    x = fit.pos[:, :3].astype(float)
    cost, (idx, direction) = fit.verify(x, True)
    # Numerically differentiate conditional log probabilities for three
    # nontrivial vertex blocks including their incoming role.
    for i in idx[::10]:
        blocks = []
        for s, lo, hi, n in fit.rows:
            j = fit.ids[lo:hi]
            j = j[j != s]
            if s == i or i in j:
                blocks.append((s, j, n))
        F = np.zeros((3, 3))
        grad = np.zeros(3)
        for s, j, n in blocks:

            def prob(d):
                r = x[s] - x[j] + (float(s == i) - (j == i).astype(float))[:, None] * d
                p = fit.pos[j, 3] / np.sqrt(1 + (r * r).sum(1))
                return p / p.sum()

            h = 1e-5
            dp = np.array([(np.log(prob(v)) - np.log(prob(-v))) / (2 * h) for v in h * np.eye(3)])
            F += n * np.einsum("ij,kj,j->ik", dp, dp, prob(0))
            grad -= dp[:, fit.edges[s, j] > 0].sum(1)
        v = np.linalg.solve(F + max(0.005 * np.trace(F), 1.0e-7) * np.eye(3), -grad)
        assert np.max(abs(v / max(1, np.linalg.norm(v)) - direction[idx == i][0])) < 0.0001


def run(root):
    for split in ("random", "time"):
        d = root / split
        exp = Experiment(d)
        gradient_check(exp)
        assert len(list(folds(d, exp.g.arcs, exp.g.eligible))) == 2
        expected = np.loadtxt(d / "test.tsv", int)
        count = 0
        for seed in SEEDS:
            for name in ARMS:
                dst = d / str(seed) / (name + ".pdc")
                assert np.array_equal(measure.restore(exp, dst), expected)
                count += 1
            for dst in (d / str(seed)).glob("*.dcg"):
                assert np.array_equal(storage.restore(dst.read_bytes()), exp.g.arcs)
                count += 1
        assert count == 69
        print(split, "verified", count, "streams", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
