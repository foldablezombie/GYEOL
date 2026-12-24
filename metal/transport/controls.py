"""CPU64 sanity checks with matched lengths and a cancelling path."""

import sys, json
from pathlib import Path
import numpy as np
from paths import A, B, reverse, Routes, Tree, reference, retract, SEEDS, save
from tune import load
from bench import checkpoint, cdf, encode, decode


def check(d):
    g, h, dim = load(d)
    tr = Tree(g, h)
    power = json.loads((d / "step.json").read_text())["power"]
    y = np.loadtxt(d / "test.tsv", int)
    q, idx, count = np.unique(y[:, 0], return_inverse=True, return_counts=True)
    idx = idx.ravel()
    mask = g.mask(q)
    paths = Routes(tr, q, mask)
    cancel = A + B + reverse(B) + reverse(A) + [0]
    records = []
    for seed in SEEDS:
        x = checkpoint(d, seed, h, dim)

        def tangent(name, control=None):
            s, v = reference(tr, x, q, mask, paths, name, power, grid=True, control=control)
            assert np.max(abs((s * v).sum(1))) < 1.0e-10
            if name != "G1":
                assert np.max(abs(np.linalg.norm(v, axis=1) - 1)) < 1.0e-10
            return s, v

        s, v = tangent("PT")
        _, w = tangent("G5", cancel)
        err = float(np.max(abs(v - w)))
        assert err < 1.0e-10
        _, w = tangent("G5")
        shift = np.linalg.norm(w - v, axis=1)
        _, w = tangent("G1")
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        p = retract(s, w, power)
        bits = -np.log2(p[idx, y[:, 1]])
        tail = encode(cdf(p), idx, y[:, 1])
        assert np.array_equal(decode(cdf(p), idx, tail), y[:, 1])
        pt = np.load(d / str(seed) / "PT.scores.npy")[:, 2]
        records.append(
            dict(
                seed=seed,
                identity_max_error=err,
                mean_loop_shift=shift.mean(),
                changed=int((shift > 1.0e-10).sum()),
                pt_over_unit_projection_bits=bits.mean() - np.average(pt, weights=count),
                pt_over_unit_projection_B=len(tail)
                - (d / str(seed) / "PT.gtc").stat().st_size
                + 5
                + json.loads((d / "benchmark.json").read_text())["side_B"],
            )
        )
    return records


if __name__ == "__main__":
    o = Path(sys.argv[1])
    save(
        o / "results/controls.json",
        {part: check(o / part) for part in ["random", "time", "strict/time"]},
    )
