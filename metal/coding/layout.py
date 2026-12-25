"""Display-only projection. One transition space for all ten models."""

from pathlib import Path
import sys
import numpy as np
from data_n import frames
from baselines import P


def layout(z):
    rng = np.random.default_rng(20261225)
    bucket = rng.integers(256, size=65536)
    sign = rng.choice([-1.0, 1.0], size=65536)
    # Sum the common pseudocount term once per context.
    offsets = np.zeros((256, 256))
    np.add.at(offsets, (np.arange(65536) // 256, bucket), sign)
    baseline = []
    proj = []
    for x in frames(z / "samples"):
        b = np.frombuffer(b"\0" + x, "u1").astype("i")
        counts = np.bincount(256 * b[:-1] + b[1:], minlength=65536)
        idx = counts.nonzero()[0]
        row = np.bincount(b[:-1], minlength=256)
        den = np.sqrt(row / (len(x) * (16.0 * row + 256)))
        baseline.append(den)
        weights = sign[idx] * den[idx // 256] * (np.sqrt(16 * counts[idx] + 1) - 1)
        proj.append(np.bincount(bucket[idx], weights, minlength=256))
    a = np.array(proj) + np.array(baseline) @ offsets
    a -= a[:P].mean(axis=0)
    _, v = np.linalg.eigh(a[:P].T @ a[:P])
    axes = v[:, -1:-4:-1]
    axes *= np.sign(axes[np.abs(axes).argmax(axis=0), np.arange(3)])
    points = a @ axes
    points = np.arcsinh(points / np.median(abs(points[:P]), axis=0))
    points /= np.quantile(abs(points[:P]), 0.995, axis=0)
    np.save(z / "points.npy", np.rint(points * 10000).astype("i"))


if __name__ == "__main__":
    layout(Path(sys.argv[1]))
