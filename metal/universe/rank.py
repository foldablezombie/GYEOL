"""Freeze all choices before opening suffixes, field labels or references."""

from input import *
from scipy.spatial import cKDTree

tags = [
    "U0",
    "U1",
    "U2",
    "U3",
    "U4",
    "U5",
    "U6",
    "U7",
    "Law",
    "O2",
    "mera2",
    "Pool",
    "T7four",
]


def mera():
    return (
        np.fromfile(u / "coords_3d.bin", "<i2", offset=12)
        .reshape(n, 6)[:, :3]
        .astype("d")
    )


def score(name):
    return np.fromfile(u / (name + ".score"), "f").reshape(n, 32)


def freeze():
    t7 = json.loads((a / "arms.json").read_bytes())
    dims = (v, 3, len(t7))
    rank = np.empty((v, len(tags), 10), "i")
    rank[:, 0] = np.memmap(a / "rank", "i", "r", shape=dims + (10,))[
        :, 0, list(t7).index("T7")
    ]
    for k in range(1, 9):
        sc = score(tags[k])[p:]
        assert np.isfinite(sc).all() and sc.min() >= 0 and sc.max() <= 1.0001
        rank[:, k] = np.take_along_axis(
            ids[p:], np.argsort(-sc, axis=1, kind="stable")[:, :10], axis=1
        )
    assert np.array_equal(score("U6"), score("U7"))
    rank[:, 9] = np.load(d / "multi-p1/mix/top.npy")[:, 0]
    x = mera()
    rank[:, 10] = cKDTree(x[:p]).query(x[p:], k=10)[1]
    rank[:, 11] = ids[p:, :10]
    rank[:, 12] = rank[:, 0]
    assert np.all((rank >= 0) & (rank < p)) and np.all(
        np.diff(np.sort(rank, axis=2), axis=2) > 0
    )
    refs = np.full((v, len(tags), 32), -1, "i")
    refs[:, :, :4] = rank[:, :, :4]
    refs[:, 0] = np.memmap(a / "ids", "i", "r", shape=dims + (32,))[
        :, 0, list(t7).index("T7")
    ]
    refs.tofile(u / "plan")
    np.save(u / "rank.npy", rank)
    print(
        "matched U6/U7, changed from U1", np.mean(np.any(rank[:, 7] != rank[:, 1], 1))
    )


if __name__ == "__main__":
    freeze()
