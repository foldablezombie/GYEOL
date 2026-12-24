"""Small checkpoint with warm and cold sources, no test labels or raw text."""

from pathlib import Path
import sys, tempfile
import numpy as np
from paths import Data, Tree, Routes, names, reference, device, parse, program, reverse, A, B


def check(exe, root):
    d = root / "train"
    d.mkdir()
    n = 41
    ids = np.arange(n)
    np.c_[ids % 4, ids * 0 + 1].astype("<u4").tofile(root / "new.addr")
    arcs = np.array(
        [[0, 1], [2, 1], [2, 3], [3, 4], [4, 1], [5, 1], [5, 6], [6, 3], [7, 0], [7, 5]]
    )
    g = Data(d, arcs, ids < n - 1)
    tr = Tree(g, 1)
    q = np.array([0, 1, 7, 30, 40])
    mask = g.mask(q)
    paths = Routes(tr, q, mask)
    assert paths.used[0] and not any(paths.used[-2:])
    for row, (r, _, _, _) in enumerate(paths.record):
        assert paths.emp[row] == [j for i, j in arcs if i == r and not mask[row, j]]
    x = np.random.default_rng(42).normal(size=(n, 3))
    assert reverse(reverse(A)) == A and reverse(reverse(B)) == B
    for name in names:
        blob = program(name, 3)
        assert parse(name, blob) == (0 if name == "G0" else 3)
        try:
            parse(name, blob + b"!")
        except ValueError:
            pass
        else:
            raise AssertionError("accepted malformed program")
        p = reference(tr, x, q, mask, paths, name, 3)
        assert np.allclose(p.sum(1), 1) and np.all(p[~mask] > 0) and not p[mask].any()
        gpu, _ = device(exe, root, tr, x, q, mask, paths, name, 3)
        np.testing.assert_allclose(p, gpu, atol=1.0e-6, rtol=1.0e-5)
    print("All transport programs passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        check(Path(sys.argv[1]) / "bin/transport", Path(root))
