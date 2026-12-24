"""Small analytic tests, including an intervention on labels after the forecast."""

import sys
from pathlib import Path
import numpy as np
from selection import pair, joint, switches
from dynamics import metal, rollout, solve
from law_m import Memory, Blocks


def check(out):
    r = np.array([[0.5, 2, 2, 1], [0.25, 3, 0.4, 1]])
    X = np.c_[np.ones_like(r), r]
    np.testing.assert_allclose(4 * pair(X, True)[4:], [0, 1, 1 / 3, 0], atol=1e-12)
    np.testing.assert_allclose(4 * pair(X, False)[4:], [0, 1, 0, 0])
    simple = np.array([[1.0, 2.0], [1.0, 0.4]])
    np.testing.assert_allclose(joint(simple)[0], [2 / 3, 1 / 3])
    old = np.array([0.5, 0.5, 0])
    new = np.array([0, 0.6, 0.4])
    controls = list(switches(old, new))
    np.testing.assert_allclose(controls[0], old)
    np.testing.assert_allclose(controls[7], new)
    rng = np.random.default_rng(777)
    z = rng.integers(0, 2, size=(319, 6), dtype="u1")
    arcs = rng.integers(0, len(z), size=(250, 2))
    comb = [(0, 1), (1, 2, 3), (0, 1, 2, 4), (0, 1)]
    init = lambda: Memory(z, comb, arcs)
    q = np.arange(10)
    month = np.array([1, 2, 2, 3, 3, 1, 2, 2, 3, 1])
    base = rng.random((len(q), len(z)))
    base[:, ::7] = 0
    base /= base.sum(1, keepdims=True)
    block = Blocks(init(), q, base)
    first = np.arange(1, 11) * 7 - 1
    hist = block.events(q, first)
    for i in range(8):
        p = block.predict(np.eye(8)[i])
        np.testing.assert_allclose(p[q, first] / base[q, first], hist[:, i])
    assert solve(hist, block)[2] >= 2

    def run(label, shift):
        def observe(ev, prob, idx):
            return first[ev] - (shift if month[ev[0]] == 2 else 0)

        return rollout(init(), hist, q, month, q, base, label, observe, True)

    for label in ("M3", "M4", "M5", "M6", "M7"):
        p, pack, _ = run(label, 0)
        np.testing.assert_array_equal(p[month <= 2], run(label, 1)[0][month <= 2])
        a, _ = metal(out, base, pack, False)
        b, _ = metal(out, base, pack, True)
        assert a.tobytes() == b.tobytes()
        np.testing.assert_allclose(p, b, atol=1e-8, rtol=3e-6)
    print(
        "PASS arithmetic/geometric/harmonic gates, joint optimum, factorial controls, masks, merging, causality and Metal parity"
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
