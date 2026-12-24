"""Edge cases for tree pruning, sharing, normalization and prequential updates."""

import sys
from pathlib import Path
import numpy as np
from experiment import metal, schedule
from state import Memory, predict


def brute_force(mem):
    # Verify the dynamic program against every possible binary prefix tree.
    for i, d in enumerate(mem.orders):
        m = 2**d

        def alternatives(prefix, step):
            if step < m:
                for left in alternatives(prefix, 2 * step):
                    for right in alternatives(prefix + step, 2 * step):
                        yield left + right
            yield [prefix + step]

        def cost(nodes):
            bits = len(nodes) - 1 + sum(node < m for node in nodes)
            for node in nodes:
                size = 2 ** (int(node).bit_length() - 1)
                counts = mem.count[i, node - size : m : size, :m].sum(0)
                # Sequential predictive code for an arbitrary fixed order.
                prior = 0.5 * m / size
                bits += np.log2(prior * m + np.arange(counts.sum())).sum()
                bits -= sum(np.log2(prior + np.arange(c)).sum() for c in counts)
            return bits

        used = np.unique(mem.partition()[i, :m])
        best = min(map(cost, alternatives(0, 1)))
        np.testing.assert_allclose(cost(used), best, rtol=1e-12)


def check(path):
    rng = np.random.default_rng(10)
    Z = rng.integers(0, 2, (347, 6), dtype="u1")
    rows = [(1, 2), (1, 2, 3), (3, 2, 1, 0)]
    edges = rng.integers(len(Z), size=(550, 2))
    init = lambda: Memory(Z, rows, edges)
    brute_force(init())
    q = np.arange(9)
    month = np.array([2, 1, 1, 3, 3, 1, 2, 2, 3])
    x = rng.random((9, len(Z)))
    x[:, ::6] = 0
    x /= x.sum(1, keepdims=True)

    def tables(label, change):
        def reveal(src, events, pack):
            return q[events] + (change if month[src[0]] == 2 else 0)

        return schedule(init(), q, month, q, label, reveal)[0]

    for label in ("L3", "L4", "L5", "L6"):
        pack = tables(label, 0)
        p = predict(x, *pack)
        a, _ = metal(path, x, pack, False)
        b, _ = metal(path, x, pack, True)
        assert a.tobytes() == b.tobytes()
        np.testing.assert_allclose(p, b, atol=1e-8, rtol=2e-6)
        np.testing.assert_array_equal(p[month <= 2], predict(x, *tables(label, 6))[month <= 2])
    Z[:] = 0
    Z[1::2, 1] = 1
    mem = Memory(Z, rows, np.array([[0, 0], [1, 1]] * 300))
    assert mem.table(mem.partition())[2]["leaves"] > 3
    print("PASS prefix causality, exact sharing, exhaustive MDL, probability and masks")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
