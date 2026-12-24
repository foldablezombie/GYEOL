"""Synthetic parity, unseen patterns, GPU packing and exact marginal reuse."""

from mine import np, sys, Path, sparse, Rules, rank, tables
from sharing import checked_features


def test(r):
    rng = np.random.default_rng(128)
    assert rank([(0, 1), (1, 2), (0, 2)]) == 2
    for n in range(2, 6):
        odd = np.array([bin(i).count("1") % 2 for i in range(2**n)])
        missing, err, cond, line = tables(1 - odd, n)
        assert line and all(np.array_equal(v, odd) for v in (missing, err, cond))
    missing, _, _, line = tables(np.array([0, 1, 1, 0, 1, 0, 0, 0]), 3)
    assert missing[0] and not missing[7] and not line
    Z = rng.integers(0, 2, (101, 2048), dtype="u1")
    Z[:-1, 2] = Z[:-1, 0] ^ Z[:-1, 1]
    Z[-1, 2] = 1 ^ Z[-1, 0] ^ Z[-1, 1]
    rows = [(0, 1), (0, 1, 2), (3, 4, 31, 32), (63, 64, 1538, 2000, 2047)]
    values, meta = checked_features(r, Z, np.arange(len(Z)) < 100, rows)
    assert (values[-1, 1, 1:] == 1).all() and not values[:-1, 1, 1:].any()
    model = Rules(sparse.csr_matrix(Z[:, :97]))
    for n in (1, 3, 13):
        q = np.arange(n)
        for distinct in (1, n):
            B = rng.random((distinct, len(Z)))
            B[:, ::7] = 0
            B[np.arange(distinct), np.arange(distinct) + 1] = 0
            B /= B.sum(1, keepdims=True)
            B = B[q % distinct]
            raw = []
            plain, _ = model.gpu(r, B, q, 1, capture=raw)
            shared, s = model.gpu(r, B, q, 1, share=True, capture=raw)
            assert s["groups"] == distinct and raw[0] == raw[1] and np.array_equal(plain, shared)
            np.testing.assert_allclose(shared, model.cpu(B, q), rtol=3e-5)
    print("PASS binary orders 2–5, parity, exceptions, distinct masks, padding, FP32 identity")


if __name__ == "__main__":
    test(Path(sys.argv[1]))
