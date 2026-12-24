"""Small independent dense reference including empty rows, held-out documents and padding."""

from family import sys, Path, np, sparse, tempfile, Features, order, descriptor, parse, SPECS, PARTS
from select_tensor import plan
from wire import write, restore
from types import SimpleNamespace


def test(root):
    n = 23
    g = SimpleNamespace(
        n=n, eligible=np.arange(n) < 19, addr=np.c_[np.arange(n), np.ones(n, int) * 3]
    )
    rng = np.random.default_rng(126)
    x = rng.integers(0, 9, (n, 8192), dtype=np.int32)
    x[rng.random(x.shape) < 0.97] = 0
    x[2] = 0
    q = np.array([0, 2, 4, 7, 10, 19, 21])
    B = rng.random((len(q), n)) * g.eligible
    B[np.arange(len(q)), q] = 0
    B /= B.sum(1, keepdims=True)
    probs = {"D-none": B}
    for key in PARTS[1:]:
        f = Features(sparse.csr_matrix(x), g, key)
        v, _ = f.gpu(root, B, q, 1)
        w = f.cpu(B, q)
        cnt = np.stack([np.bincount(f.pi, weights=row, minlength=f.d) for row in x])
        assert np.array_equal(cnt.sum(1), x.sum(1))
        positive = cnt > 0
        snml = np.ones_like(cnt)
        a = cnt[positive]
        snml[positive] = (a + 1) * (1 + 1 / a) ** a
        S = snml / snml.sum(1, keepdims=True)
        m = np.einsum("ij,jw->iw", B, S)
        # Fisher inner product and conditional prediction must coincide.
        dense = []
        for i, j in enumerate(q):
            residual = (S - m[i]) / np.sqrt(m[i])
            dense.append(B[i] * (1 + (residual * residual[j]).sum(1)))
        np.testing.assert_allclose(w, dense, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(v, dense, atol=2.0e-6, rtol=1.0e-4)
        probs["D-" + key] = w
    probs["E-full"] = probs["D-full"]
    for spec in SPECS:
        assert parse(descriptor(spec)) == spec
    assert set(map(order, SPECS)) == {1, 2, 3}
    for winner in ["D-none", "U-top128", "C3-assoc1024", "E-full"]:
        assert plan({k: float(k != winner) for k in SPECS})["auto"] == winner
    y = np.c_[q.repeat(2), np.tile([1, 3], len(q))]

    def receive(seed, key, sources):
        assert seed == 42 and np.array_equal(q, sources)
        return probs[key]

    with tempfile.TemporaryDirectory() as tmp:
        for specs in [["D-full"], ["D-none", "D-top128", "E-full"]]:
            file = Path(tmp) / "check.tns"
            write(file, 42, specs, [probs[k] for k in specs], y)
            assert np.array_equal(restore(file, receive), y)
    print("Dense Fisher, sparse CPU/Metal, selector and rANS checks passed")


if __name__ == "__main__":
    test(Path(sys.argv[1]))
