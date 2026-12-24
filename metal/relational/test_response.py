import sys
from itertools import product
from motion import np, Path, kernel, combine, checked, posterior, collapse, MODES


def check(root):
    rng = np.random.default_rng(42)
    n = 311
    array = rng.uniform(0.01, 1, (4, 13, n))
    array[:, :, ::9] = 0
    array /= array.sum(2, keepdims=True)
    weights = rng.dirichlet(np.ones(4), size=13)
    for w in [weights, None]:
        p = combine(array, w)
        y, stat = kernel(root, array, w)
        checked(y, p, stat)
    # One-event Fisher contraction equals posterior prediction for fixed experts.
    prior = weights[0]
    e = array[:, 0, 1]
    for f in array[:, 1, 1:8].T:
        post = prior * e / (prior @ e)
        phi = lambda v: np.sqrt(prior) * (v / (prior @ v) - 1)
        assert abs(post @ f - (prior @ f) * (1 + phi(e) @ phi(f))) < 1e-13
    # Integrate both possible tree cuts on two leaves independently.
    addr = np.array([[0, 1], [1, 1]])
    src = np.array([0, 0, 1, 0, 1])
    obs = rng.random((5, 4))
    glob, local, _ = posterior(addr, src, obs)
    mass = np.zeros((2, 4))
    for i, j in product(range(4), repeat=2):
        prior = 1 / 32 + (i == j) / 8
        lik = obs[np.arange(5), np.array([i, j])[src]].prod()
        mass[0, i] += prior * lik
        mass[1, j] += prior * lik
    np.testing.assert_allclose(local, mass / mass.sum(1, keepdims=True))
    assert len(set(MODES)) == 15
    for mode in MODES:
        z = collapse(weights, mode)
        np.testing.assert_allclose(z, collapse(z, mode))
    print("PASS Metal contraction, Fisher response, exact tree mixture, rank projection")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
