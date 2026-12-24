import unittest
import numpy as np
from codec import cdf, encode, decode
from evaluate import metric_test
from model import levels, prior, probs, local_geometry
from types import SimpleNamespace
from prepare import ID, MASK


class Tests(unittest.TestCase):
    def test_ranks(self):
        metric_test()

    def test_address(self):
        a = np.array([[1, 1], [1, 3], [5, 3], [0, 3]], "<u4")
        self.assertEqual(levels(a[:1], a, 1, 7).tolist(), [[1, 1, 1, 0]])
        self.assertEqual(levels(a[1:2], a, 1, 2).tolist(), [[1, 2, 1, 0]])
        self.assertEqual(levels(a[1:2], a, 0, 4).tolist(), [[0, 4, 3, 1]])

    def test_code(self):
        rng = np.random.default_rng(128)
        base = rng.random((50, 50))
        np.fill_diagonal(base, 0.0)
        for x in [None, rng.normal(size=(50, 3))]:
            dist = cdf(base, x)
            self.assertTrue((np.diff(dist) > 0).all())
            i, j = np.triu(rng.random((50, 50)) > 0.2, 1).nonzero()
            packed = encode(dist, i, j)
            np.testing.assert_array_equal(decode(dist, i, packed), j)
            with self.assertRaises(ValueError):
                decode(dist, i, packed + b"x")

    def test_null(self):
        degree = np.array([2, 1, 1])
        k = np.zeros((3, 3), dtype=int)
        np.testing.assert_allclose(prior(k, degree, np.array([4])), 1)

    def test_gradient_and_fisher(self):
        rng = np.random.default_rng(14)
        edges = np.triu(rng.random((11, 11)) > 0.45, 1)
        g = SimpleNamespace(edges=edges | edges.T)
        g.degree = g.edges.sum(1)
        x = rng.normal(size=(11, 3))
        base = (g.degree + 0.5) * rng.uniform(0.2, 5, (11, 11))
        np.fill_diagonal(base, 0)
        q = probs(base, x)
        for i in (0, 5, 10):
            grad, G = local_geometry(g, x, q, i)
            delta = np.zeros_like(x)
            v = delta[i] = rng.normal(size=3)
            h = 1.0e-5
            up, down = [probs(base, x + sign * h * delta) for sign in (1, -1)]
            slope = -np.log(up[g.edges] / down[g.edges]).sum() / (2 * h)
            np.testing.assert_allclose(slope, grad @ v, atol=1.0e-8)
            dp = (up - down) / (2 * h)
            fisher = (g.degree[:, None] * dp**2 / np.where(q > 0, q, 1)).sum()
            np.testing.assert_allclose(fisher, v @ G @ v, atol=1.0e-8)

    def test_references(self):
        t = "arXiv:1712.12345v2 https://arxiv.org/pdf/1412.0012.pdf 1912.12345"
        self.assertEqual(ID.findall(t), ["1712.12345", "1412.0012"])
        self.assertNotIn("12.", MASK.sub("", t))


if __name__ == "__main__":
    unittest.main()
