import unittest
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from geometry import groups, transitions, Tree, Data
from measure import scores, cdf
from codec import encode, decode


class Tests(unittest.TestCase):
    def test_empty_prefix_backoff(self):
        # Third prefix has no citing paper. The fallback is the global degree null.
        path = [np.zeros(6, int), np.repeat(np.arange(3), 2)]
        p = transitions(path, np.array([[0, 2], [0, 3], [2, 1]]), np.ones(6))
        np.testing.assert_allclose(p[2], np.ones(3) / 3)
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertGreater(p[0, 1], p[1, 1])

    def test_mask_and_prior(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            np.array([[i // 3, 1] for i in range(9)], "<u4").tofile(root / "new.addr")
            g = Data(root / "random", np.array([[0, 3], [1, 4], [3, 2]]), np.ones(9, bool))
            tr = Tree(g, 1)
            q = np.array([0, 6])
            mask = g.mask(q)
            x = tr.expand(g.start(42, 3))
            p = tr.cpu(q, mask, x)
            self.assertTrue((p[mask] == 0).all())
            np.testing.assert_allclose(p.reshape(2, 3, 3).sum(2), tr.p[tr.label[q]])
            mask[:, 3:6] = True
            np.testing.assert_allclose(tr.cpu(q, mask, x).sum(1), 1)

    def test_prefix_order(self):
        a = np.array([[1, 1], [5, 2], [1, 2], [2, 1]], "<u4")
        self.assertEqual(len(set(groups(a, 1))), 2)
        self.assertEqual(len(set(groups(a, 2))), 4)

    def test_ties_and_code(self):
        t = np.full((2, 200), 0.005)
        np.testing.assert_allclose(scores(t[0], [3])[:3], [0.005, 0.05, 0.5])
        i = np.array([0, 0, 1, 1])
        j = np.array([0, 199, 66, 77])
        freq = cdf(t)
        np.testing.assert_array_equal(decode(freq, i, encode(freq, i, j)), j)


if __name__ == "__main__":
    unittest.main()
