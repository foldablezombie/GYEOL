"""Finite predictive tensor family. No test labels in this module."""

import json, time, sys, subprocess, tempfile
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import sparse

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "transport"))
from paths import Tree, SEEDS, save, groups, fit
from tune import load
from bench import checkpoint
from train import folds

PRIORS = ["U", "D", "C2", "C3", "C4", "E"]
PARTS = ["none", "top128", "assoc128", "top1024", "assoc1024", "full"]
SPECS = [a + "-" + b for a in PRIORS for b in PARTS]


def order(spec):
    a, b = spec.split("-")
    return 1 + int(a not in ("U", "D")) + int(b != "none")


def descriptor(spec):
    # Shared prior bank and partition generators. Include the order as a check.
    a, b = spec.split("-")
    return bytes((order(spec), PRIORS.index(a), PARTS.index(b)))


def parse(raw):
    r, a, b = raw
    spec = PRIORS[a] + "-" + PARTS[b]
    if order(spec) != r:
        raise ValueError("inconsistent order")
    return spec


def counts(o, part):
    if part == "strict/time":
        return read_counts(o, np.load(o / part / "eligible.npy"))
    return sparse.load_npz(o / "corpus/counts.npz").tocsr()


def read_counts(path, ok):
    # Identical to the frozen 8192-rule vocabulary in prepare_runs.past_tree.
    df = Counter()
    with (path / "corpus/rules.jsonl").open() as f:
        for past, line in zip(ok, f):
            if past:
                df.update(json.loads(line).keys())
    vocab = {w: j for j, (w, n) in enumerate(df.most_common(8192)) if n >= 5}
    ptr, idx, v = [0], [], []
    with (path / "corpus/rules.jsonl").open() as f:
        for line in f:
            for w, n in json.loads(line).items():
                if w in vocab:
                    idx.append(vocab[w])
                    v.append(n)
            ptr.append(len(v))
    X = sparse.csr_matrix((np.asarray(v, np.int32), idx, ptr), shape=(len(ok), len(vocab)))
    X.sort_indices()
    assert (X[ok] != sparse.load_npz(path / "strict/corpus/counts.npz")).nnz == 0
    return X


def split_law(X):
    # SNML one-step predictive for a categorical draw. f(0)=1.
    # Keep f(n)-1 sparse. The dense matrix is (1+excess)/row_normalizer.
    Z = X.astype(float)
    n = Z.data
    Z.data = (n + 1) * np.exp(n * np.log1p(1 / n)) - 1
    normal = np.asarray(Z.sum(1)).ravel() + Z.shape[1]
    return Z, normal


def predict(P, W, query_text):
    # P=q by m baseline. W is the text law for each of the m eligible targets.
    Z, norm = W
    scale = P / norm
    marginal = (Z.T @ scale.T).T + scale.sum(1, keepdims=True)
    assert np.allclose(marginal.sum(1), 1)
    ratio = query_text / marginal
    new = scale * ((Z @ ratio.T).T + ratio.sum(1, keepdims=True))
    assert np.allclose(new.sum(1), 1, rtol=0, atol=1e-11) and np.array_equal(new > 0, P > 0)
    return new / new.sum(1, keepdims=True)


def partition(X, g, key):
    m = X.shape[1]
    if key == "full":
        return np.arange(m)
    # Column order is decreasing document frequency in the frozen vocabulary.
    d = int(key[3:] if key.startswith("top") else key[5:])
    if key.startswith("top"):
        return np.minimum(np.arange(m), d - 1)
    # Preserve the most frequent half. Sort remaining rules by the address
    # branch where they occur most, with stable DF ties, then cut equal blocks.
    k = d // 2
    label = groups(g.addr, 3)
    active = np.flatnonzero(g.eligible)
    B = sparse.csr_matrix(
        (np.ones(len(active)), (active, label[active])), shape=(g.n, label.max() + 1)
    )
    dominant = (X[:, k:].T @ B).toarray().argmax(1)
    ids = np.arange(m)
    ids[k + np.argsort(dominant, kind="stable")] = k + np.arange(m - k) * k // (m - k)
    return ids


class Features:
    def __init__(self, X, g, key):
        self.pi = partition(X, g, key)
        d = self.d = int(self.pi.max() + 1)
        assert len(np.unique(self.pi)) == d
        if d != X.shape[1]:
            proj = sparse.csr_matrix(
                (np.ones(len(self.pi), dtype=np.int32), (np.arange(len(self.pi)), self.pi)),
                shape=(len(self.pi), d),
            )
            X = (X @ proj).tocsr()
            X.sort_indices()
        self.z, self.norm = split_law(X)
        self.cols = self.z.tocsc()

    def source(self, q):
        return (1 + self.z[q].toarray()) / self.norm[q, None]

    def cpu(self, B, q):
        return predict(B, (self.z, self.norm), self.source(q))

    def gpu(self, root, B, q, trials=3, share=False, capture=None):
        with tempfile.TemporaryDirectory(dir=root) as folder:
            src = Path(folder) / "in"
            dst = Path(folder) / "out"
            n = B.shape[1]
            w = (len(q) + 3) // 4

            def packed(a):
                # Repeat a valid query in unused lanes to avoid division by zero.
                return np.ascontiguousarray(
                    np.pad(a, ((0, 4 * w - len(q)), (0, 0)), mode="edge").T, dtype="<f4"
                )

            inv = 1 / self.norm
            offset = np.einsum("ij,j->i", B, inv)
            with src.open("wb") as f:
                np.array([n, self.d, w, self.z.nnz, trials], "<u4").tofile(f)
                packed(np.column_stack((B, offset))).tofile(f)
                inv.astype("<f4").tofile(f)
                packed(self.source(q)).tofile(f)
                for arr in (self.cols, self.z):
                    arr.indptr.astype("<u4").tofile(f)
                    arr.indices.astype("<u4").tofile(f)
                    arr.data.astype("<f4").tofile(f)
            cmd = [root / "bin/tensor", here / "tensor.metal", src, dst]
            if share:
                cmd.append("share")
            sec, size, dev, *extra = subprocess.check_output(cmd, text=True).strip().split(",")
            reuse = dict(groups=int(extra[0]), setup_ms=float(extra[1])) if share else {}
            if capture is not None:
                capture.append(dst.read_bytes())
            p = np.fromfile(dst, "<f4").reshape(n, 4 * w).T[: len(q)].astype(float, order="C")
            err = float(np.max(abs(p.sum(1) - 1)))
            assert err < 2e-4 and np.all(p >= 0) and not p[B == 0].any(), err
            p /= p.sum(axis=1, keepdims=True)
            return p, dict(gpu_ms=float(sec) * 1000, buffer_B=int(size), device=dev, mass_error=err, **reuse)


def prior(g, q, key, h, x):
    mask = g.mask(q)
    if key in ("D", "U"):
        b = (~mask).astype(float)
        if key == "D":
            b *= g.base
        return b / b.sum(1, keepdims=True)
    if key == "E":
        return Tree(g, h).cpu(q, mask, x)
    return Tree(g, int(key[1:])).cpu(q, mask, np.zeros((g.n, 3)))
