"""Small numerical primitives independent of the local corpus."""

import numpy as np


def spectral(B, p):
    mu = B[:p].mean(0)
    inv = np.divide(1, mu, out=np.zeros_like(mu), where=mu > 0)
    Z = B * np.sqrt(inv)
    assert np.max(B[:, mu == 0], initial=0) == 0
    # The 512 by 512 dual system replaces the 16902 by 16902 transition matrix.
    # Check the products explicitly because Apple BLAS can set FP status flags.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        G = (Z[:p].T @ Z[:p]) / p
    assert np.isfinite(G).all()
    lam, basis = np.linalg.eigh(G)
    lam = lam[::-1]
    basis = basis[:, ::-1]
    assert abs(lam[0] - 1) < 1e-8 and lam[1] < 1 - 1e-9 and lam[-1] > -1e-9
    scale = np.sqrt(np.maximum(lam, 0) / np.maximum(1 - lam**2, 1e-12))
    scale[0] = 0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        transformed = Z @ basis
    assert np.isfinite(transformed).all()
    return transformed, scale, inv, lam


def participation(gram):
    a = np.trace(gram, axis1=1, axis2=2) ** 2
    b = np.einsum("ijk,ijk->i", gram, gram)
    return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 1.0e-36)


def mixture(ref, paid, law):
    # Normalized one-hot law inner product is fraction of matching active outputs.
    w = paid.astype(float)
    w /= np.maximum(1, w.sum(1, keepdims=True))
    c = law[ref]
    active = (c > 0).sum(2)
    w[active == 0] = 0
    w /= np.where(w.sum(1, keepdims=True) > 0, w.sum(1, keepdims=True), 1)
    den = (w * w).sum(1)
    for j in range(4):
        for k in range(j):
            match = ((c[:, j] == c[:, k]) & (c[:, j] > 0)).sum(1)
            den += (
                2
                * w[:, j]
                * w[:, k]
                * match**2
                / np.maximum(1, active[:, j] * active[:, k])
            )
    eff = np.divide(1, den, out=np.zeros_like(den), where=den > 0)
    assert np.all(eff <= 4 + 1e-7)
    return eff
