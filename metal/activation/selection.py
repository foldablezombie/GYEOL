"""Maximum-log convex mixtures of normalized paper-ID predictors."""

import numpy as np
from scipy.optimize import minimize


def pair(X, continuous):
    k = X.shape[1] // 2
    r = X[:, k:] / X[:, :k]
    if continuous:
        lo = np.zeros(k)
        hi = np.ones(k)
        for _ in range(50):
            mid = (lo + hi) * 0.5
            uphill = ((r - 1) / (1 + mid * (r - 1))).sum(0) > 0
            lo = np.where(uphill, mid, lo)
            hi = np.where(uphill, hi, mid)
        w = np.where((1 / r).mean(0) <= 1, 1.0, lo)
        w = np.where(r.mean(0) <= 1, 0.0, w)
    else:
        w = (np.log(r).sum(0) > 0).astype(float)
    return np.r_[1 - w, w] / k


def joint(X, allowed=None):
    # Fully corrective active set. Recheck even inactive columns at every solve.
    cols = np.arange(X.shape[1]) if allowed is None else np.flatnonzero(allowed)
    X = X[:, cols]
    a = [np.log(X).mean(0).argmax()]
    u = np.ones(1)
    for _ in range(len(cols) * 2):
        p = np.einsum("ij,j->i", X[:, a], u)
        R = (X / p[:, None]).mean(0)
        j = R.argmax()
        if R[j] <= 1 + 1e-8:
            break
        if j not in a:
            a.append(j)
            u = np.r_[u, 0.0]
        V = X[:, a].copy()

        def obj(z):
            y = np.einsum("ij,j->i", V, z)
            return -np.log(y).mean(), -(V / y[:, None]).mean(0)

        result = minimize(
            obj,
            u,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(a),
            constraints={
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w),
            },
            options={"ftol": 1e-14, "maxiter": 500},
        )
        u = result.x
        # Remove round-off at the boundary. Newton correction in the simplex tangent.
        keep = u > 1e-10
        a = list(np.asarray(a)[keep])
        u = u[keep] / u[keep].sum()
        if len(a) > 1:
            V = X[:, a]
            for _ in range(3):
                y = np.einsum("ij,j->i", V, u)
                A = (V[:, :-1] - V[:, [-1]]) / y[:, None]
                d = np.linalg.lstsq(np.einsum("ni,nj->ij", A, A), A.sum(0), rcond=1e-12)[0]
                trial = u + np.r_[d, -d.sum()]
                if trial.min() <= 0:
                    break
                u = trial
    else:
        raise RuntimeError(("KKT", len(a), R.max()))
    assert abs(u.sum() - 1) < 1e-10 and np.max(abs(R[a] - 1)) < 1e-6
    out = np.zeros(len(allowed) if allowed is not None else len(cols))
    out[cols[a]] = u
    return out, float(R.max() - 1)


def switches(old, new):
    # A one-period intervention. The other two groups follow their observed weights.
    birth = (old == 0) & (new > 0)
    keep = (old > 0) & (new > 0)
    death = (old > 0) & (new == 0)
    for i in range(8):
        u = np.where((birth & bool(i & 1)) | (keep & bool(i & 2)) | (death & bool(i & 4)), new, old)
        assert u.sum() > 0
        yield u / u.sum()
