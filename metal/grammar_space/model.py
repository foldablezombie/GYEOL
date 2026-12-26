"""Fit generative distributions from the visible grammar only."""

from pathlib import Path
import numpy as np
import json, time

ROOT = Path("data-local/experiments/multi-aa1")


def product(a, b):
    # The system BLAS can set FP status flags even on a finite contraction.
    # Validate the result before it becomes a probability or a symbol count.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        z = a @ b
    if not np.isfinite(z).all() or z.min() < 0:
        raise ArithmeticError("invalid nonnegative product")
    return z


def unit(x):
    return x / np.maximum(1.0e-20, x.sum(1, keepdims=True))


def infer(x, b, n):
    r = np.full((len(x), len(b)), 1 / len(b), dtype="f")
    for _ in range(n):
        r = unit(r * (product(x / np.maximum(product(r, b), 1.0e-20), b.T)) + 1.0e-7)
    return r


def quant(r):
    u = r * 16
    k = np.floor(u).astype("i")
    rank = np.argsort(np.argsort(k - u, axis=1, kind="stable"), axis=1, kind="stable")
    k += rank < (16 - k.sum(1))[:, None]
    assert k.min() >= 0 and (k.sum(1) == 16).all()
    return k.astype("u1")


def integer(b):
    # One common scale preserves the relative mass of different components.
    z = np.rint(b * 127 / b.max()).astype("u1")
    assert z.sum(1).min() > 0
    return z


def describe(u):
    # Exact partial products, zero outside one contiguous block of four.
    bank = []
    inv = []
    for start in range(0, 16, 4):
        part, idx = np.unique(u[:, start : start + 4], axis=0, return_inverse=True)
        t = np.zeros((len(part), 16), "u1")
        t[:, start : start + 4] = part
        inv.append(idx.reshape(-1) + sum(map(len, bank)))
        bank.append(t)
    bank = np.vstack(bank)
    idx = np.column_stack(inv).astype("<u4")
    assert np.array_equal(bank[idx].sum(1), u)
    return bank, idx


def fit(name, p):
    f = ROOT / name
    x = np.fromfile(f / "view.hist", "<u4").reshape(-1, 256).astype("f")
    t = time.perf_counter()
    rng = np.random.default_rng(613)
    # Held-out documents never update the shared basis.
    train = x[:p]
    center = unit(train.sum(0, keepdims=True, dtype="d") + 0.5).astype("f")
    b = unit((rng.random((16, 256), dtype="f") + 0.02) * center)
    r = infer(train, b, 3)
    steps = []
    for k in range(41):
        q = np.maximum(product(r, b), 1.0e-20)
        if k % 5 == 0:
            steps.append(
                [k, float(-(train * np.log2(q)).sum(dtype="d") / train.sum(dtype="d"))]
            )
        if k == 40:
            break
        z = train / q
        bnew = unit(b * (product(r.T, z)) + 0.5)
        r = unit(r * (product(z, b.T)) + 1.0e-7)
        b = bnew
    r = infer(x, b, 24)
    w = quant(r)
    kernel = integer(b)
    global_b = integer(center).reshape(256)
    q = (product(w.astype("f"), kernel)).astype("<u4")
    assert q.sum(1).min() > 0
    bank, idx = describe(w)
    # A diagnostic split by event, with label-free assignment to A or B.
    a = rng.binomial(x[p:].astype(int), 0.5).astype("f")
    z = x[p:] - a

    def coding(scores):
        u = np.cumsum(scores.astype("d"), 1)
        cdf = np.floor(u * 3840 / u[:, -1:])
        prob = (1 + np.diff(cdf, axis=1, prepend=0)) / 4096
        return float(-(z * np.log2(prob)).sum() / z.sum(dtype="d"))

    global_bits = coding(global_b[None, :])
    predicted = coding(product(quant(infer(a, b, 24)).astype("f"), kernel))
    # Only quantized weights and kernels go into the AA6/AA7 format.
    for k, y in dict(
        weights=w,
        basis=kernel,
        universal=global_b,
        bank=bank,
        ids=idx,
        expect=q,
        posterior=r,
    ).items():
        y.tofile(f / k)
    info = dict(
        steps=steps,
        n=len(x),
        past=p,
        states=len(np.unique(w, axis=0)),
        blocks=len(bank),
        fit_s=time.perf_counter() - t,
        unseen_global_bits=global_bits,
        unseen_mixture_bits=predicted,
    )
    (f / "fit.json").write_text(json.dumps(info))
    print(name, info, flush=True)


if __name__ == "__main__":
    fit("sim", 256)
    fit("real", 16902)
