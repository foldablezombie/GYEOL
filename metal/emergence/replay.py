"""Reuse the M encoder twice, with and without access to the last quarter."""

from data_n import HERE, frames
import sys, json
from pathlib import Path
from collections import Counter
from scipy import sparse
import numpy as np

sys.path.insert(0, str(HERE.parent / "activation"))
from law_m import dataset, baseline, field_for, Memory, schedule, metrics
from dynamics import rollout
from state import predict
from reference import context, setup, Rules

sys.path.append(str(HERE.parent / "arithmetic"))
import content


def replace(X, t, b, ok, g):
    df = Counter()
    for flag, line in zip(ok, (t / "base/corpus/rules.jsonl").open()):
        if flag:
            df.update(json.loads(line).keys())
    vocab = {w: j for j, (w, n) in enumerate(df.most_common(8192)) if n >= 5}
    I = []
    J = []
    V = []
    for i, text in zip(np.flatnonzero(~ok), frames(b / "unseen")):
        for k, v in content.extract(text.decode()).items():
            if k in vocab:
                I.append(i)
                J.append(vocab[k])
                V.append(v)
    x = (sparse.diags(ok.astype("i")) @ X + sparse.csr_matrix((V, (I, J)), shape=X.shape)).tocsr()
    x.sort_indices()
    assert (x[ok] != X[ok]).nnz == 0
    addr = g.addr.copy()
    addr[~ok] = 0
    z = x.astype(float).sqrt().multiply(1 / np.sqrt(np.maximum(1, np.asarray(x.sum(1))))).tocsr()

    # Descend the frozen tree with each new paper separately.
    def descend(past, new, depth):
        if not len(new):
            return
        if addr[past[0], 1] == depth:
            assert (addr[past, 1] == depth).all()
            addr[new] = addr[past[0]]
            return
        branch = (addr[past, 0] >> (2 * depth)) & 3
        sets = [past[branch == j] for j in np.unique(branch)]
        centers = np.vstack([np.asarray(z[ids].sum(0)) for ids in sets])
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1.0e-30)
        choose = (z[new] @ centers.T).argmax(1)
        for j, ids in enumerate(sets):
            descend(ids, new[choose == j], depth + 1)

    descend(np.flatnonzero(ok), np.flatnonzero(~ok), 0)
    assert np.all(addr[:, 1] > 0)
    g.addr = addr
    return x


def main(d, b, early):
    t = d / "arxiv-t1"
    r = d / "arxiv-i1"
    tag = "strict/time"
    m = d / "arxiv-m1" / tag
    g, h, _, _, X = context(t, tag)
    ok = g.eligible
    if early:
        X = replace(X, t, b, ok, g)
    base, (_, Z, _, _) = setup(g, X, r / tag)
    cfg = json.loads((m / "layout.json").read_text())
    rows = cfg["rows"]["mixed128"]
    assert np.array_equal(Z[ok], np.load(m / "z.npy")[ok])
    clock = np.load(m / "clock.npy")
    bank = field_for(Z, cfg["rows"], clock)
    q = np.flatnonzero(~ok)
    y = np.loadtxt(g.d / "test.tsv", int)
    ix = np.searchsorted(q, y[:, 0])
    f = Rules(base)
    P = np.empty((len(q), g.n))
    for i in range(0, len(q), 56):
        src = q[i : i + 56]
        P[i : i + 56] = baseline(g, h, f, bank, src, cfg["gamma"])[0]
    print("base", early, flush=True)
    if not early:
        np.testing.assert_allclose(P[np.unique(ix)], np.load(m / "base.npy"), atol=2e-12, rtol=0)
    for k in ["M2", "M6", "M7"]:
        mem = Memory(Z, rows, g.arcs)
        if k == "M2":
            pack, _ = schedule(mem, q, clock[q], ix, "fixedTree", lambda src, e, tab: y[e, 1])
            p = predict(P, *pack)
        else:
            p = rollout(
                mem, np.load(m / "mixed128.npy"), q, clock[q], ix, P, k, lambda e, *_: y[e, 1]
            )[0]
        if k == "M6":
            ref = p
        if k == "M7":
            assert np.array_equal(ref, p)
        if not early:
            per = np.stack([metrics(p[j], y[ix == j, 1]) for j in np.unique(ix)])
            np.testing.assert_allclose(per, np.load(m / (k + ".per.npy")), rtol=0, atol=1e-11)
        np.save(b / (("unseen" if early else "input") + k + ".npy"), p)
        print(k, early, "OK", flush=True)


if __name__ == "__main__":
    for early in (False, True):
        main(Path(sys.argv[1]), Path(sys.argv[2]), early)
