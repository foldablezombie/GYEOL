"""Training-only structural search. Reuse H0 corpus, masks and coordinate checkpoints."""

from pathlib import Path
import sys, json, time, heapq
import numpy as np
from scipy import sparse

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "tensor"))
from family import Features, groups, load, counts, folds, prior, fit, Tree, save, checkpoint, SEEDS
from family import split_law

PARTS = ["random", "time", "strict/time"]


class Rules(Features):
    def __init__(self, X):
        self.d = X.shape[1]
        self.z, self.norm = split_law(X.tocsr())
        self.cols = self.z.tocsc()


def ladder(X, g):
    # Ties and priority are reproducible from shared past document counts.
    A = X[g.eligible]
    weight = np.asarray(A.getnnz(axis=0)).ravel() + 1
    group = groups(g.addr, 3)[g.eligible]
    P = sparse.csr_matrix((np.ones(len(group)), (np.arange(len(group)), group)))
    label = (A.T @ P).toarray().argmax(1)
    order = np.lexsort((np.arange(len(weight)), -weight, label))
    c = np.r_[0, weight[order].cumsum()]
    todo = [(-int(c[-1]), 0, len(order))]
    while todo:
        d = len(todo)
        if d >= 8 and (d & (d - 1) == 0 or d == len(order)):
            pi = np.empty(len(order), int)
            for i, (_, a, b) in enumerate(sorted(todo)):
                pi[order[a:b]] = i
            yield d, pi
        if d == len(order):
            break
        _, a, b = heapq.heappop(todo)
        m = max(a + 1, min(b - 1, int(np.searchsorted(c, (c[a] + c[b]) / 2))))
        for l, u in [(a, m), (m, b)]:
            heapq.heappush(todo, (-int(c[u] - c[l]) if u - l > 1 else 0, l, u))


def project(X, pi):
    return X @ sparse.csr_matrix((np.ones(len(pi)), (np.arange(len(pi)), pi)))


def joint(X, g):
    # Pairs are unordered, retained by document frequency on the past only.
    # No vocabulary of future pairs is used in the strict run.
    n, d = X.shape
    idf = np.log((1 + g.eligible.sum()) / (1 + X[g.eligible].getnnz(axis=0)))
    ids = []
    rr = []
    for i in range(n):
        a, b = X.indptr[i : i + 2]
        w = X.indices[a:b]
        score = np.log1p(X.data[a:b]) * idf[w]
        v = np.sort(w[np.lexsort((w, -score))[:16]]).astype(np.int64)
        l, u = np.triu_indices(len(v), 1)
        ids.append(v[l] * d + v[u])
        rr.append(np.full(len(l), i))
    rows = np.concatenate(rr)
    keys = np.concatenate(ids)
    seen, freq = np.unique(keys[g.eligible[rows]], return_counts=True)
    best = np.sort(seen[np.lexsort((seen, -freq))[:8191]])
    pos = np.minimum(np.searchsorted(best, keys), len(best) - 1)
    pos[best[pos] != keys] = len(best)
    return sparse.csr_matrix((np.ones(len(pos)), (rows, pos)), shape=(n, len(best) + 1))


def context(t, part):
    d = t / "base" / part
    g, h, dim = load(d)
    a = json.loads((t / part / "plan.json").read_text())["plan"]["auto"]
    assert a in ("C3-full", "E-full")
    return g, h, dim, a.split("-")[0], counts(t / "base", part)


def inner(g, h, dim, b, out):
    train, val = list(folds(g.d, g.arcs, g.eligible))[b]
    q, row = np.unique(val[:, 0], return_inverse=True)
    # Keep each pair on one side. Refit with exactly H0's settings.
    x, _ = fit(Tree(train, h), 42, dim, out / f"fit{b}", False)
    assert not train.mask(q)[row.ravel(), val[:, 1]].any()
    return train, q, row.ravel(), val, x


def select(t, r, part):
    start = time.perf_counter()
    out = r / part
    out.mkdir(exist_ok=True, parents=True)
    g, h, dim, a, X = context(t, part)
    train, q, row, val, x = inner(g, h, dim, 0, out)
    B = prior(train, q, a, h, x)
    records = []
    for d, pi in ladder(X, g):
        f = Rules(project(X, pi))
        p, stat = f.gpu(r, B, q, 1)
        bits = float(-np.log2(p[row, val[:, 1]]).sum())
        # Two header octets + unsigned LEB128 width. Full has a dedicated code.
        rule = 3 if d < 128 or d == X.shape[1] else 4
        records.append(dict(d=d, bits=bits, cost=bits + 8 * rule, **stat))
        print(part, d, round(bits, 2), flush=True)
    best = min(records, key=lambda z: z["cost"])
    save(
        out / "split.json",
        dict(context=a, selected=best["d"], search=records, seconds=time.perf_counter() - start),
    )


if __name__ == "__main__":
    for part in PARTS:
        select(Path(sys.argv[1]), Path(sys.argv[2]), part)
