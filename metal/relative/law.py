"""Fit relative citation laws without opening the outer targets."""

from pathlib import Path
import sys, time, json
import numpy as np
from scipy.special import expit, logsumexp, softmax
from scipy import sparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "intrinsic"))
from reference import context, setup, select, states, Rules, read, save, PARTS
from field import Field, base_law
from structure import folds
from geometry import Data

SCALE = 1 << 22
BANK = ("pair64", "pair128", "mixed64", "mixed128")


def evidence(r):
    # Exact polynomial quadrature (up to floating point error) under the arcsine prior.
    n = len(r) + 2
    gam = np.cos((np.arange(n) + 0.5) * np.pi / n)
    logp = np.log1p(gam[:, None] * r).sum(1)
    return float(np.sum(gam * softmax(logp))), float(logsumexp(logp) - np.log(n))


def table(field, weights):
    p = field.law
    x, y = p[:, :, :, None], p[:, :, None, :]
    v = np.sqrt(x * y) + np.sqrt((1 - x) * (1 - y))
    return np.rint(v * weights[None, :, None, None] * SCALE).astype("<u4")


def rank_cpu(field, tab, q, B, moving):
    out = np.empty_like(B)
    periods = field.vintage(q, moving)
    for t in np.unique(periods):
        rows = np.flatnonzero(periods == t)
        for block in range(0, len(rows), 48):
            group = rows[block : block + 48]
            a = tab[t].reshape(-1, 8)[field.index[:, q[group]].T]
            scores = field.linear @ a.reshape(len(group), -1).T
            for row, score in zip(group, scores.T):
                _, inv = np.unique(score, return_inverse=True)
                mass = np.bincount(inv, weights=B[row])
                out[row] = (2 * mass.cumsum() - mass - 1)[inv]
    assert np.max(np.abs((out * B).sum(1))) < 1e-10
    return out


def tuple_weights(Z, field, q, B, ix, target):
    # Evaluate one small tensor at a time, grouping candidates by full binary word.
    t = table(field, np.ones(field.axes))[0]
    start = 0
    weights = []
    for axes in field.rows:
        n = 1 << len(axes)
        words = states(Z, axes)
        pos = np.zeros((n, len(axes)), int)
        pos[words] = field.ctx[start : start + len(axes)].T
        sim = sum(t[start + j][np.ix_(c, c)] for j, c in enumerate(pos.T))
        membership = sparse.csr_matrix(
            (np.ones(len(Z)), (words, np.arange(len(Z)))), shape=(n, len(Z))
        )
        mass = (membership @ B.T).T
        query = sim[words[q[ix]]]
        truth = query[np.arange(len(ix)), words[target]]
        rank = np.sum(mass[ix] * np.sign(truth[:, None].astype(float) - query), axis=1)
        weights.extend([float(expit(evidence(rank)[1]))] * len(axes))
        start += len(axes)
    return weights


def period(dates, ok):
    new = np.unique(dates[~ok])
    a = np.zeros(len(ok), int)
    if len(new):
        assert dates[ok].max() < new.min()
        a[~ok] = np.searchsorted(new, dates[~ok]) + 1
    return a, new


def dataset(t, r, part):
    g, h, _, _, X = context(t, part)
    base, (_, Z, laws, _) = setup(g, X, r / part)
    cfg = read(r / part / "laws.json")["mixed"]
    cap = cfg["cap"]
    assert cfg["size"] == 128 and cap in (3, 4) and base.shape[1] == 4096
    rows = {
        k: select(laws, 2 if k.startswith("pair") else cap, 64 if k.endswith("64") else 128)
        for k in BANK
    }
    dates = np.array([int(s[:4]) for s in (g.d / "ids.txt").read_text().splitlines()])
    clock, new = period(dates, g.eligible)
    return g, h, Rules(base), Z, rows, dates, clock, new


def sample(f, h, train, y):
    q, ix = np.unique(y[:, 0], return_inverse=True)
    ix = ix.ravel()
    b = f.cpu(base_law(train, h, q), q)
    assert (b[ix, y[:, 1]] > 0).all()
    return q, b, ix, y[:, 1]


def train(t, r, w, part):
    start = time.perf_counter()
    g, h, f, Z, rows, dates, clock, new = dataset(t, r, part)
    blocks = list(folds(g.d, g.arcs, g.eligible))
    old = [sample(f, h, *s) for s in blocks]
    mixed = Field(Z, rows["mixed128"], clock)
    unweighted = table(mixed, np.ones(mixed.axes))
    all_ranks = [rank_cpu(mixed, unweighted, q, B, 0)[ix, y] for q, B, ix, y in old]
    gamma, bf = evidence(np.concatenate(all_ranks))
    earlier, val = blocks[1]
    if len(new):
        end = dates[earlier.arcs[:, 0]].max()
        ok = dates <= end
        past = Data(g.d, earlier.arcs[ok[earlier.arcs[:, 1]]], ok)
        q, B, ix, y = sample(f, h, past, val[ok[val[:, 1]]])
        inner = period(dates, ok)[0]
    else:
        q, B, ix, y = old[1]
        inner = clock
    models = {}
    for key in BANK:
        group = Field(Z, rows[key], clock)
        weights = tuple_weights(Z, group, *old[0])
        field = Field(Z, rows[key], inner)
        tab = table(field, np.array(weights))
        model = dict(weights=weights)
        for mov in (0, 1):
            R = rank_cpu(field, tab, q, B, mov)[ix, y]
            slope, log_bf = evidence(R)
            model[str(mov)] = dict(gamma=slope, log_bf=log_bf)
        models[key] = model
        print(part, key, model["0"], model["1"], flush=True)
    # Matched unweighted control using the same inner block and clock as K4.
    u = Field(Z, rows["mixed128"], inner)
    ctl = evidence(rank_cpu(u, table(u, np.ones(u.axes)), q, B, 1)[ix, y])[0]
    data = dict(
        h=h,
        gamma=gamma,
        log_bf=bf,
        control=ctl,
        bank=models,
        folds=[len(a) for a in all_ranks],
        validation=len(ix),
        months=new.tolist(),
        fit_s=time.perf_counter() - start,
    )
    (w / part).mkdir(parents=True, exist_ok=True)
    save(w / part / "fit.json", data)
    print("fit", part, gamma, len(ix), data["fit_s"], flush=True)


if __name__ == "__main__":
    for part in sys.argv[4:] or PARTS:
        train(*map(Path, sys.argv[1:4]), part)
