"""Fixed expert predictions and evidence-dependent Fisher response coordinates."""

import subprocess, tempfile
from scipy.special import logsumexp
from structure import Path, np, here, groups, time, prior, Features, Rules, project, ladder, joint


def normalize(x):
    return x / x.sum(axis=1, keepdims=True)


def combine(bank, w=None):
    if w is None:
        x, y, b, _ = bank
        return normalize(x * np.divide(y, b, out=np.zeros_like(y), where=b > 0))
    return normalize(sum(p * c[:, None] for p, c in zip(bank, w.T)))


def kernel(root, bank, w=None, once=False):
    st = time.perf_counter()
    rows, n = bank[0].shape
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        src = Path(tmp) / "in"
        dst = src.with_name("out")
        with src.open("wb") as f:
            np.array([n, rows, int(w is not None)], "<u4").tofile(f)
            z = np.empty((rows, n, 4), "<f4")
            for j, p in enumerate(bank):
                z[:, :, j] = p
            f.write(z.tobytes())
            (np.zeros((rows, 4)) if w is None else w).astype("<f4").tofile(f)
        sec, size, dev = (
            subprocess.check_output(
                [root / "bin/response", here / "response.metal", src, dst] + (["once"] if once else []),
                text=True,
            )
            .strip()
            .split(",")
        )
        y = np.fromfile(dst, "<f4").reshape(rows, n)
    assert np.all(y >= 0) and np.max(abs(y.sum(1) - 1)) < 2e-5
    return y, dict(
        gpu_ms=float(sec) * 1000,
        buffer_B=int(size),
        batch_ms=1000 * (time.perf_counter() - st),
        device=dev,
    )


def checked(y, p, stats):
    error = float(abs(y - p).max())
    assert error < 2e-5 and np.array_equal(y == 0, p == 0), error
    stats["error"] = error
    return stats


def data_features(g, X, d):
    pi = next(pi for k, pi in ladder(X, g) if k == d)
    return dict(
        adapt=Rules(project(X, pi)),
        pair=Rules(joint(X, g)),
        full=Rules(X),
        freq=Features(X, g, "top" + str(d)),
    )


def scores(root, g, q, x, h, a, features, control=False, device=True):
    """CPU64 reference reused for the receiver. GPU banks feed GPU response, not CPU output."""
    cache = {}
    raw = {}
    stat = {}
    priors = {}
    costs = {}

    def p(key):
        if key not in priors:
            start = time.perf_counter()
            priors[key] = prior(g, q, key, h, x)
            costs[key] = (time.perf_counter() - start) * 1000
        return priors[key]

    def base(key, b):
        name = key + b
        if name not in cache:
            B = p(key)
            f = features[b]
            if device:
                start = time.perf_counter()
                y, info = f.gpu(root, B, q)
                info["batch_ms"] = 1000 * (time.perf_counter() - start)
                raw[name] = y.astype("f")
            start = time.perf_counter()
            cache[name] = f.cpu(B, q)
            if device:
                info["cpu_ms"] = 1000 * (time.perf_counter() - start)
                stat[name] = checked(y, cache[name], info)
        return name

    def law(key):
        one = base(key, "adapt")
        two = base(key, "pair")
        k = key + "joint"
        if k not in cache:
            B = p(key)
            if device:
                y, info = kernel(root, [raw[one], raw[two], B, 0])
            start = time.perf_counter()
            cache[k] = combine([cache[one], cache[two], B, 0])
            if device:
                info["cpu_ms"] = 1000 * (time.perf_counter() - start)
                stat[k] = checked(y, cache[k], info)
                raw[k] = y
        return [one, k, base("U", "full")]

    alt = "C3" if a == "E" else "E"

    def cold(key):
        return "C" + str(h) if key == "E" else key

    banks = [law(a) + [base(alt, "full")], law(cold(a)) + [base(cold(alt), "full")]]
    if control:
        base(a, "full")
        base(a, "freq")
    return banks, cache, raw, stat, costs


def posterior(addr, src, likelihood):
    """Integrate stop vs split recursively on a prefix tree. Empty subtrees revert to prior."""
    assert np.all(likelihood > 0)
    n = len(addr)
    levels = [groups(addr, l) for l in range(int(addr[:, 1].max()) + 1)]
    logp = np.log(likelihood)
    child = None
    gates = []
    for level in levels[::-1]:
        count = int(level.max()) + 1
        local = np.zeros((count, 4))
        np.add.at(local, level[src], logp)
        logZ = logsumexp(local, axis=1)
        probs = np.exp(local - logZ[:, None])
        leaf = logZ - np.log(4)
        if child is None:
            evidence = leaf
            weights = probs[level]
        else:
            parent = np.zeros(len(evidence), int)
            parent[child] = level
            assert np.all(parent[child] == level)
            split = np.bincount(parent, weights=evidence, minlength=count)
            branch = np.bincount(parent, minlength=count) > 1
            # A unary link carries no new distinction.
            evidence = np.where(branch, np.logaddexp(leaf, split) - np.log(2), split)
            stay = np.zeros(count)
            stay[branch] = np.exp(leaf[branch] - np.log(2) - evidence[branch])
            u = stay[level, None]
            weights = u * probs[level] + (1 - u) * weights
            gates.append(
                dict(
                    branches=int(branch.sum()),
                    prefer_split=int((branch & (stay < 0.5 - 1e-10)).sum()),
                )
            )
        child = level
    assert np.allclose(weights.sum(1), 1)
    return np.broadcast_to(probs[0], (n, 4)), weights, gates[::-1]


def partitions(prefix=(0,)):
    if len(prefix) == 4:
        yield prefix
    else:
        for i in range(max(prefix) + 2):
            yield from partitions(prefix + (i,))


MODES = list(partitions())


def collapse(weights, pattern):
    # Orthogonal projector on within-block constants in the uniform-prior response space.
    m = np.equal.outer(pattern, pattern).astype(float)
    result = np.einsum("ij,jk->ik", weights, normalize(m))
    assert np.isfinite(result).all() and np.allclose(result.sum(1), 1)
    return result


def learn(g, src, obs):
    # Disjoint source blocks for rank choice. Time cells stay together.
    if g.d.name == "time":
        order = np.array([int(i[:4]) for i in (g.d / "ids.txt").read_text().splitlines()])[src]
    else:
        order = np.random.default_rng(219).permutation(g.n)[src]
    early = order <= np.quantile(order, 0.65)
    assert early.any() and (~early).any()
    global_w, local, gates = posterior(g.addr, src, obs[0])
    _, cold, coldgates = posterior(g.addr, src, obs[1])
    _, w, _ = posterior(g.addr, src[early], obs[1][early])
    costs = [
        float(-np.log2((collapse(w[src[~early]], m) * obs[1][~early]).sum(1)).sum()) for m in MODES
    ]
    code = int(np.argmin(costs))
    weights = [np.full_like(local, 0.25), global_w, local, cold, collapse(cold, MODES[code])]
    return weights, dict(
        rank=max(MODES[code]),
        pattern=MODES[code],
        code=code,
        rank_bits=costs,
        fit=int(early.sum()),
        validation=int((~early).sum()),
        global_weights=global_w[0].tolist(),
        gates=gates,
        cold_gates=coldgates,
        mean_motion=[float(np.linalg.norm(2 * np.sqrt(v) - 1, axis=1).mean()) for v in weights],
    )


def calibrate(root, out, g, h, dim, a, features):
    from structure import inner, save

    start = time.perf_counter()
    train, q, ix, val, x = inner(g, h, dim, 1, out)
    banks, c, _, stat, _ = scores(root, train, q, x, h, a, features)
    obs = np.array([np.column_stack([c[k][ix, val[:, 1]] for k in bank]) for bank in banks])
    w, meta = learn(g, val[:, 0], obs)
    meta.update(events=len(val), seconds=time.perf_counter() - start, bank=banks)
    np.savez(out / "motion.npz", weights=w, obs=obs, src=val[:, 0])
    save(out / "motion.json", meta)
    print("posterior", meta["rank"], meta["global_weights"], flush=True)
    return w, meta
