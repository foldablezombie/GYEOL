"""Conditional citation streams, CPU receiver and Apple Metal verification."""

from mine import (
    np,
    sys,
    time,
    json,
    Path,
    HERE,
    context,
    setup,
    select,
    encode,
    extend,
    Rules,
    prior,
    read,
    save,
    WIDTHS,
    PARTS,
)
import zstandard as zs

sys.path.insert(0, str(HERE.parent / "relational"))
import experiment as H
from structure import checkpoint, SEEDS, joint
from motion import kernel, combine, checked, learn
from bench import HEADER, compress, cdf, decode, metrics
from bench import encode as pack
from scipy import sparse
from sharing import device

LABELS = ["I" + str(i) for i in range(8)] + ["N", "S", "W", "F"]
clock = time.perf_counter


def make(t, r, part):
    start = clock()
    out = r / part
    g, h, dim, a, X = context(t, part)
    cfg = read(out / "laws.json")
    choice = cfg["mixed"]
    cap, k = choice["cap"], choice["size"]
    d = cfg["base"]
    base, (ids, Z, laws, stats) = setup(g, X, out)
    assert json.loads(json.dumps(stats)) == cfg["candidates"]
    params = {"I2": (2, k), "I3": (cap, k), "W": (cap, WIDTHS[1] if k == WIDTHS[0] else WIDTHS[0])}
    info = {}
    feat = {"base": Rules(base), "full": Rules(X), "pair": Rules(joint(X, g))}
    for name, (order, n) in params.items():
        rows = select(laws, order, n)
        ref, info[name] = encode(Z, g.eligible, rows)
        flags, _ = device(r, Z, g.eligible, rows)
        matrices = [sparse.csr_matrix(flags[:, :, j]) for j in range(3)]
        for cpu, gpu in zip(ref, matrices):
            assert (cpu != gpu).nnz == 0
        feat[name] = extend(base, matrices[0])
        if name == "I3":
            feat["I4"] = extend(base, matrices[1])
            feat["I5"] = extend(base, matrices[2])
            # Null control: permute context messages within the observed and new cohorts separately.
            rng = np.random.default_rng(660)
            ix = np.arange(g.n)
            for m in [g.eligible, ~g.eligible]:
                ix[m] = rng.permutation(ix[m])
            feat["F"] = extend(base, matrices[2][ix])
    memo = np.load(out / "motion.npz")
    weights, meta = learn(g, memo["src"], memo["obs"])
    np.testing.assert_allclose(memo["weights"], weights)
    rules = {"I0": H.descriptor(0, a, d, 0), "I1": H.descriptor(5, a, d, meta["code"])}
    shape = {"I0": (3, 8192), "I1": (4, d)}
    for name in LABELS[2:]:
        # I7 changes execution only. Same recipe and exact same archive.
        key = "I6" if name == "I7" else name
        tag = LABELS.index(key)
        rule = bytes([tag, h]) + int(d).to_bytes(2, "little")
        order, n = params.get(name, (cap, k))
        if key not in ("N", "S"):
            rule += bytes([order, WIDTHS.index(n)])
        else:
            order, n = 1, 0
        if key in ("I6", "S"):
            rule += bytes([dim])
        rules[name] = rule
        shape[name] = (order, d + n)
    info.update(seconds=clock() - start, h=h, dim=dim, auto=a, eligible=int(g.eligible.sum()))
    return g, h, dim, a, feat, weights[2], rules, shape, info


def score(state, q, seed, r=None):
    g, h, dim, a, f, w, _, _, _ = state
    x = checkpoint(g.d, seed, h, dim)
    priors = {}
    cost = {}

    def P(key):
        if key not in priors:
            start = clock()
            priors[key] = prior(g, q, key, h, x)
            cost[key] = 1000 * (clock() - start)
        return priors[key]

    def apply(op, args, key=None, share=False, weights=None):
        if r is not None:
            start = clock()
            if op is None:
                y, info = kernel(r, args[1], weights)
            else:
                y, info = f[op].gpu(r, P(key), q, share=share)
            info["batch_ms"] = 1000 * (clock() - start)
        start = clock()
        p = combine(args[0], weights) if op is None else f[op].cpu(P(key), q)
        if r is None:
            return p, None, {}
        info["cpu_ms"] = 1000 * (clock() - start)
        checked(y, p, info)
        return p, y.astype("f"), info

    def total(steps, keys):
        if r is None:
            return {}
        return dict(
            gpu_ms=sum(v["gpu_ms"] for v in steps),
            cpu_ms=sum(v["cpu_ms"] for v in steps),
            batch_ms=sum(v["batch_ms"] for v in steps) + sum(cost[k] for k in sorted(set(keys))),
            error=max(v["error"] for v in steps),
            buffer_B=max(v["buffer_B"] for v in steps),
        )

    b = "C" + str(h)
    alt = "E" if a == "C3" else "C3"
    for key in dict.fromkeys([a, alt, "U", b]):
        P(key)
    p, y, z = apply("full", None, a)
    yield "I0", p, y, total([z], [a])
    one = apply("base", None, a)
    pair = apply("pair", None, a)
    prod = apply(None, [[one[j], pair[j], P(a), 0] for j in (0, 1)])
    bank = [one, prod, apply("full", None, "U"), apply("full", None, alt)]
    p, y, z = apply(None, [[v[j] for v in bank] for j in (0, 1)], weights=w[q])
    yield "I1", p, y, total([v[2] for v in bank] + [pair[2], z], [a, alt, "U"])
    del pair, bank, prod
    for name in ["I2", "I3", "I4", "W", "F"]:
        p, y, z = apply(name, None, b)
        yield name, p, y, total([z], [b])

    def space(data):
        return apply(None, [[v, P("E"), P(b), 0] for v in data[:2]])

    base = one if b == a else apply("base", None, b)
    yield "N", base[0], base[1], total([base[2]], [b])
    p, y, z = space(base)
    yield "S", p, y, total([base[2], z], [b, "E"])
    arith = apply("I5", None, b)
    yield "I5", arith[0], arith[1], total([arith[2]], [b])
    p, y, z = space(arith)
    yield "I6", p, y, total([arith[2], z], [b, "E"])
    if r is not None:
        fast = apply("I5", None, b, share=True)
        assert np.array_equal(fast[1], arith[1])
        v, u, s = space(fast)
        assert np.array_equal(v, p) and np.array_equal(u, y)
        yield "I7", v, u, total([fast[2], s], [b, "E"])


def archive(file, seed, rule, p, y, ix):
    side = compress(np.bincount(y[:, 0], minlength=p.shape[1]))
    tail = pack(cdf(p), ix, y[:, 1])
    blob = HEADER.pack(b"IC01", seed, len(rule), len(side)) + side + rule + tail
    file.write_bytes(blob)
    return dict(archive_B=len(blob), payload_B=len(tail), rule_B=len(rule))


def receiver(folder, state):
    """No test labels or encoder probability arrays. Queries come from the stream."""
    tails = {}
    for name in LABELS:
        buf = (folder / (name + ".ic")).read_bytes()
        magic, s, m, z = HEADER.unpack_from(buf)
        end = HEADER.size + z
        assert magic == b"IC01" and s in SEEDS and buf[end : end + m] == state[6][name]
        freq = np.frombuffer(zs.ZstdDecompressor().decompress(buf[HEADER.size : end]), "<u2")
        if tails:
            assert s == seed and np.array_equal(freq, freq0)
        seed, freq0 = s, freq
        tails[name] = buf[end + m :]
    assert len(freq) == state[0].n and tails["I6"] == tails["I7"]
    q = np.flatnonzero(freq)
    ix = np.repeat(np.arange(len(q)), freq[q])
    for name, p, _, _ in score(state, q, seed):
        table = cdf(p)
        for key in ["I6", "I7"] if name == "I6" else [name]:
            yield np.c_[q[ix], decode(table, ix, tails.pop(key))]
    assert not tails


def run(t, r, part):
    start = clock()
    out = r / part
    state = make(t, r, part)
    g, h, dim, a, f, w, rules, shape, info = state
    tag = part.split("/")[0]
    ref = read(HERE.parent / "relational/results" / (tag + ".json"))["models"]
    y = np.loadtxt(g.d / "test.tsv", int)
    q, ix, cnt = np.unique(y[:, 0], return_inverse=True, return_counts=True)
    ix = ix.ravel()
    assert np.array_equal(y[:, 0], q[ix]) and not g.mask(q)[ix, y[:, 1]].any()
    assert not set(map(tuple, np.sort(g.arcs, axis=1))).intersection(map(tuple, np.sort(y, axis=1)))
    targets = np.split(y[:, 1], np.cumsum(cnt)[:-1])
    rows = []
    for seed in SEEDS:
        folder = out / str(seed)
        folder.mkdir(exist_ok=True)
        viz = {}
        basis = []
        for name, p, gpu, dev in score(state, q, seed, r):
            assert (p[ix, y[:, 1]] > 0).all() and np.allclose(p.sum(1), 1)
            per = np.stack([metrics(u, v) for u, v in zip(p, targets)])
            rec, mrr, _ = per.mean(0)
            loss = np.average(per[:, 2], weights=cnt)
            diff = abs(float(-np.log2(gpu[ix, y[:, 1]].astype(float)).mean()) - loss)
            assert diff < 1e-4
            size = archive(folder / (name + ".ic"), seed, rules[name], p, y, ix)
            if name == "I0":
                baseline = size["archive_B"]
            order, d = shape[name]
            row = dict(
                seed=seed,
                model=name,
                r10=rec,
                mrr=mrr,
                event_bits=loss,
                order=order,
                d=d,
                net_B=baseline - size["archive_B"],
                delta_bits=diff,
                **dev,
                **size
            )
            rows.append(row)
            np.save(folder / (name + ".npy"), per)
            if name.startswith("I"):
                item = H.prediction(p, q, ix, y, row)
                item["points"] = H.projection(g, q, p, basis)
                viz[name] = item
            elif name in ["N", "S"]:
                viz[name] = dict(loss=(-np.log2(p[ix, y[:, 1]])).round(4).tolist())
            print(
                part,
                seed,
                name,
                round(100 * rec, 3),
                round(loss, 5),
                row["net_B"],
                round(dev["gpu_ms"], 2),
                flush=True,
            )
        assert viz["I6"] == viz["I7"]
        assert (folder / "I6.ic").read_bytes() == (folder / "I7.ic").read_bytes()
        (folder / "view.json").write_text(json.dumps(viz, separators=(",", ":")))
        assert sum(np.array_equal(v, y) for v in receiver(folder, state)) == len(LABELS)
        print("decoded", seed, flush=True)
        save(out / "eval.json", dict(results=rows, info=info, seconds=clock() - start))
    for name, old in [("I0", "H0"), ("I1", "H5")]:
        for k in ["r10", "mrr", "archive_B", "event_bits"]:
            v = np.mean([row[k] for row in rows if row["model"] == name])
            assert abs(v - ref[old][k]) < 1e-8, (name, k, v, ref[old][k])


if __name__ == "__main__":
    t, r = map(Path, sys.argv[1:3])
    for part in sys.argv[3:] or PARTS:
        run(t, r, part)
