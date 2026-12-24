"""Outer evaluation and independent receiver for tensor models."""

from family import (
    Path,
    sys,
    np,
    json,
    time,
    load,
    counts,
    checkpoint,
    Features,
    SEEDS,
    prior,
    save,
    order,
    groups,
)
from select_tensor import PARTITIONS
from wire import write, restore
from bench import metrics, compress


def evaluate(root, part):
    o = root / "base"
    out = root / part
    plan = json.loads((out / "plan.json").read_text())["plan"]
    g, h, dim = load(o / part)
    X = counts(o, part)
    y = np.loadtxt(g.d / "test.tsv", int)
    q, idx, cnt = np.unique(y[:, 0], return_inverse=True, return_counts=True)
    idx = idx.ravel()
    targets = np.split(y[:, 1], np.cumsum(cnt)[:-1])
    assert not g.mask(q)[idx, y[:, 1]].any()
    records = []
    online = []
    trio = [plan[k] for k in ["rank1", "fixed_order", "rank3"]]
    fixed = {}
    for seed in SEEDS:
        data = {}
        x = checkpoint(g.d, seed, h, dim)
        folder = out / str(seed)
        folder.mkdir(exist_ok=True)
        for spec in sorted(set(plan.values())):
            a, b = spec.split("-")
            if seed != SEEDS[0] and a != "E":
                p, scores, summary = fixed[spec]
            else:
                start = time.perf_counter()
                B = prior(g, q, a, h, x)
                bp = time.perf_counter()
                f = Features(X, g, b) if b != "none" else None
                mid = time.perf_counter()
                if f:
                    gpu, stat = f.gpu(root, B, q)
                else:
                    gpu, stat = B, dict(gpu_ms=0, buffer_B=0, mass_error=0, device="prior only")
                end = time.perf_counter()
                p = f.cpu(B, q) if f else B
                cpu = time.perf_counter()
                err = float(abs(p - gpu).max())
                assert err < 2e-5, err
                gpu_bits = float(-np.log2(gpu[idx, y[:, 1]]).mean())
                scores = np.stack([metrics(v, ids) for v, ids in zip(p, targets)])
                r, m, bits = scores.mean(0)
                event = np.average(scores[:, 2], weights=cnt)
                assert abs(gpu_bits - event) < 1.0e-4
                branches = (
                    int(np.unique(groups(g.addr, int(a[1:]))).size)
                    if a.startswith("C")
                    else g.n if a == "E" else 1
                )
                summary = dict(
                    model=spec,
                    order=order(spec),
                    contexts=branches,
                    d=f.d if f else 1,
                    r10=r,
                    mrr=m,
                    macro_bits=bits,
                    event_bits=event,
                    gpu_bits=gpu_bits,
                    error=err,
                    prior_ms=(bp - start) * 1000,
                    feature_ms=(mid - bp) * 1000,
                    batch_ms=(end - start) * 1000,
                    cpu_ms=(cpu - mid) * 1000,
                    explicit_pi_B=len(compress(f.pi)) if f and b != "full" else 0,
                    **stat
                )
                if a != "E":
                    fixed[spec] = (p, scores, summary)
                del gpu, B, f
            stat = write(folder / (spec + ".tns"), seed, [spec], [p], y)
            records.append(dict(seed=seed, **summary, **stat))
            np.save(folder / (spec + ".npy"), scores)
            if spec in trio:
                data[spec] = p
            print(
                part,
                seed,
                spec,
                round(summary["r10"], 5),
                stat["archive_B"],
                round(summary["gpu_ms"], 2),
                flush=True,
            )
        online.append(
            dict(seed=seed, **write(folder / "online.tns", seed, trio, [data[k] for k in trio], y))
        )
        save(
            out / "scores.json",
            dict(plan=plan, results=records, online=online, events=len(y), queries=len(q)),
        )
    verify(root, part, X)


def verify(root, part, X=None):
    # Neither plan.json nor test.tsv is used to reconstruct the probability tables.
    o = root / "base"
    g, h, dim = load(o / part)
    if X is None:
        X = counts(o, part)
    cache = {}

    def predict(seed, spec, q):
        a, b = spec.split("-")
        key = (seed if a == "E" else 0, spec, q.tobytes())
        if key not in cache:
            B = prior(g, q, a, h, checkpoint(g.d, seed, h, dim))
            cache[key] = Features(X, g, b).cpu(B, q) if b != "none" else B
        return cache[key]

    files = sorted((root / part).glob("[0-9]*/*.tns"))
    result = [restore(file, predict) for file in files]
    y = np.loadtxt(g.d / "test.tsv", int)
    assert result and all(np.array_equal(v, y) for v in result)
    print(part, len(result), "archives verified", flush=True)
    save(root / part / "verified.json", {"archives": len(result)})


if __name__ == "__main__":
    for part in sys.argv[2:] or PARTITIONS:
        evaluate(Path(sys.argv[1]), part)
