"""Two training-only folds. No access to outer targets."""

from family import (
    PRIORS,
    PARTS,
    SPECS,
    Path,
    sys,
    np,
    time,
    load,
    Tree,
    fit,
    prior,
    counts,
    Features,
    descriptor,
    order,
    folds,
    save,
)

PARTITIONS = ("random", "time", "strict/time")


def plan(cost):
    def best(pool):
        return min(pool, key=lambda k: (cost[k], k))

    # Crossed controls: block one degree of freedom at a time. The remaining
    # hyperparameters are selected again in exactly the same training folds.
    return dict(
        matched_top=best([k for k in SPECS if k.endswith("top1024")]),
        fixed="C3-top1024",
        fixed_order=best([k for k in SPECS if order(k) == 2]),
        fixed_dimension=best([k for k in SPECS if k.endswith("1024")]),
        fixed_partition=best([k for k in SPECS if "-assoc" not in k]),
        auto=best(SPECS),
        text="U-full",
        address="C3-full",
        space="E-full",
        rank1=best([k for k in SPECS if order(k) == 1]),
        rank3=best([k for k in SPECS if order(k) == 3]),
        grouped=best([k for k in SPECS if k.endswith(("128", "1024"))]),
        no_group=best([k for k in SPECS if k.endswith("full")]),
    )


def select(root, part):
    o = root / "base"
    d = o / part
    out = root / part
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    g, h, dim = load(d)
    X = counts(o, part)
    costs = {k: 8 * len(descriptor(k)) for k in SPECS}
    info = []
    for block, (inner, val) in enumerate(folds(d, g.arcs, g.eligible)):
        q, idx = np.unique(val[:, 0], return_inverse=True)
        mask = inner.mask(q)
        assert not mask[idx.ravel(), val[:, 1]].any()
        x, _ = fit(Tree(inner, h), 42, dim, out / f"train{block}", False)
        base = {key: prior(inner, q, key, h, x) for key in PRIORS}
        for b in PARTS:
            f = Features(X, inner, b) if b != "none" else None
            for a, B in base.items():
                k = a + "-" + b
                v, stat = f.gpu(root, B, q, 1) if f else (B, dict(gpu_ms=0))
                bits = float(-np.log2(v[idx.ravel(), val[:, 1]]).sum())
                costs[k] += bits
                info.append(dict(block=block, model=k, events=len(val), bits=bits, **stat))
                del v
            print(part, block, b, round(time.perf_counter() - start, 2), flush=True)
    result = dict(
        plan=plan(costs),
        costs=costs,
        wall_s=time.perf_counter() - start,
        gpu_s=sum(v["gpu_ms"] for v in info) / 1000,
        folds=info,
    )
    save(out / "plan.json", result)
    print(part, result["plan"], flush=True)


if __name__ == "__main__":
    for part in sys.argv[2:] or PARTITIONS:
        select(Path(sys.argv[1]), part)
