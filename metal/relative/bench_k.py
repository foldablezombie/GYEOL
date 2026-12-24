"""Paired GPU and end-to-end scoring benchmark. Excludes training, codec and validation."""

from engine import Path, sys, time, np, PARTS, save, load, gpu, plans, base_law


def run(t, r, o, part):
    g, h, f, bank, cfg = load(t, r, o, part)
    plan = plans(cfg)[0]["K6"]
    q = np.unique(np.loadtxt(g.d / "test.tsv", int)[:, 0])

    def score(fast):
        st = time.perf_counter()
        P = base_law(g, h, q)
        cut = time.perf_counter()
        raw, a = f.gpu(o, P, q, trials=1, share=fast)
        mid = time.perf_counter()
        y, b = gpu(o, raw, q, bank, plan, fast)
        end = time.perf_counter()
        return y, dict(
            gpu_ms=a["gpu_ms"] + b["gpu_ms"],
            reused=b["reused"],
            wall_ms=1000 * (end - st),
            base_gpu_ms=a["gpu_ms"],
            field_gpu_ms=b["gpu_ms"],
            peak_B=max(a["buffer_B"], b["buffer_B"]),
            base_ms=1000 * (mid - cut),
            prior_ms=1000 * (cut - st),
            field_ms=1000 * (end - mid),
            index_ms=a.get("setup_ms", 0),
            groups=a.get("groups", len(q)),
        )

    trials = []
    for rep in range(-1, 9):
        trial = {}
        for j in range(2):
            fast = bool((rep + j) % 2)
            y, cost = score(fast)
            if not j:
                reference = y
            else:
                assert reference.tobytes() == y.tobytes()
            trial["K7" if fast else "K6"] = cost
        if rep >= 0:
            trials.append(trial)
    data = dict(
        trials=trials,
        queries=len(q),
        groups=cost["groups"] if fast else trial["K7"]["groups"],
        rank_rows=len(plan) * len(q),
        identical=True,
    )
    for model in ["K6", "K7"]:
        data[model] = {k: float(np.median([a[model][k] for a in trials])) for k in cost}
    for k in ["gpu_ms", "wall_ms", "field_gpu_ms"]:
        data[k + "_pct"] = 100 * (1 - data["K7"][k] / data["K6"][k])
        data[k + "_wins"] = sum(v["K7"][k] < v["K6"][k] for v in trials)
    save(o / part / "timing.json", data)
    print(part, {k: v for k, v in data.items() if k != "trials"}, flush=True)


if __name__ == "__main__":
    t, r, o = map(Path, sys.argv[1:4])
    for p in sys.argv[4:] or PARTS:
        run(t, r, o, p)
