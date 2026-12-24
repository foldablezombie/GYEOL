"""Matched input after feature preparation. GPU process timings include disk transfer."""

from family import Path, sys, np, time, json, load, counts, checkpoint, Features, prior, save, SEEDS
from select_tensor import PARTITIONS


def measure(root, part):
    d = root / "base" / part
    g, h, k = load(d)
    a, b = json.loads((root / part / "plan.json").read_text())["plan"]["auto"].split("-")
    if b == "none":
        return []
    x = counts(root / "base", part)
    f = Features(x, g, b)
    q = np.unique(np.loadtxt(d / "test.tsv", int)[:, 0])
    results = []
    for seed in SEEDS:
        B = prior(g, q, a, h, checkpoint(d, seed, h, k))
        start = time.perf_counter()
        m, stat = f.gpu(root, B, q, trials=1)
        mid = time.perf_counter()
        p = f.cpu(B, q)
        end = time.perf_counter()
        err = float(abs(p - m).max())
        assert err < 2.0e-5
        stat.update(
            seed=seed, metal_wall_ms=(mid - start) * 1000, cpu_ms=(end - mid) * 1000, error=err
        )
        results.append(stat)
        print(part, stat, flush=True)
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    save(root / "results/backends.json", {part: measure(root, part) for part in PARTITIONS})
