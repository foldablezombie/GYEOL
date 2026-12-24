"""Profile matched models sequentially after fitting. Exclude the reference and codec."""

from family import (
    Path,
    sys,
    json,
    np,
    time,
    load,
    counts,
    prior,
    Features,
    checkpoint,
    Tree,
    SEEDS,
    save,
)
from select_tensor import PARTITIONS
from paths import Routes, device
import tempfile, zstandard as zs


def run(root, part):
    o = root / "base"
    d = o / part
    plan = json.loads((root / part / "plan.json").read_text())["plan"]
    g, h, k = load(d)
    X = counts(o, part)
    # Cost sensitivity when only the training graph, addresses and positions
    # are shared. This frame contains every count used by the text correction.
    raw = b"".join(
        [
            a.astype(t).tobytes()
            for a, t in [
                (np.array(X.shape), "<u4"),
                (X.indptr, "<u4"),
                (X.indices, "<u2"),
                (X.data, "<u4"),
            ]
        ]
    )
    zz = zs.ZstdCompressor(level=3).compress(raw)
    assert zs.ZstdDecompressor().decompress(zz) == raw
    q = np.unique(np.loadtxt(d / "test.tsv", int)[:, 0])
    mask = g.mask(q)
    tr = Tree(g, h)
    power = json.loads((d / "step.json").read_text())["power"]
    start = time.perf_counter()
    path = Routes(tr, q, mask)
    route_ms = 1000 * (time.perf_counter() - start)
    records = []
    arms = ["G" + str(j) for j in range(6)] + sorted(
        set(plan[w] for w in ("matched_top", "fixed_dimension", "auto", "text", "space", "address"))
    )
    for seed in SEEDS:
        x = checkpoint(d, seed, h, k)
        for name in np.random.default_rng(seed).permutation(arms).tolist():
            if name.startswith("G"):
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    pred, stat = device(
                        o / "bin/transport", Path(tmp), tr, x, q, mask, path, name, power
                    )
                stat["batch_ms"] += route_ms if name != "G0" else 0.0
            else:
                a, b = name.split("-")
                start = time.perf_counter()
                B = prior(g, q, a, h, x)
                u = time.perf_counter()
                f = Features(X, g, b) if b != "none" else None
                v = time.perf_counter()
                pred, stat = f.gpu(root, B, q) if f else (B, dict(gpu_ms=0, buffer_B=0))
                stat.update(
                    batch_ms=1000 * (time.perf_counter() - start),
                    prior_ms=1000 * (u - start),
                    feature_ms=1000 * (v - u),
                )
                del f, B
            assert np.allclose(pred.sum(1), 1, atol=3.0e-5)
            del pred
            records.append(dict(seed=seed, model=name, **stat))
        print(part, seed, flush=True)
    save(root / part / "profile.json", dict(matrix_B=len(zz), route_ms=route_ms, records=records))


if __name__ == "__main__":
    for part in sys.argv[2:] or PARTITIONS:
        run(Path(sys.argv[1]), part)
