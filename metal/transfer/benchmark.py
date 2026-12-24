"""Independent per-domain benchmark, with exact agreement against the full query batch."""

from pathlib import Path
import sys, time, json
import numpy as np
from scipy import sparse as sp
from evaluate import MODELS, P
from prepare import ROOT, names
from report import writecsv
from score import gpu


def bench(b):
    d = b / "all"
    bench = b / "benchmark"
    bench.mkdir(exist_ok=True)
    if not (bench / "score").exists():
        (bench / "score").symlink_to("../score")
    ok = np.arange(12000) < P
    perf = []
    for m, tag in enumerate(MODELS[:-1]):
        z = sp.load_npz(d / f"{tag}.features.npz")
        expected = np.load(d / f"{tag}.npy", mmap_mode="r")
        mode = 2 if m in (1, 6) else 0
        base = z.astype("d")
        if mode:
            base = base.sqrt()
        reference = base[:P].T.tocsr()
        for g, name in enumerate(names):
            q = P + 400 * g + np.arange(400)
            a, stats = gpu(bench, z, q, ok, mode, 5)
            assert np.array_equal(a[:, :P], expected[q - P])
            # Time CPU multiplication only on the same prepared features.
            query = base[q]
            trial = []
            for i in range(4):
                t = time.perf_counter()
                gold = (query @ reference).toarray()
                if i:
                    trial.append((time.perf_counter() - t) * 1000)
            err = np.max(abs(gold - a[:, :P]))
            assert err < 1e-5
            for j, v in enumerate(stats["trials"][: 2 if m == 6 else 1]):
                perf.append(
                    dict(
                        group=name,
                        model=MODELS[m + j],
                        queries=400,
                        postings=stats["ops"],
                        gpu_ms=np.median(v),
                        cpu_ms=np.median(trial),
                        max_abs=err,
                        buffer_B=stats["buffer_B"],
                    )
                )
        print(tag, "checked", flush=True)
    writecsv(ROOT / "results/fields_speed.csv", perf)


if __name__ == "__main__":
    bench(Path(sys.argv[1]))
