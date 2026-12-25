"""Same compiled graph and packed data. Keep a compact, unpadded CPU reference too."""

import time, csv
import coremltools as ct
import numpy as np


def compare(a, support, model, block, B):
    cpu = ct.models.CompiledMLModel(
        model.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_ONLY
    )

    def predict(m, v):
        return (
            next(iter(m.predict({"x": v}).values()))[0]
            .transpose(1, 2, 0)
            .reshape(B, 64, 16)
        )

    with (a / "devices.csv").open("w", newline="") as fp:
        c = csv.writer(fp)
        c.writerow(
            [
                "rep",
                "pack_s",
                "cpu_coreml_s",
                "cpu_ne_coreml_s",
                "cpu_compact_s",
                "values",
            ]
        )
        for rep in range(4):
            pack = 0
            timing = np.zeros(3)
            for j in range(0, len(support), B // 2):
                t = time.perf_counter()
                x = np.asarray(support[j : j + B // 2]).reshape(B, 64, 81).astype("f")
                v = np.ascontiguousarray(
                    x.reshape(B // 8, 64, 648).transpose(2, 0, 1)[None],
                    dtype=np.float16,
                )
                pack += time.perf_counter() - t
                results = [None] * 3
                for k in range(3):
                    arm = (k + rep + j // (B // 2)) % 3
                    t = time.perf_counter()
                    results[arm] = (
                        x @ block.T
                        if arm == 2
                        else predict(cpu if arm == 0 else model, v)
                    )
                    timing[arm] += time.perf_counter() - t
                assert np.array_equal(results[0], results[2]) and np.array_equal(
                    results[1], results[2]
                )
            if rep:
                c.writerow([rep, pack, *timing, len(support) * 2 * 64 * 16])
