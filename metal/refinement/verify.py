"""Check all trees and streams again from the frozen carrier, without the GPU."""

import struct, sys
from pathlib import Path
import numpy as np
from experiment import NAMES, SPECS, make_mem, restore
from state import profile
from engine import plans, combine
from law import dataset, rank_cpu, read, base_law
from reference import queries
from law import table, Field


def verify(t, r, w, out, part):
    cfg = read(w / part / "fit.json")
    g, h, f, z, rows, _, clock, _ = dataset(t, r, part)
    y, q, ix, n = queries(g)
    field = Field(z, rows["mixed128"], clock)
    B = f.cpu(base_law(g, h, q), q)
    ranks = rank_cpu(field, table(field, np.ones(field.axes)), q, B, 0)
    base = combine(B, {("flat", 0): ranks}, plans(cfg)[0]["K2"])
    scores = read(out / part / "scores.json")
    for label in NAMES[3:]:
        init = lambda: make_mem(z, rows, g.arcs, label)
        mem = init()
        actual = profile(mem, mem.partition(SPECS.get(label, "mdl")), g.eligible)
        for key, val in actual.items():
            expected = scores["structure"][label][key]
            assert expected == val or (key == "effective" and abs(expected - val) < 1e-8), (
                label,
                key,
                val,
                expected,
            )
        file = out / part / (label + ".jc")
        rule = struct.pack(
            "<BBHBH",
            112 + NAMES.index("L6" if label == "L7" else label),
            h,
            4096,
            max(map(len, rows["mixed128"])),
            128,
        )
        back = restore(file, rule, g.n, base, q, clock, label, init)
        np.testing.assert_array_equal(back, y)
    print("Tree dimensions and streams confirmed", part, flush=True)


if __name__ == "__main__":
    for part in ["strict/time", "time", "random"]:
        verify(*map(Path, sys.argv[1:5]), part)
