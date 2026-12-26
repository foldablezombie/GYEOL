"""One-time sharing index build, measured independently of warm inference."""

import csv, time
import numpy as np
from model import ROOT, describe
from pathlib import Path

with (Path(__file__).parent / "results/build.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["dataset", "round", "ms", "bank_B", "lookup_B"])
    for ds in ("real", "sim"):
        p = ROOT / ds
        x = np.fromfile(p / "weights", "u1").reshape(-1, 16)
        for k in range(-1, 7):
            start = time.perf_counter()
            bank, idx = describe(x)
            wall = 1000 * (time.perf_counter() - start)
            assert (
                bank.tobytes() == (p / "bank").read_bytes()
                and idx.tobytes() == (p / "ids").read_bytes()
            )
            if k >= 0:
                w.writerow([ds, k, wall, bank.nbytes, idx.nbytes])
