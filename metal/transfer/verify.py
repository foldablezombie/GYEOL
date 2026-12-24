"""Audit saved ranks independently, including truncated ties and field exclusion."""

import sys, json
from pathlib import Path
import numpy as np
from evaluate import P, MODELS
from report import writecsv
from prepare import ROOT, names


def audit(b):
    rng = np.random.default_rng(953)
    rows = json.loads((b / "rows.json").read_bytes())
    assert len({r["id"] for r in rows}) == len(rows) == 12000
    boot = []
    cross = []
    for g in range(-1, 6):
        out = b / ("all" if g < 0 else f"omit{g}")
        ids = np.load(out / "ids.npy")
        hist = ids[ids < P]
        q = ids[ids >= P]
        assert len(hist) == (9600 if g < 0 else 8000)
        assert all(rows[k]["group"] != g for k in hist)
        assert len(q) == (2400 if g < 0 else 400)
        if g >= 0:
            assert all(rows[k]["group"] == g for k in q)
        a = np.load(out / "metrics.npy")
        ref = set(hist)
        for m, tag in enumerate(MODELS):
            s = np.load(out / (tag + ".npy"), mmap_mode="r")
            assert s.shape == (len(q), len(hist)) and np.isfinite(s).all() and s.max() < 1.00002
            top = np.load(out / (tag + ".top.npy"))
            for i, j in enumerate(q):
                true = set(rows[j]["target"]) & ref
                assert len(true) == a[i, m, 1] and len(true & set(top[i])) == a[i, m, 2]
            for i in rng.choice(len(q), 40, replace=False):
                assert np.array_equal(hist[np.argsort(-s[i], kind="stable")[:10]], top[i])
        assert (a[:, :, 4] > 0).all()
        if g >= 0:
            cross.append(a)
        else:
            primary = a
    for trial, obs in [("all", primary), ("omit", np.concatenate(cross))]:
        for g in range(7):
            y = obs if g == 6 else obs[400 * g : 400 * g + 400]
            for kind in ["recall", "knowledge_proxy_B", "style_B"]:
                if kind == "recall":
                    c = y[y[:, 0, 1] > 0]
                    z = c[:, :, 2] / c[:, :, 1]
                    pairs = [(2, 0), (3, 2), (4, 3), (5, 4), (6, 5), (6, 1)]
                else:
                    z = y[:, :, 5 if kind == "knowledge_proxy_B" else 6] - y[:, :, 7]
                    pairs = [(m, None) for m in range(8)]
                if not len(z):
                    continue
                idx = rng.integers(0, len(z), size=(2000, len(z)))
                for i, j in pairs:
                    values = z[:, i] - (0 if j is None else z[:, j])
                    scale = 1 if kind == "recall" else len(z)
                    lo, hi = np.quantile(values[idx].mean(1) * scale, [0.025, 0.975])
                    boot.append(
                        dict(
                            split=trial,
                            group=(names + ["전체"])[g],
                            quantity=kind,
                            comparison=MODELS[i] + ("" if j is None else "-" + MODELS[j]),
                            n=len(z),
                            estimate=values.mean() * scale,
                            lo=lo,
                            hi=hi,
                        )
                    )
    writecsv(ROOT / "results/intervals.csv", boot)
    print("All top-10 hits checked. 2240 independent rank checks passed.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
