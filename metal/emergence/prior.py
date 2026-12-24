"""Remove citation popularity and the re-ranking stage. Temperature does not alter raw ranks."""

from citations import *


def run(d, b):
    g, _, _ = load(d / "arxiv-t1/base/strict/time")
    y, q, ix, n = queries(g)
    month = np.load(d / "arxiv-m1/strict/time/clock.npy")[q]
    order = np.argsort(month[ix], kind="stable")
    z = np.searchsorted(np.flatnonzero(~g.eligible), q)
    record = {}
    for i in range(7):
        s = np.load(b / f"input{i}.npy", mmap_mode="r")
        base = g.eligible.astype(float)
        scale = fit(s, base, g.arcs, np.load(b / "calib.npy"))
        p = forecast(base, s[z], scale)
        per = np.stack([metrics(v, y[ix == j, 1]) for j, v in enumerate(p)])
        file = b / f"flat{i}.jc"
        rule = struct.pack("<BHHH", 230 + i, 384, 192, 1)
        info = I.archive(file, 42, rule, p, y[order], ix[order])
        assert np.array_equal(verify(file, rule, q, month, p, None), y)
        assert (
            abs(
                per[:, 0].mean()
                - json.loads((b / "controls.json").read_text())["unlabeled"]["N" + str(i)]
            )
            < 1.0e-10
        )
        label = "N" + str(i)
        row = dict(
            **info,
            r10=float(per[:, 0].mean()),
            mrr=float(per[:, 1].mean()),
            beta=scale,
            event_bits=float(np.average(per[:, 2], weights=n)),
        )
        np.save(b / f"flat{i}.per.npy", per)
        record[label] = row
        print(label, row, flush=True)
    (b / "flat.json").write_text(json.dumps(record))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
