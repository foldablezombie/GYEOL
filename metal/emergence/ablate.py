"""Slot-order controls. Use only masked documents for no-label retrieval."""

from score import matrix, features, gpu
from citations import fit, forecast, load, queries, metrics, I
from archive import candidates, compress
from data_n import frames
from scipy import sparse as sp
import numpy as np, sys, struct, json
from pathlib import Path


def channel(b, name, kind):
    ptr, ids, c = matrix(b, name, kind)
    return sp.csr_matrix((c, ids, ptr), shape=(10000, int(ids.max()) + 1))


def main(d, b):
    g, _, _ = load(d / "arxiv-t1/base/strict/time")
    y, q, ix, n = queries(g)
    ok = g.eligible
    new = np.flatnonzero(~ok)
    z = np.searchsorted(new, q)
    sample = np.load(b / "calib.npy")
    what = json.loads((b / "cite.json").read_text())
    rows = {}
    bench = {}
    cuts = []
    for line in (b / "slots.tsv").open():
        r, _, i, k = map(int, line.split("\t")[:4])
        if len(cuts) < r:
            cuts.append(i)
    for name in ["input", "raw"]:
        tok = channel(b, name, ".tok")
        ext = channel(b, name, ".auto")
        if name == "raw":
            docs = list(frames(b / "raw"))
            with (b / "N1.arc").open("rb") as f:
                f.read(8)
                sizes = np.array([len(f.read(struct.unpack("<I", f.read(4))[0])) for i in docs])
        for k in [1, 2, 3, 4]:
            X = sp.hstack((tok, ext[:, : cuts[k]] if k < 4 else ext), format="csr")
            Z, width = features(X, ok, 4)
            del X
            query = np.r_[new, sample] if name == "input" else new
            s, stats = gpu(b, Z, query, ok, 0)
            if k == 4:
                assert np.array_equal(s, np.load(b / f"{name}4.npy", mmap_mode="r"))
            tag = "slots" + str(k)
            row = rows.setdefault(tag, {})
            if name == "input":
                scale = fit(s, g.base, g.arcs, sample)
                p = forecast(g.base, s[z], scale)
                per = np.stack([metrics(v, y[ix == i, 1]) for i, v in enumerate(p)])
                order = np.argsort(
                    np.load(d / "arxiv-m1/strict/time/clock.npy")[q[ix]], kind="stable"
                )
                info = I.archive(
                    b / (tag + ".jc"),
                    42,
                    struct.pack("<BHHH", 220 + k, 384, 192, k),
                    p,
                    y[order],
                    ix[order],
                )
                from citations import verify

                back = verify(
                    b / (tag + ".jc"),
                    struct.pack("<BHHH", 220 + k, 384, 192, k),
                    q,
                    np.load(d / "arxiv-m1/strict/time/clock.npy")[q],
                    p,
                    None,
                )
                assert np.array_equal(back, y)
                row.update(
                    r10=per[:, 0].mean(),
                    event_bits=np.average(per[:, 2], weights=n),
                    archive_B=info["archive_B"],
                    axes=stats["support"],
                    width=width,
                )
            else:
                top = candidates(s, ok)
                saved = sum(
                    max(0, sizes[i] - 2 - len(compress(docs[i], docs[j])))
                    for i, j in zip(new, top[:, 0])
                )
                row["full_B"] = int((b / "N1.arc").stat().st_size - saved)
            print(tag, row, flush=True)
        if name == "input":
            Z, _ = features(sp.hstack((tok, ext), format="csr"), ok, 6)
            for key, query in [("batch", new), ("citation", q)]:
                s, bench[key] = gpu(b, Z, query, ok, 2, 9)
                assert np.array_equal(
                    s, np.load(b / "input6.npy", mmap_mode="r")[np.searchsorted(new, query)]
                )
        del tok, ext
    assert rows["slots4"]["full_B"] == (b / "N4.arc").stat().st_size
    nolabel = {}
    for i in range(7):
        S = np.load(b / f"input{i}.npy", mmap_mode="r")[z].astype(float)
        S[:, ~ok] = 0
        # Expected fractional credit for ties, including the zero tail.
        recall = []
        for a, j in zip(S, [y[ix == i, 1] for i in range(len(S))]):
            bound = np.partition(a[ok], -10)[-10]
            credit = (10 - (a[ok] > bound).sum()) / (a[ok] == bound).sum()
            recall.append(np.mean((a[j] > bound) + credit * (a[j] == bound)))
        nolabel["N" + str(i)] = float(np.mean(recall))
    (b / "controls.json").write_text(
        json.dumps(dict(orders=rows, bench=bench, unlabeled=nolabel), default=int)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
