"""Measure the actual probability simplex and its 3-D projection separately.
Only fixed training rows determine axes. Categories are for evaluation only."""

from pathlib import Path
import json, sys, base64
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg.blas import sgemm
from model import ROOT

sys.path[:0] = ["metal/predictive_space", "metal/universe"]
import space


def catalog():
    # Shared, fixed bibliographic input for the published 40,000-paper cohort.
    data = Path(__file__).with_name("results").joinpath("catalog.js").read_text()
    return json.JSONDecoder().raw_decode(data.split("=", 1)[1])[0]


def metadata():
    return np.array([r[1:4] for r in catalog()["papers"]], int).T


def agree(ids, y, index):
    valid = (ids >= 0) & (y[index, None] >= 0) & (y[ids] >= 0)
    return float((y[index, None] == y[ids])[valid].mean()) if valid.any() else None


def nearest(x, k=5):
    # Exact scan in bounded blocks. Ties use the same array order for all maps.
    n = len(x)
    ids = []
    z = np.ascontiguousarray(x, dtype="f")
    for start in range(0, n, 256):
        q = z[start : start + 256]
        dist = sgemm(-1, q, z, trans_b=1)
        dist[np.arange(len(q)), start + np.arange(len(q))] = np.inf
        ix = np.argpartition(dist, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(dist, ix, 1), axis=1)
        ids.append(np.take_along_axis(ix, order, 1))
    return np.vstack(ids)


def b64(x):
    return base64.b64encode(x.tobytes()).decode()


def measure(ds, p, labels):
    f = ROOT / ds
    raw = np.fromfile(f / "view.hist", "<u4").reshape(-1, 256)
    n = len(raw)
    q = np.fromfile(f / "metal.q", "<u4").reshape(n, 256)
    assert (f / "ne.q").read_bytes() == (f / "metal.q").read_bytes()
    # Integer rANS frequencies include one count per alphabet symbol.
    a = np.cumsum(q, dtype="i8", axis=1)
    prob = 1 + np.diff((a * 3840) // a[:, -1:], axis=1, prepend=0)
    r = np.fromfile(f / "posterior", "f").reshape(n, 16)
    b = np.fromfile(f / "basis", "u1").reshape(16, 256)
    continuous = np.einsum("ij,jk->ik", r, b.astype("d"))
    maps = {}
    rows = []
    for name, v in [("empirical", raw), ("continuous", continuous), ("coded", prob)]:
        v = v.astype("d")
        good = v.sum(1) > 0
        v[~good] = 1
        x = np.sqrt(v / v.sum(1, keepdims=True))
        cen = x[:p].mean(0)
        ev, u = np.linalg.eigh(np.cov(x[:p].T))
        proj = np.einsum("ij,jk->ik", x - cen, u[:, -3:][:, ::-1])
        # A single common scalar per stage. No forces, noise or label shifts.
        proj -= np.median(proj, axis=0)
        proj /= np.quantile(np.linalg.norm(proj, axis=1), 0.90)
        scale = float(abs(proj).max() / 32766)
        packed = np.rint(proj / scale).astype("<i2")
        xyz = packed.astype(float) * scale
        links = nearest(x)
        nn = cKDTree(xyz)
        dist, ids = nn.query(xyz, 13)
        order = np.argsort(
            np.where(ids == np.arange(n)[:, None], 100, np.arange(13)), 1
        )
        near = np.take_along_axis(ids, order[:, :5], 1)
        row = dict(
            dataset=ds,
            stage=name,
            empty=int((~good).sum()),
            states=len(np.unique(v, axis=0)),
            effective=float(ev.sum() ** 2 / np.sum(ev * ev)),
            variance=float(ev[-3:].sum() / ev.sum()),
            display=float((near[:, :, None] == links[:, None, :]).any(2).mean()),
        )
        for label, y in labels.items():
            row[label] = agree(links, y, np.arange(n))
            row[label + "_3d"] = agree(near, y, np.arange(n))
            c = np.bincount(y[y >= 0])
            row[label + "_random"] = float(
                (c * (c - 1)).sum() / (c.sum() * (c.sum() - 1))
            )
        if ds == "real":
            row.update(space.shape(xyz, 12))
            # Robust empty-space statistic inside the same standardized ball.
            rng = np.random.default_rng(20261226)
            pts = rng.normal(size=(32768, 3))
            pts *= rng.random((len(pts), 1)) ** (1 / 3) / np.linalg.norm(
                pts, axis=1, keepdims=True
            )
            row["empty_radius_90"] = float(np.quantile(nn.query(pts)[0], 0.90))
            light = np.argsort(np.argsort(-dist[:, -1], kind="stable"), kind="stable")
            maps[name] = dict(
                x=b64(packed),
                scale=scale,
                peers=b64(links.astype("<u2")),
                light=b64(np.rint(light * 255 / (n - 1)).astype("u1")),
                info=row,
            )
        rows.append(row)
        print(row, flush=True)
    return maps, rows


if __name__ == "__main__":
    _, s = measure("sim", 256, {"grammar": np.arange(512) % 32})
    maps, r = measure("real", 16902, dict(zip(["source", "pmc", "arxiv"], metadata())))
    (ROOT / "geometry.json").write_text(json.dumps(s + r))
    (ROOT / "maps.json").write_text(json.dumps(maps, separators=(",", ":")))
