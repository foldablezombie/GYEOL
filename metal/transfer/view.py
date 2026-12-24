"""Project the training graph once. Later articles are out-of-sample barycentres."""

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh
import json
from prepare import ROOT, names
from evaluate import P, MODELS


def project(b):
    z = sp.load_npz(b / "all/relations.npz").astype(float)
    a = z[:P] + z[:P].T
    inv = sp.diags(1 / np.sqrt(np.maximum(1.0e-8, np.asarray(a.sum(1)).ravel())))
    val, v = eigsh(
        inv @ a @ inv, k=4, which="LA", tol=1e-6, v0=np.random.default_rng(42).normal(size=P)
    )
    train = inv @ v[:, -2::-1]
    later = z[P:] @ train / np.maximum(1.0e-8, np.asarray(z[P:].sum(1)))
    points = np.vstack([train, later])
    points -= np.median(train, axis=0)
    points = np.arcsinh(points / np.maximum(np.quantile(abs(points[:P]), 0.72, axis=0), 1.0e-12))
    points /= np.quantile(abs(points[:P]), 0.99, axis=0)
    return np.rint(points * 10000).astype(int).tolist()


def build(b, rows, summary, perf):
    raw = np.load(b / "all/metrics.npy")
    tops = np.stack([np.load(b / "all" / (tag + ".top.npy")) for tag in MODELS], axis=1)
    x_top = np.concatenate(
        [
            np.stack([np.load(b / f"omit{i}" / (tag + ".top.npy")) for tag in MODELS], axis=1)
            for i in range(6)
        ]
    )
    articles = [
        [r["id"], r["title"] or r["id"], r["publication_date"][:4], r["group"], r["subfield"]]
        for r in rows
    ]
    dataset = dict(
        names=names,
        points=project(b),
        papers=articles,
        truth=[r["target"] for r in rows[P:]],
        top=tops.tolist(),
        cross=x_top.tolist(),
        metrics=summary,
        performance=perf,
        savings=(raw[:, :, 4] - raw[:, :, 6]).astype(int).tolist(),
    )
    assert len(dataset["points"]) == len(articles) == 12000
    payload = json.dumps(
        dataset, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    (ROOT / "results/map.js").write_text("const DATA=" + payload + ";\n")


def standalone(folder):
    # Ship the same interactive comparison offline without a local web server.

    html = (ROOT.parents[1] / "openalex.html").read_text()
    html = html.replace(
        '<link rel="stylesheet" href="metal/transfer/map.css">',
        "<style>" + (ROOT / "map.css").read_text() + "</style>",
    )
    for script in ["results/map.js", "map-ui.js"]:
        html = html.replace(
            f'<script src="metal/transfer/{script}"></script>',
            "<script>" + (ROOT / script).read_text() + "</script>",
        )
    html = html.replace(
        'href="index.html"',
        (
            'href="GYEOL-arXiv.html"'
            if (folder / "GYEOL-arXiv.html").exists()
            else 'href="https://foldablezombie.github.io/GYEOL/"'
        ),
    )
    import base64

    csv = base64.b64encode((ROOT / "results/metrics.csv").read_bytes()).decode()
    html = html.replace(
        'href="metal/transfer/results/metrics.csv" download',
        'href="data:text/csv;base64,' + csv + '" download="metrics.csv"',
    )
    (folder / "openalex.html").write_text(html)
