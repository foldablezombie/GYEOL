"""One fixed layout for all rankers. Only labeled queries need public metadata."""

from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh
import json, base64, re
from experiment import ROOT, MODELS
from corpus import NAMES


def project(h, p):
    z = sp.load_npz(h / "mix/relations.npz").astype(float)
    a = z[:p] + z[:p].T
    inv = sp.diags(1 / np.sqrt(np.maximum(1e-8, np.asarray(a.sum(1)).ravel())))
    vals, vec = eigsh(
        inv @ a @ inv, k=4, which="LA", tol=1e-6, v0=np.random.default_rng(42).normal(size=p)
    )
    train = inv @ vec[:, -2::-1]
    later = z[p:] @ train / np.maximum(1e-8, np.asarray(z[p:].sum(1)))
    points = np.vstack([train, later])
    points -= np.median(points, axis=0)
    points = np.arcsinh(points / np.maximum(np.quantile(abs(points), 0.5, axis=0), 1e-12))
    points /= np.maximum(np.quantile(abs(points), 0.995, axis=0), 1e-12)
    return np.rint(points * 10000).astype(int).tolist()


def build(h, dest, rows, p, stats, perf):
    data = np.load(h / "account.npz")
    cost = data["result"]
    ranks = data["ranks"]
    points = project(h, p)
    examples = []
    for d, r in enumerate(rows[p:]):
        if r["repeat"] or not r["target"]:
            continue
        uid = r["uid"]
        if uid.startswith("ax:"):
            url = "https://arxiv.org/abs/" + uid[3:]
        elif uid.startswith("PMC"):
            url = "https://pmc.ncbi.nlm.nih.gov/articles/" + uid + "/"
        elif uid.startswith("ACL:"):
            url = "https://aclanthology.org/" + uid[4:] + "/"
        elif "oa" in r:
            url = "https://openalex.org/" + r["oa"]
        elif r.get("doi"):
            url = "https://doi.org/" + r["doi"]
        else:
            url = ""
        name = re.sub(r"\S+@\S+", "", r["title"])[:280]
        examples.append(
            [
                p + d,
                name,
                url,
                r["year"],
                r["target"],
                ranks[d].tolist(),
                (cost[d, :, :, 0] - cost[d, :, :, 2]).astype(int).tolist(),
            ]
        )
    obj = dict(
        train=p,
        names=NAMES,
        models=MODELS,
        points=points,
        groups=[r["g"] for r in rows],
        examples=examples,
        stats=stats,
        perf=perf,
    )
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (dest / "map.js").write_text("const DATA=" + payload + ";\n")
    html = (ROOT.parents[1] / "repositories.html").read_text()
    html = html.replace(
        '<link rel="stylesheet" href="metal/transfer/map.css">',
        "<style>" + (ROOT.parent / "transfer/map.css").read_text() + "</style>",
    )
    for script in ["results/map.js", "map-ui.js"]:
        html = html.replace(
            f'<script src="metal/portability/{script}"></script>',
            "<script>"
            + (dest / "map.js" if script == "results/map.js" else ROOT / script).read_text()
            + "</script>",
        )
    csv = base64.b64encode((dest / "metrics.csv").read_bytes()).decode()
    html = html.replace(
        'href="metal/portability/results/metrics.csv" download',
        'href="data:text/csv;base64,' + csv + '" download="metrics.csv"',
    )
    html = html.replace(
        'href="index.html"',
        (
            'href="GYEOL-arXiv.html"'
            if (h.parent / "arxiv-pred/GYEOL-arXiv.html").exists()
            else 'href="https://foldablezombie.github.io/GYEOL/"'
        ),
    )
    (h.parent / "arxiv-pred/repositories.html").write_text(html)
