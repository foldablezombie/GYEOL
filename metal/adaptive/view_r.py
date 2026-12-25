"""One fixed layout for all rankers. Only labeled queries need public metadata."""

from pathlib import Path
import numpy as np
import json, base64, re
from corpus import NAMES


ROOT = Path(__file__).resolve().parent
MODELS = ["R" + str(j) for j in range(8)]


def build(h, z, dest, rows, p, stats, perf, ranks, gain, eff, nref, chosen, paired, cost):
    points = np.load(z / "points.npy").tolist()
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
                gain[d].tolist(),
                nref[d].tolist(),
                [[[int(j) for j in choice if j >= 0] for choice in split] for split in chosen[d]],
                cost[d].tolist(),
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
        effects=eff,
        paired=paired,
    )
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (dest / "map.js").write_text("const DATA=" + payload + ";\n")
    html = (ROOT.parents[1] / "adaptive.html").read_text()
    html = html.replace(
        '<link rel="stylesheet" href="metal/transfer/map.css">',
        "<style>" + (ROOT.parent / "transfer/map.css").read_text() + "</style>",
    )
    for script in ["results/map.js", "map-ui.js"]:
        html = html.replace(
            f'<script src="metal/adaptive/{script}"></script>',
            "<script>"
            + (dest / "map.js" if script == "results/map.js" else ROOT / script).read_text()
            + "</script>",
        )
    csv = base64.b64encode((dest / "metrics.csv").read_bytes()).decode()
    html = html.replace(
        'href="metal/adaptive/results/metrics.csv" download',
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
    folder = h.parent / "arxiv-pred"
    folder.mkdir(exist_ok=True)
    if not (folder / "coding.html").is_file():
        html = html.replace(
            'href="coding.html"',
            'href="https://foldablezombie.github.io/GYEOL/"',
        )
    (folder / "adaptive.html").write_text(html)
