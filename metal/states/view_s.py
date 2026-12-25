"""Reuse the R map coordinates and bibliographic links, never the ranking."""

from pathlib import Path
import base64, json, re


def build(dest, w, z, rows, stats, names, ctrl, detail, perf, ab, rank, gain, refs8):
    root = dest.parents[2]
    old = json.loads(
        (root / "metal/adaptive/results/map.js").read_text().split("=", 1)[1].strip().rstrip(";")
    )
    P = old["train"]
    examples = []
    titles = {}
    for rec in old["examples"]:
        i = rec[0] - P
        assert rec[4] == rows[rec[0]]["target"]
        refs = [
            [[int(x) for x in ids if x >= 0] for ids in split[[0, 4, 5, 6]]] for split in refs8[i]
        ]
        pair = detail.get(i)
        if pair:
            for j in pair[:2]:
                titles[j] = re.sub(r"\S+@\S+", "", rows[j]["title"])[:160]
        examples.append([*rec[:5], rank[i].tolist(), gain[i].tolist(), pair, refs])
    obj = {k: old[k] for k in ("points", "groups", "names", "train")}
    obj.update(
        examples=examples,
        stats=stats,
        models=["S" + str(j) for j in range(8)],
        controls=ctrl,
        perf=perf,
        effects=ab,
        titles=titles,
    )
    js = (
        "const DATA="
        + json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
            "<", "\\u003c"
        )
        + ";\n"
    )
    (dest / "map.js").write_text(js)
    html = (root / "states.html").read_text()
    css = "metal/transfer/map.css"
    html = html.replace(
        f'<link rel="stylesheet" href="{css}">', "<style>" + (root / css).read_text() + "</style>"
    )
    for p in ["metal/states/results/map.js", "metal/states/map-ui.js"]:
        html = html.replace(
            f'<script src="{p}"></script>', "<script>" + (root / p).read_text() + "</script>"
        )
    encoded = base64.b64encode((dest / "metrics.csv").read_bytes()).decode()
    html = html.replace("metal/states/results/metrics.csv", "data:text/csv;base64," + encoded)
    folder = w.parent / "arxiv-pred"
    for page, target in [("index.html", "GYEOL-arXiv.html"), ("adaptive.html", "adaptive.html")]:
        link = (
            target
            if (folder / target).exists()
            else "https://foldablezombie.github.io/GYEOL/" + page
        )
        html = html.replace('href="' + page + '"', 'href="' + link + '"')
    (folder / "states.html").write_text(html)
