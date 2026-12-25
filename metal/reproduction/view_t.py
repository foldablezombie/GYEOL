from pathlib import Path
import base64, json, re
import numpy as np
from data_n import frames


def build(
    dest,
    a,
    rows,
    metrics,
    effects,
    controls,
    performance,
    summary,
    pairs,
    control,
    fl,
    base,
    rank,
    sids,
    ids,
):
    root = dest.parents[2]
    old = json.loads(
        (root / "metal/states/results/map.js")
        .read_text()
        .split("=", 1)[1]
        .strip()
        .rstrip(";")
    )
    data = {k: old[k] for k in ["names", "groups", "points", "train"]}
    P = data["train"]
    V = 40000 - P
    matches = {int(row[0]): (idx, row) for idx, row in enumerate(pairs)}
    hits = np.memmap(a / "hits", "u1", "r", shape=(V, 3, 32, 10))
    proof = np.memmap(a / "T7.pairs", "u1", "r", shape=(V, 3, 32, 24))
    pool = np.load(a / "t0/plan.npz")["pool"][:, 0]
    law = (
        np.fromfile(a / "contracted", "u1")
        .reshape(-1, 896)[:, 512:]
        .copy()
        .reshape(-1, 6, 64)
        .astype(int)
        - 1
    )
    examples = []
    titles = {}
    lookup = {}
    for entry in old["examples"]:
        x = entry[0]
        i = x - P
        assert entry[4] == rows[x]["target"]
        trace = None
        if i in matches:
            k, (_, j, b, slot, matches1, matches2) = matches[i]
            c = control[k]
            for u in [int(j), int(b)]:
                titles[u] = re.sub(r"\S+@\S+", "", rows[u]["title"])[:135]
            marks = np.unpackbits(
                proof[i, 0, :, 8:].reshape(32, 2, 8), axis=-1, bitorder="little"
            )
            years = np.array([rows[h]["year"] for h in pool[i]])
            early = np.where(marks, years[:, None, None], 9999).min(0)
            alive = marks[slot] & (early < years[slot])
            assert alive.sum(1).tolist() == [matches1, matches2]
            record = []
            for z in range(2):
                if not alive[z].any():
                    record.append(None)
                    continue
                h0 = int(np.flatnonzero(alive[z])[0])
                left, right = divmod(h0, 8)
                end = law[x, 1, h0]
                rev = law[x, 1, right * 8 + left]
                change = law[j, 4, h0]
                if z == 0:
                    assert law[j, 3, h0] == end
                else:
                    assert law[x, 1, rev * 8 + change] == end and rev != end
                record.append(
                    [
                        int(early[z, h0]),
                        left,
                        right,
                        int(end),
                        int(rev),
                        int(change),
                        None,
                    ]
                )
                lookup.setdefault(x, []).append((left, right, end, record[-1]))
            trace = [
                int(j),
                int(b),
                int(years[slot]),
                hits[i, 0, slot].tolist(),
                (c[:, :, 3] - c[:, :, 1]).tolist(),
                (c[:, 0, 2] - c[:, 0, 1]).tolist(),
                record,
            ]
        preds = np.vstack((base[i, 0], rank[i, 0, :6])).tolist()
        donors = [
            [int(j) for j in row if j >= 0] for row in [sids[i, 0], *ids[i, 0, :6]]
        ]
        examples.append(
            [*entry[:5], preds, donors, (fl[i, 0] - fl[i, :7]).tolist(), trace]
        )
    # Mark zero-based starts in the observed sample. No paper text is exported.
    for i, x in enumerate(frames(a.parent / "multi-q1/samples")):
        if i not in lookup:
            continue
        buf = np.frombuffer(x, "u1")
        distinct, first, counts = np.unique(buf, return_index=True, return_counts=True)
        key = np.zeros(256, "i")
        key[distinct[np.lexsort((first, -counts))]] = np.arange(len(distinct)) % 8
        codes = key[buf]
        tri = (codes[:-2] * 8 + codes[1:-1]) * 8 + codes[2:]
        for l, r, end, rec in lookup[i]:
            where = np.flatnonzero(tri == ((l * 8 + r) * 8 + end))
            assert len(where) > 0
            rec[-1] = int(where[0])
    assert all(record[-1] is not None for entries in lookup.values() for *_, record in entries)
    data.update(
        examples=examples,
        titles=titles,
        metrics=metrics,
        effects=effects,
        controls=[c for c in controls if c["subset"] == "all"],
        perf=performance,
        summary=summary,
    )
    js = (
        "const DATA="
        + json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c")
        + ";\n"
    )
    (dest / "map.js").write_text(js)
    standalone(root, dest, a)


def standalone(root, dest, a):
    html = (root / "reproduction.html").read_text()
    for css in ["metal/transfer/map.css", "metal/reproduction/map.css"]:
        html = html.replace(
            f'<link rel="stylesheet" href="{css}">',
            "<style>" + (root / css).read_text() + "</style>",
        )
    for src in ["metal/reproduction/results/map.js", "metal/reproduction/map-ui.js"]:
        html = html.replace(
            f'<script src="{src}"></script>',
            "<script>" + (root / src).read_text() + "</script>",
        )
    for name in ["metrics", "effects", "controls", "performance"]:
        data = base64.b64encode((dest / (name + ".csv")).read_bytes()).decode()
        html = html.replace(
            "metal/reproduction/results/" + name + ".csv",
            "data:text/csv;base64," + data,
        )
    html = html.replace('href="index.html"', 'href="GYEOL-arXiv.html"')
    folder = a.parent / "arxiv-pred"
    folder.mkdir(exist_ok=True)
    (folder / "reproduction.html").write_text(html)
