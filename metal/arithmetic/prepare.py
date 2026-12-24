"""Recover explicit in-corpus bibliography links and split before fitting anything."""

import csv, gzip, hashlib, json, random, re, struct, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isomorphism"))
from select_corpus import END, body
from fetch import digest

ID = re.compile(r"(?i)(?:arxiv\s*[:/]\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5})(?!\d)")
MASK = re.compile(r"(?i)\d{4}\.\d{4,5}(?:v\d+)?")


def csr(path, n, edges):
    links = [set() for i in range(n)]
    for i, j in edges:
        links[i].add(j)
        links[j].add(i)
    off = np.cumsum([0] + list(map(len, links)), dtype="<u8")
    with (path / "adj.bin").open("wb") as f:
        f.write(struct.pack("<IIQ", 0x43574131, n, len(edges)))
        f.write(off.tobytes())
        for row in links:
            f.write(np.array(sorted(row), dtype="<u4").tobytes())
    with (path / "nodes.bin").open("wb") as f:
        f.write(struct.pack("<II", 0x43574E31, n))
        for i, row in enumerate(links):
            f.write(struct.pack("<QIfHBBHBB", i + 1, 0, 0.0, 0, 0, 0, 0, 0, 0))
    return np.diff(off).astype(int)


def main(src, d, *, directed=False):
    start = time.monotonic()
    d.mkdir(exist_ok=True, parents=True)
    assert (
        digest(src / "0.gz") == "0bac07f4441c5bd38bdb1c5c246a030355e466b1e00c4c707ed98eeca03bc365"
    )
    manifest = Path(__file__).resolve().parents[1] / "isomorphism/results/manifest.tsv"
    rows = list(csv.DictReader(manifest.open(), delimiter="\t"))
    rows.sort(key=lambda r: hashlib.sha256(r["arxiv_id"].encode()).digest())
    ids = {r["arxiv_id"]: i for i, r in enumerate(rows)}
    n = len(ids)
    assert n == len(rows) == 10000
    texts = [None] * n
    citations = set()
    refs = rawlinks = newer = 0
    for line in gzip.open(src / "0.gz"):
        w = json.loads(line)
        key = w["id"]
        if key not in ids:
            continue
        i = ids[key]
        t = w["text"]
        clean = body(t)
        assert hashlib.sha256(clean.encode()).hexdigest() == rows[i]["body_sha256"]
        m = END.search(t, len(t) // 3)
        if m:
            refs += 1
            links = set(ID.findall(t[m.end() :]))
            rawlinks += len(links)
            for target in links & ids.keys():
                if target == key:
                    continue
                if target[:4] > key[:4]:
                    newer += 1
                    continue
                citations.add((i, ids[target]))
        # Reference headings not recognized by body() get a conservative fallback.
        # Avoid matching named publications as edges from prose.
        cut = re.split(
            r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*+)?(?:references|bibliography)[ \t]*(?:\*+[ \t]*)?$",
            clean,
            maxsplit=1,
        )[0]
        if len(cut) >= len(clean) // 3:
            clean = cut
        texts[i] = MASK.sub(" ", ID.sub(" ", clean))
        assert texts[i] and not ID.search(texts[i]), key
    assert all(texts)
    (d / "ids.txt").write_text("".join(k + "\n" for k in ids))
    with (d / "texts.jsonl").open("w") as f:
        for text in texts:
            f.write(json.dumps(text, ensure_ascii=False) + "\n")
    if directed:
        np.savetxt(d / "directed.tsv", sorted(citations), fmt="%d", delimiter="\t")
    pairs = sorted({tuple(sorted(e)) for e in citations})
    random.Random(7301).shuffle(pairs)
    hide = set(pairs[: len(pairs) // 5])
    train = sorted(set(pairs) - hide)
    test = sorted(e for e in citations if tuple(sorted(e)) in hide)
    deg = csr(d, n, train)
    np.savetxt(d / "train.tsv", train, fmt="%d", delimiter="\t")
    np.savetxt(d / "test.tsv", test, fmt="%d", delimiter="\t")
    assert not hide.intersection(train)
    summary = dict(
        n=n,
        reference_sections=refs,
        explicit_ids=rawlinks,
        newer_excluded=newer,
        directed=len(citations),
        undirected=len(pairs),
        train=len(train),
        active=int((deg > 0).sum()),
        hidden_pairs=len(hide),
        test=len(test),
        sources=len({i for i, j in test}),
        warm_test=sum(int(deg[i] > 0 and deg[j] > 0) for i, j in test),
        manifest_sha=digest(manifest),
        clean_bytes=sum(len(t.encode()) for t in texts),
        seconds=time.monotonic() - start,
    )
    print(summary)
    (d / "corpus.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
