"""Select disjoint same-category comparison blocks. Do not inspect outcomes."""

import re, sys, hashlib, json, gzip, collections, math, random
from pathlib import Path
from fetch import digest, tree, pile

PHYSICS = {
    "astro-ph",
    "cond-mat",
    "gr-qc",
    "hep-ex",
    "hep-lat",
    "hep-ph",
    "hep-th",
    "math-ph",
    "nlin",
    "nucl-ex",
    "nucl-th",
    "physics",
    "quant-ph",
}
END = re.compile(r"(?im)^#{1,6}[ \t]*(?:[0-9. ]*)?(?:references|bibliography)\b")
START = re.compile(
    r"(?im)^#{1,4}[ \t]+(?:[i1. ]+)?(?:introduction|motivation|preliminaries|background)\b"
)


def body(s):
    end = END.search(s, len(s) // 3)
    if end:
        s = s[: end.start()]
    start = START.search(s, 0, len(s) // 3)
    if start:
        s = s[start.start() :]
    else:
        j = re.search(r"(?m)^##[ \t]+", s[150 : len(s) // 4])
        s = s[150 + j.start() :] if j else s[min(len(s) // 10, 1000) :]
    return s.strip()


def visible(s):
    n = len(s) * 3 // 4
    j = s.rfind("\n", max(0, n - 512), n)
    return s[: j if j > 0 else n]


def run(d, out, ids, n, preview):
    cats = dict(line.split() for f in d.glob("category-*.tsv") for line in f.open())
    docs = collections.defaultdict(list)
    seen = set()
    titles = set()
    total = 0
    if not preview:
        hashes = {0: "0bac07f4441c5bd38bdb1c5c246a030355e466b1e00c4c707ed98eeca03bc365"}
        if set(ids) - hashes.keys():
            files = tree(pile)
            for i in set(ids) - hashes.keys():
                hashes[i] = files[f"{i:05}_arxiv-papers.jsonl.gz"]["lfs"]["oid"]
    out.mkdir(exist_ok=True, parents=True)
    for i in ids:
        name = d / f"{i}.gz"
        if not preview and digest(name) != hashes[i]:
            raise ValueError("bad archive")
        try:
            with gzip.open(name) as f:
                for line in f:
                    w = json.loads(line)
                    aid = w["id"]
                    total += 1
                    category = cats.get(aid, "")
                    if category.split(".")[0] not in PHYSICS | {"math"}:
                        continue
                    s = body(w["text"])
                    pre = visible(s)
                    if len(s) < 8000 or pre.count("$") < 20 or len(s) > 1000000:
                        continue
                    key = hashlib.sha256(s.encode()).hexdigest()
                    title = " ".join(w["text"][:100].lower().split())
                    if key in seen or aid in seen or title in titles:
                        continue
                    seen.update([key, aid])
                    titles.add(title)
                    docs[category].append((aid, len(pre), key))
                    if not preview:
                        (out / (aid + ".txt")).write_bytes(s.encode())
        except EOFError:
            if not preview:
                raise
    rng = random.Random(7301)
    blocks = []
    for cat, items in sorted(docs.items()):
        # Greedy grouping by prefix length and year within exact primary category.
        rng.shuffle(items)
        while len(items) >= 20:
            center = items.pop()

            def dist(row):
                return abs(int(row[0][:2]) - int(center[0][:2])) / 4 + abs(
                    math.log(row[1] / center[1])
                )

            items.sort(key=dist)
            block = items[:19] + [center]
            items = items[19:]
            rng.shuffle(block)
            blocks.append((cat, block))
    print(
        "input",
        total,
        "unique eligible",
        sum(map(len, docs.values())),
        "groupable",
        20 * len(blocks),
        "math",
        20 * sum(cat.startswith("math.") for cat, b in blocks),
        flush=True,
    )
    if preview:
        return
    if len(blocks) < n:
        raise ValueError("need more shards")
    rng.shuffle(blocks)
    with (out / "manifest.tsv").open("w") as f:
        f.write("block\tcategory\tarxiv_id\tprefix_chars\tbody_sha256\n")
        for j, (cat, items) in enumerate(blocks[:n]):
            for aid, length, key in items:
                f.write(f"{j}\t{cat}\t{aid}\t{length}\t{key}\n")


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        list(map(int, sys.argv[4:])),
        int(sys.argv[3]),
        int(sys.argv[3]) == 0,
    )
