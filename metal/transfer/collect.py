"""OpenAlex work ID -> linked PMC open-data JATS; resume without duplicating a work."""

from pathlib import Path
import aiohttp, asyncio, sys, gzip, json, re, hashlib, time
import xml.etree.ElementTree as ET
from catalog import FIELDS

groups = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5]


def text(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def extract(data, row):
    doc = ET.fromstring(data)
    ids = {el.get("pub-id-type"): text(el) for el in doc.findall("front/article-meta/article-id")}
    if (ids.get("pmcid") or ids.get("pmc") or "").replace("PMC", "") != row["pmc"][3:]:
        return "id"
    if row["doi"] and ids.get("doi") and not row["doi"].lower().endswith("/" + ids["doi"].lower()):
        return "doi"
    body = doc.find("body")
    if body is None:
        return "none"
    parts = [text(p) for p in body]
    body = "\n".join(parts)
    if not 8000 <= len(body) <= 300000:
        return "length"
    return dict(
        body=body,
        raw="\n".join(
            text(el)
            for el in doc.findall("front/article-meta/title-group")
            + doc.findall("front/article-meta/abstract")
            + [doc.find("body")]
            + doc.findall("back")
            + doc.findall("floats-group")
        ),
        journal=text(doc.find("front/journal-meta/journal-title-group/journal-title")),
        digest=hashlib.sha256(body.encode()).hexdigest(),
    )


async def main(root, workers):
    out = root / "articles"
    out.mkdir(exist_ok=True)
    index = root / "accepted"
    index.mkdir(exist_ok=True)
    failed = root / "failed"
    failed.mkdir(exist_ok=True)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=75),
        connector=aiohttp.TCPConnector(limit=workers),
        headers={"User-Agent": "GYEOL-research/0.4 (https://github.com/foldablezombie/GYEOL)"},
    ) as session:

        async def get(row):
            tag = row["pmc"]
            path = out / (tag + ".json.gz")
            if path.exists():
                return json.loads(gzip.decompress(path.read_bytes()))["digest"]
            if (failed / tag).exists():
                return
            for attempt in range(3):
                try:
                    async with session.get(
                        f"https://pmc-oa-opendata.s3.amazonaws.com/{tag}.1/{tag}.1.xml"
                    ) as response:
                        if response.status in (403, 404):
                            reason = str(response.status)
                            break
                        response.raise_for_status()
                        data = await response.read()
                    article = extract(data, row)
                    if isinstance(article, str):
                        reason = article
                        break
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(
                        gzip.compress(json.dumps(article, ensure_ascii=False).encode(), 1)
                    )
                    tmp.replace(path)
                    return article["digest"]
                except (ET.ParseError, aiohttp.ClientError, asyncio.TimeoutError) as ex:
                    if attempt == 2:
                        print(tag, type(ex).__name__, flush=True)
                        return
                    await asyncio.sleep(1 + attempt)
            (failed / tag).write_text(reason)

        seen = set()
        for epoch in range(2):
            for fi in range(10):
                target = (400 if epoch else 1600) // groups.count(groups[fi])
                accepted = []
                pool = [
                    (fn, row)
                    for fn in sorted((root / "metadata").glob(f"{fi}-{epoch}-*.json"))
                    for row in json.loads(fn.read_bytes())
                ]
                tasks = {}
                for off, (fn, row) in enumerate(pool):
                    while len(tasks) < min(
                        workers * 4, max(1, int((target - len(accepted)) * 1.04))
                    ) and off + len(tasks) < len(pool):
                        j = off + len(tasks)
                        tasks[j] = asyncio.create_task(get(pool[j][1]))
                    h = await tasks.pop(off)
                    if off % 100 == 0:
                        print(fn.name, len(accepted), target, round(time.time()), flush=True)
                    if not h or any(k in seen for k in [h, row["id"], row["pmc"], row["doi"] or h]):
                        continue
                    assert row["field"] == FIELDS[fi]
                    seen.update([h, row["id"], row["pmc"], row["doi"] or h])
                    accepted.append(dict(row, group=groups[fi], epoch=epoch, digest=h))
                    if len(accepted) == target:
                        break
                await asyncio.gather(*tasks.values())
                (index / f"{fi}-{epoch}.json").write_text(json.dumps(accepted))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8))
