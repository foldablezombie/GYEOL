"""Public full-text acquisition. Resume from validated blocks, without API credentials."""

import asyncio, aiohttp, json, sys, gzip, time, re, random, urllib.request
from pathlib import Path

PE = "https://huggingface.co/datasets/common-pile/peS2o/resolve/2caeba1585aaafa3c965410d80af85b09ed11cd9/v0/documents/peS2o-0001.json.gz"
ACL = "https://huggingface.co/datasets/WINGNUS/ACL-OCL/resolve/300ee6c5e5629d042bfc07cbc406e2f330b53659/"


def index(root, name, url):
    target = root / name
    if not target.exists():
        with urllib.request.urlopen(url, timeout=300) as res:
            data = json.load(res)
        if name == "tei.json":
            data = dict(
                sha=data["sha"],
                tree=[
                    dict(path=x["path"]) for x in data["tree"] if x["path"].startswith("articles/")
                ],
            )
        target.write_text(json.dumps(data))


def select(root, source):
    if source == "acl":
        index(
            root,
            "acl.json",
            "https://huggingface.co/api/datasets/WINGNUS/ACL-OCL/revision/300ee6c5e5629d042bfc07cbc406e2f330b53659",
        )
    if source == "dhq":
        index(
            root,
            "tei.json",
            "https://api.github.com/repos/Digital-Humanities-Quarterly/dhq-journal/git/trees/5f928762c75c0249589051b239fa2fef0b3af144?recursive=1",
        )
    if source == "pe":
        for i in range(int(sys.argv[4])):
            yield str(i).zfill(4), PE
    elif source == "acl":
        rows = [r["rfilename"] for r in json.loads((root / "acl.json").read_bytes())["siblings"]]
        rows = [
            s
            for s in rows
            if re.fullmatch(r"[PD]1[3-9]-1\d{3}|202[01]\.acl-(long|main)\.\d+", Path(s).stem)
        ]
        random.Random(840).shuffle(rows)
        print("pool", len(rows), flush=True)
        for s in rows[: len(rows) if (root / "frozen.tsv").exists() else int(sys.argv[4])]:
            yield Path(s).stem, ACL + s
    elif source == "dhq":
        gh = json.loads((root / "tei.json").read_bytes())
        for x in gh["tree"]:
            if re.fullmatch(r"articles/(\d{6})/\1\.xml", x["path"]):
                yield Path(
                    x["path"]
                ).stem, "https://raw.githubusercontent.com/Digital-Humanities-Quarterly/dhq-journal/" + gh[
                    "sha"
                ] + "/" + x[
                    "path"
                ]


async def main(root, source, workers):
    folder = root / source
    folder.mkdir(exist_ok=True)
    queue = asyncio.Queue()
    manifest = root / "frozen.tsv"
    frozen = (
        {line.split("\t")[0] for line in manifest.read_text().splitlines()[1:]}
        if manifest.exists()
        else set()
    )
    for key, url in select(root, source):
        if (
            frozen
            and source != "pe"
            and ("ACL:" if source == "acl" else "dhq:") + key not in frozen
        ):
            continue
        if not (folder / key).exists():
            queue.put_nowait((key, url))
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=150), connector=aiohttp.TCPConnector(limit=workers)
    ) as client:

        async def task():
            while not queue.empty():
                key, url = queue.get_nowait()
                hdr = {}
                if source == "pe":
                    start = int(key) * 1048576
                    hdr = {"Range": f"bytes={start}-{start+1048575}"}
                for attempt in range(4):
                    try:
                        async with client.get(url, headers=hdr) as r:
                            if r.status == 429:
                                await asyncio.sleep(int(r.headers.get("Retry-After", "65")))
                                continue
                            r.raise_for_status()
                            if source == "pe":
                                assert r.status == 206 and r.headers["Content-Range"].startswith(
                                    f"bytes {start}-"
                                )
                            data = await r.read()
                            if source == "pe":
                                assert len(data) == 1048576
                            if source == "acl":
                                assert "pdf_parse" in json.loads(data)
                            if source == "dhq":
                                assert b"<TEI" in data
                            (folder / key).write_bytes(
                                data if source == "pe" else gzip.compress(data, 1)
                            )
                            if queue.qsize() % 100 == 0:
                                print("remaining", queue.qsize(), time.time(), flush=True)
                            break
                    except Exception as e:
                        if attempt == 3:
                            print(
                                "failed",
                                key,
                                type(e).__name__,
                                getattr(e, "status", ""),
                                flush=True,
                            )
                        else:
                            await asyncio.sleep(2**attempt)

        await asyncio.gather(*(task() for _ in range(workers)))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])))
