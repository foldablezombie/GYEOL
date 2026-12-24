"""Fetch published JATS from journal issue sitemaps. Request only paths on opted-in journal sites."""

import asyncio, aiohttp, sys, gzip, json, re, random
from pathlib import Path
from xml.etree import ElementTree as ET

hosts = [
    "www.glossa-journal.org",
    "olh.openlibhums.org",
    "www.journal-labphon.org",
    "c21.openlibhums.org",
    "orbit.openlibhums.org",
    "www.comicsgrid.com",
    "www.journal-portuguese-linguistics.org",
]
if len(sys.argv) > 2:
    hosts = [
        "www.digitalstudies.org",
        "www.openscreensjournal.com",
        "www.architecturalhistories.eu",
        "19.bbk.ac.uk",
        "ethnologiaeuropaea.org",
        "www.quakerstudies.org",
        "www.openquaternary.com",
    ]
if len(sys.argv) > 2 and sys.argv[2] == "arts":
    hosts = [
        "journal.eahn.org",
        "www.bstjournal.com",
        "www.asianetworkexchange.org",
        "www.modernlanguagesopen.org",
        "www.journalofportugueselinguistics.org",
    ]


async def run(h):
    out = h / "jan"
    out.mkdir(exist_ok=True)
    cache = h / "sitemaps"
    cache.mkdir(exist_ok=True)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=3 * len(hosts), limit_per_host=3),
        timeout=aiohttp.ClientTimeout(total=60),
        headers={"User-Agent": "GYEOL research/0.4 (https://github.com/foldablezombie/GYEOL)"},
    ) as http:

        async def read(url, path, article=False):
            if path.exists():
                return gzip.decompress(path.read_bytes()) if article else path.read_bytes()
            for trial in range(3):
                try:
                    async with http.get(url) as r:
                        if r.status in (400, 401, 403, 404):
                            return b""
                        if r.status == 429:
                            await asyncio.sleep(40)
                            continue
                        r.raise_for_status()
                        raw = await r.read()
                        root = ET.fromstring(raw)
                        if article and root.find("body") is None:
                            return b""
                        path.write_bytes(gzip.compress(raw, 1) if article else raw)
                        return raw
                except Exception:
                    await asyncio.sleep(2**trial)
            return b""

        async def links(host):
            url = "https://" + host
            root = await read(url + "/sitemap.xml", cache / host)
            paths = re.findall(
                r"<loc>(" + re.escape(url) + r"/issue/\d+_sitemap.xml)</loc>",
                root.decode(errors="replace"),
            )
            items = []
            for s in paths:
                xml = await read(s, cache / (host + "_" + s.split("/")[-1]))
                items.extend(
                    re.findall(
                        r"<loc>" + re.escape(url) + r"/article/id/(\d+)/</loc>",
                        xml.decode(errors="replace"),
                    )
                )
            print(host, len(set(items)), flush=True)
            return [(host, key) for key in sorted(set(items))]

        manifest = h / "frozen.tsv"
        if manifest.exists():
            entries = [
                line.split("\t")[0][4:].split("_")
                for line in manifest.read_text().splitlines()
                if line.startswith("jan:")
            ]
            pending = [[(host, k) for host, k in entries if host in hosts and k.isdigit()]]
        else:
            pending = await asyncio.gather(*(links(host) for host in hosts))
        tasks = [x for lst in pending for x in lst]
        random.Random(130).shuffle(tasks)
        queues = {host: asyncio.Queue() for host in hosts}
        for host, key in tasks:
            queues[host].put_nowait((host, key))

        async def worker(queue):
            while not queue.empty():
                host, key = queue.get_nowait()
                path = out / (host + "_" + key)
                if not path.exists():
                    await read(
                        "https://" + host + "/article/id/" + key + "/download/xml/", path, True
                    )
                if queue.qsize() % 100 == 0:
                    print(host, queue.qsize(), "remaining", flush=True)

        await asyncio.gather(*(worker(q) for q in queues.values() for _ in range(3)))


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
