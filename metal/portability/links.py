"""Cache public bibliographic data in DOI batches. Only free list requests."""

import json, sys, os, gzip, urllib.request, urllib.parse, hashlib, time, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def lookup(h, dois, label):
    folder = h / "crossref"
    folder.mkdir(exist_ok=True)
    key = os.environ.get("OPENALEX_API_KEY", "")
    if not key and Path(".openalex_key").exists():
        key = Path(".openalex_key").read_text().strip()

    def get(doi):
        bundle = "|".join(doi)
        path = folder / (label + "-" + hashlib.sha256(bundle.encode()).hexdigest()[:20] + ".gz")
        if path.exists():
            return
        query = dict(
            filter="doi:" + bundle,
            per_page=100,
            select="id,doi,title,publication_year,referenced_works",
        )
        if key:
            query["api_key"] = key
        req = urllib.request.Request(
            "https://api.openalex.org/works?" + urllib.parse.urlencode(query),
            headers={"Accept-Encoding": "gzip"},
        )
        for i in range(4):
            try:
                with urllib.request.urlopen(req, timeout=70) as res:
                    raw = res.read()
                    if raw.startswith(b"\x1f\x8b"):
                        raw = gzip.decompress(raw)
                    data = json.loads(raw)["results"]
                rows = [
                    dict(
                        id=x["id"].split("/")[-1],
                        doi=(x["doi"] or "").replace("https://doi.org/", "").lower(),
                        title=x["title"],
                        year=x["publication_year"],
                        refs=[r.split("/")[-1] for r in x["referenced_works"]],
                    )
                    for x in data
                ]
                path.write_bytes(gzip.compress(json.dumps([doi, rows]).encode()))
                return
            except Exception as ex:
                code = getattr(ex, "code", 0)
                if code in (400, 401, 403, 429):
                    raise SystemExit("OpenAlex " + str(code))
                time.sleep(2**i)
        print("batch unavailable", path, flush=True)

    batches = [dois[i : i + 90] for i in range(0, len(dois), 90)]
    with ThreadPoolExecutor(3) as ex:
        for j, _ in enumerate(ex.map(get, batches)):
            if j % 10 == 0:
                print(j, len(batches), flush=True)


if __name__ == "__main__":
    h = Path(sys.argv[1])
    src = sys.argv[2]
    if src == "arxiv":
        ids = (h.parent / "arxiv-t1/base/strict/time/ids.txt").read_text().split()
        lookup(h, ["10.48550/arxiv." + v for v in ids], src)
    else:
        lookup(h, sorted(set((h / (src + ".doi")).read_text().splitlines())), src)
