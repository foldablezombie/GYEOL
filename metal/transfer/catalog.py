"""Cache only public OpenAlex metadata. Never print API URLs containing credentials."""

import json, os, re, time, urllib.parse, urllib.request, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

FIELDS = [26, 31, 13, 16, 27, 17, 22, 20, 33, 12]


def fetch(path, filters, page):
    if path.exists():
        return json.loads(path.read_bytes())
    key = os.getenv("OPENALEX_API_KEY", "")
    if not key and Path(".openalex_key").exists():
        key = Path(".openalex_key").read_text().strip()
    params = dict(
        filter=filters,
        per_page=100,
        page=page,
        select="id,ids,doi,title,publication_date,primary_topic,referenced_works,language",
    )
    if key:
        params["api_key"] = key
    for attempt in range(4):
        try:
            with urllib.request.urlopen(
                "https://api.openalex.org/works?" + urllib.parse.urlencode(params), timeout=35
            ) as r:
                data = json.load(r)["results"]
            rows = []
            for item in data:

                pmc = re.search(r"(\d+)/?$", item.pop("ids").get("pmcid") or "")
                if not pmc:
                    continue
                item["pmc"] = "PMC" + pmc[1]
                item["subfield"] = item["primary_topic"]["subfield"]["display_name"]
                item["field"] = int(item.pop("primary_topic")["field"]["id"].split("/")[-1])
                item["id"] = item["id"].split("/")[-1]
                item["refs"] = [x.split("/")[-1] for x in item.pop("referenced_works")]
                rows.append(item)
            path.write_text(json.dumps(rows))
            return rows
        except Exception as ex:
            code = getattr(ex, "code", None)
            print(path, type(ex), code, flush=True)
            if code in (400, 401, 403, 429):
                raise SystemExit("API unavailable")
            time.sleep(2**attempt)
    raise SystemExit("Incomplete metadata")


def group(g):
    field, epoch, year, first, last = g
    for page in range(
        first, min(last, (14 if epoch else 35) if field in (4, 9) else (7 if epoch else 17)) + 1
    ):
        rows = fetch(
            root / f"{field}-{epoch}-{page:02}.json",
            f"primary_topic.field.id:{FIELDS[field]},type:article,has_pmcid:true,is_oa:true,language:en,publication_year:{year}",
            page,
        )
        print(
            field,
            epoch,
            page,
            len(rows),
            Counter(x["subfield"] for x in rows).most_common(6),
            flush=True,
        )
        if len(rows) < 90:
            break


if __name__ == "__main__":
    root = Path(sys.argv[1]) / "metadata"
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                group,
                [
                    (f, e, y, int(sys.argv[2]), int(sys.argv[3]))
                    for e, y in enumerate(["2017-2021", "2022-2024"])
                    for f in range(10)
                ],
            )
        )
