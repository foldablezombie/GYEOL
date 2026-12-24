"""Canonical text streams and reference-only labels for the repository transfer test."""

from pathlib import Path
import gzip, sys, json, hashlib, re, zlib, unicodedata, struct
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET
from urllib.parse import unquote
from data_n import frames, put
from prepare import clean

NAMES = ["arXiv", "PMC", "peS2o", "ACL-OCL", "DHQ·Janeway"]
SIZE = [10000, 12000, 12000, 3000, 3000]
YEAR = 2017


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s or "").lower() if c.isalnum())


def doi(s):
    f = re.search(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", unquote(s or "").lower())
    if not f:
        return ""
    return re.sub(r"(?:\.pdf|/pdf|/full|/abstract|\.full|/epdf)+$", "", f[0].rstrip(".,;/"))


def papers(h):
    d = zlib.decompressobj(31)
    b = b""
    for j in range(10000):
        path = h / ("pe/%04d" % j)
        if not path.exists():
            break
        data = path.read_bytes()
        while data:
            lines = (b + d.decompress(data)).split(b"\n")
            b = lines.pop()
            for s in lines:
                x = json.loads(s)
                m = x["metadata"]
                src = str(m["pdf_src"])
                if src.lower() in {"pubmedcentral", "arxiv", "acl"}:
                    continue
                text = x["text"]
                title = text.split("\n", 1)[0]
                if not 5 <= len(title) <= 1000:
                    continue
                raw = text.encode()
                body = re.split(r"(?im)^\s*(?:references|bibliography)\s*$", text, 1)[0]
                yield dict(
                    uid="S2:" + x["id"],
                    source=src,
                    title=title,
                    year=m["year"],
                    doi=doi(m["oa_url"]),
                ), raw, body
            data = d.unused_data
            if data:
                d = zlib.decompressobj(31)


def acl(h):
    for f in sorted((h / "acl").glob("*")):
        a = json.loads(gzip.decompress(f.read_bytes()))
        x = a["pdf_parse"]
        key = f.name
        year = 2000 + int(key[1:3]) if key[0] in "DP" else int(key[:4])

        def text(k):
            return "\n".join(y["text"] for y in x[k])

        body = text("body_text")
        title = a.get("title") or ""
        refs = [y.get("title") or "" for y in x["bib_entries"].values()]
        raw = "\n".join([title, text("abstract"), body, text("back_matter"), *refs]).encode()
        yield dict(
            uid="ACL:" + key,
            year=year,
            title=title,
            doi=("10.3115" if year < 2015 else "10.18653") + "/v1/" + key.lower(),
            bib=refs,
        ), raw, body


def journals(h):
    def text(el):
        return " ".join("".join(el.itertext()).split()) if el is not None else ""

    for kind in ["dhq", "jan"]:
        for f in sorted((h / kind).glob("*")):
            try:
                x = ET.fromstring(gzip.decompress(f.read_bytes()))
            except ET.ParseError:
                continue
            for el in x.iter():
                el.tag = el.tag.split("}")[-1]
            if kind == "dhq":
                if int(f.name) >= 900000:
                    continue
                if text(x.find(".//articleType")) not in {"article", "case study", "field report"}:
                    continue
                hd = x.find("teiHeader/fileDesc")
                if hd is None:
                    continue
                title = text(hd.find("titleStmt/title"))
                dat = hd.find("publicationStmt/date")
                if dat is None:
                    continue
                year = (dat.get("when") or text(dat))[:4]
                d = text(hd.find(".//idno[@type='DOI']"))
                body = x.find("text/body")
                back = x.find("text/back")
                refs = [text(v) for v in x.findall("text/back//title")]
            else:
                if x.get("article-type") not in {"research-article", "review-article"}:
                    continue
                hd = x.find("front/article-meta")
                if hd is None:
                    continue
                title = text(hd.find("title-group/article-title"))
                year = text(hd.find("pub-date/year"))
                d = text(hd.find("article-id[@pub-id-type='doi']"))
                body = x.find("body")
                back = x.find("back")
                refs = [text(v) for v in x.findall("back//article-title")]
            if not year.isdigit() or not title or title == "An Article Title":
                continue
            bodytext = text(body)
            raw = "\n".join([title, text(hd.find(".//abstract")), bodytext, text(back)]).encode()
            yield dict(
                uid=kind + ":" + f.name, year=int(year), title=title, doi=doi(d), bib=refs
            ), raw, bodytext


def legacy(h):
    t = h.parent / "arxiv-t1/base/strict/time"
    ids = (t / "ids.txt").read_text().split()
    titles = {
        k: t for k, _, t, _ in json.loads((h.parent / "arxiv-pred/viewer/papers.json").read_bytes())
    }
    arcs = defaultdict(set)
    for row in (t.parents[1] / "corpus/directed.tsv").read_text().splitlines():
        u, v = map(int, row.split())
        arcs[u].add(ids[v])
    n = h.parent / "arxiv-n1"
    for j, (key, raw, body) in enumerate(zip(ids, frames(n / "raw"), frames(n / "input"))):
        title = titles[key]
        yield dict(
            uid="ax:" + key,
            year=2000 + int(key[:2]),
            title=title,
            doi="10.48550/arxiv." + key,
            ax=sorted(arcs[j]),
        ), raw, body.decode()


def pmc(h):
    b = h.parent / "oa-o1"
    edges = {
        r["id"]: r["refs"]
        for f in (b / "accepted").glob("*.json")
        for r in json.loads(f.read_bytes())
    }
    for r, raw in zip(json.loads((b / "rows.json").read_bytes()), frames(b / "raw")):
        body = json.loads(gzip.decompress((b / "articles" / (r["pmc"] + ".json.gz")).read_bytes()))[
            "body"
        ]
        assert hashlib.sha256(body.encode()).hexdigest() == r["digest"]
        yield dict(
            uid=r["pmc"],
            title=r["title"],
            doi=doi(r["doi"]),
            year=int(r["publication_date"][:4]),
            oa=r["id"],
            refs=edges[r["id"]],
        ), raw, body


def new(h, g):
    for row, raw, body in [papers, acl, journals][g - 2](h):
        if (
            not row["year"]
            or not 1900 <= row["year"] <= 2026
            or len(body) < 6000
            or len(norm(row["title"])) < 5
        ):
            continue
        if re.match(r"^(proceedings of the |preface\b|editorial\b)", row["title"], re.I):
            continue
        yield row, raw, body


def available(h, fetch):
    requested = set()
    for f in (h / "crossref").glob("*.gz"):
        requested.update(json.loads(gzip.decompress(f.read_bytes()))[0])
    for g in [2, 3, 4]:
        docs = [r for r, _, _ in new(h, g)]
        keys = sorted(
            {x["doi"] for x in docs if re.fullmatch(r"10\.\d{4,9}/[-._()/a-z0-9]+", x["doi"])}
            - requested
        )
        print(
            g,
            len(docs),
            sum(x["year"] <= YEAR for x in docs),
            len(keys),
            Counter(x["uid"].split("_")[0].split(":")[0] for x in docs),
            flush=True,
        )
        if fetch:
            from links import lookup

            lookup(h, keys, "extra" + str(g))


def matches(h):
    bydoi = {}
    bytitle = {}
    batches = {}
    for f in sorted((h / "crossref").glob("*.gz")):
        keys, rows = json.loads(gzip.decompress(f.read_bytes()))
        for x in rows:
            if x["doi"]:
                bydoi[x["doi"]] = x
            name = norm(x["title"])
            if len(name) >= 18:
                bytitle[name] = x
        if f.name.startswith("arxiv"):
            for k in keys:
                batches[k] = rows

    def attach(r):
        key = r["doi"]
        title = norm(r["title"])
        x = bydoi.get(key) or (
            bytitle.get(title) if key not in batches or bytitle.get(title) in batches[key] else None
        )
        if not x and key in batches:
            possible = [
                v for v in batches[key] if len(norm(v["title"])) >= 22 and norm(v["title"]) in title
            ]
            if len(possible) == 1:
                x = possible[0]
        if x:
            r.update(oa=x["id"], refs=x["refs"], canonical=x["doi"])

    return attach


def build(h):
    attach = matches(h)
    rows = []
    seen = set()
    dups = Counter()
    frozen = h / "frozen.tsv"
    selected = (
        {r.split("\t")[0]: r.split("\t")[4] for r in frozen.read_text().splitlines()[1:]}
        if frozen.exists()
        else {}
    )
    with (h / "spool").open("wb") as f:
        for g, count in enumerate(SIZE):
            stream = [legacy, pmc][g](h) if g < 2 else new(h, g)
            num = 0
            for r, raw, body in stream:
                if selected and r["uid"] not in selected:
                    continue
                if g != 1:
                    attach(r)
                digest = hashlib.sha256(raw).hexdigest()
                if selected:
                    assert selected[r["uid"]] == digest
                keys = {digest, r["doi"], r.get("canonical"), r.get("oa"), r["uid"]}
                title = norm(r["title"])
                if title:
                    keys.add(title)
                keys -= {"", None}
                if keys & seen:
                    dups[g] += 1
                    if g >= 2:
                        continue
                x = clean(body).encode()
                if g >= 2 and len(x) < 4000:
                    continue
                keys.add(hashlib.sha256(x).digest())
                if g >= 2 and keys & seen:
                    continue
                seen.update(keys)
                assert len(x) > 0 and len(raw) > 0
                r.update(g=g, offset=f.tell(), sha=digest)
                put(f, raw)
                put(f, x)
                rows.append(r)
                num += 1
                if num == count:
                    break
            print("accepted", g, num, "duplicates", dups[g], flush=True)
            assert num == count
    rows.sort(key=lambda r: r["year"] > YEAR)
    p = sum(r["year"] <= YEAR for r in rows)
    assert len({r["sha"] for r in rows}) == len(rows) == 40000
    idx = defaultdict(list)
    for i, r in enumerate(rows[:p]):
        for k in (r.get("oa"), r["uid"], norm(r["title"])):
            if k:
                idx[k].append(i)
    # Do not credit retrieval or suffix coding for possible reprints.
    known = {
        k
        for r in rows[:p]
        for k in [r.get("oa"), r.get("canonical"), r.get("doi"), norm(r["title"])]
    } - {None, ""}
    for r in rows[p:]:
        r["repeat"] = bool(
            known.intersection([r.get("oa"), r.get("canonical"), r.get("doi"), norm(r["title"])])
        )

    def read(f):
        return f.read(struct.unpack("<I", f.read(4))[0])

    with (h / "spool").open("rb") as f, (h / "raw").open("wb") as raw, (h / "prefix").open(
        "wb"
    ) as pre, (h / "future").open("wb") as future:
        for i, r in enumerate(rows):
            keys = (
                r.pop("refs", [])
                + ["ax:" + k for k in r.pop("ax", [])]
                + [norm(k) for k in r.pop("bib", []) if len(norm(k)) >= 20]
            )
            r["target"] = sorted(
                {
                    idx[k][0]
                    for k in keys
                    if len(idx[k]) == 1
                    and idx[k][0] != i
                    and rows[idx[k][0]].get("oa", "a") != r.get("oa", "b")
                    and norm(rows[idx[k][0]]["title"]) != norm(r["title"])
                }
            )
            f.seek(r.pop("offset"))
            put(raw, read(f))
            x = read(f)
            if i >= p:
                cut = len(x) * 3 // 4
                put(future, x[cut:])
                x = x[:cut]
            put(pre, x)
    (h / "spool").unlink()
    if selected and (h / "targets.tsv").exists():
        frozen_rows = [line.split("\t") for line in frozen.read_text().splitlines()[1:]]
        assert [r["uid"] for r in rows] == [v[0] for v in frozen_rows]
        for r, v in zip(rows, frozen_rows):
            if v[3]:
                r["oa"] = v[3]
            else:
                r.pop("oa", None)
            r["target"] = []
            r["repeat"] = v[5] == "archive_only"
        for edge in (h / "targets.tsv").read_text().splitlines()[1:]:
            i, j = map(int, edge.split())
            assert p <= i < len(rows) and 0 <= j < p
            rows[i]["target"].append(j)
    (h / "rows.json").write_text(json.dumps(rows))
    for g in range(5):
        test = [r for r in rows[p:] if r["g"] == g]
        print(
            g,
            "train",
            SIZE[g] - len(test),
            "test",
            len(test),
            "OA",
            sum("oa" in r for r in test),
            "matched",
            sum(bool(r["target"]) for r in test),
            "edges",
            Counter(rows[j]["g"] for r in test for j in r["target"]),
        )


if __name__ == "__main__":
    h = Path(sys.argv[1])
    if len(sys.argv) > 2:
        available(h, sys.argv[2] == "fetch")
    else:
        build(h)
