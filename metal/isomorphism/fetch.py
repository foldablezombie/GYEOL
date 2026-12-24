"""Fetch pinned public data. Parquet readers only fetch category and ID chunks."""

from pathlib import Path
import sys, subprocess as sp, hashlib, json, concurrent.futures as cf

pile = "common-pile/arxiv_papers"
meta = "bluuebunny/arxiv_metadata_by_year"
sha = {
    pile: "963fe980c55b353980653f1a27c1dc0c8a2d7058",
    meta: "d7ceec1703d28b48df136a85510c9ff501fda201",
}


def tree(name):
    base = (
        "https://huggingface.co/api/datasets/"
        + name
        + "/tree/"
        + sha[name]
        + ("/data" if name == meta else "")
    )
    return {
        r["path"]: r for r in json.loads(sp.check_output(["curl", "-fsSL", "--retry", "3", base]))
    }


def segment(name, path, i, j):
    url = "https://huggingface.co/datasets/" + name + "/resolve/" + sha[name] + "/" + path
    x = sp.check_output(
        ["curl", "--max-time", "240", "-fsSL", "--retry", "4", "-r", f"{i}-{j-1}", url]
    )
    if len(x) != j - i:
        raise ValueError((path, i, j, len(x)))
    return x


def papers(d, ids):
    files = tree(pile)
    for i in ids:
        path = f"{i:05}_arxiv-papers.jsonl.gz"
        h = files[path]
        url = "https://huggingface.co/datasets/" + pile + "/resolve/" + sha[pile] + "/" + path
        out = d / f"{i}.gz"
        if out.exists() and digest(out) == h["lfs"]["oid"]:
            continue
        length = h["size"]
        first = out.stat().st_size if out.exists() else 0
        if first >= length:
            raise ValueError("wrong archive hash")
        step = 16000000

        def chunk(b):
            end = min(b + step, length)
            dest = d / f"{i}-{b}.part"
            if not dest.exists() or dest.stat().st_size != end - b:
                sp.run(
                    [
                        "curl",
                        "-fsSL",
                        "--max-time",
                        "1800",
                        "--retry",
                        "4",
                        "-r",
                        f"{b}-{end-1}",
                        url,
                        "-o",
                        dest,
                    ],
                    check=True,
                )
            if dest.stat().st_size != end - b:
                raise ValueError("wrong size")
            return dest

        with cf.ThreadPoolExecutor(4) as pool:
            for piece in pool.map(chunk, range(first, length, step)):
                with out.open("ab") as f:
                    f.write(piece.read_bytes())
                piece.unlink()
                print(i, out.stat().st_size, length, flush=True)
        if digest(out) != h["lfs"]["oid"]:
            raise ValueError("wrong archive hash")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for v in iter(lambda: f.read(1024 * 1024), b""):
            h.update(v)
    return h.hexdigest()


def categories(d, years):
    import pyarrow.parquet as pq

    files = tree(meta)

    def get(yr):
        path = f"data/{yr:02}.parquet"
        size = files[path]["size"]
        out = d / f"category-{yr}.tsv"
        if out.exists():
            return
        footer = size - 65536
        tmp = d / f"sparse-{yr}.pq"
        with tmp.open("wb") as f:
            f.write(b"PAR1")
            f.seek(footer)
            f.write(segment(meta, path, footer, size))
        md = pq.ParquetFile(tmp).metadata
        with tmp.open("r+b") as f:
            for g in range(md.num_row_groups):
                group = md.row_group(g)
                for j in range(group.num_columns):
                    col = group.column(j)
                    if col.path_in_schema not in ("id", "categories"):
                        continue
                    start = col.dictionary_page_offset or col.data_page_offset
                    f.seek(start)
                    f.write(segment(meta, path, start, start + col.total_compressed_size))
        t = pq.read_table(tmp, columns=["id", "categories"]).to_pydict()
        with out.with_suffix(".part").open("w") as f:
            for i, c in zip(t["id"], t["categories"]):
                f.write(i + "\t" + c.split()[0] + "\n")
        out.with_suffix(".part").rename(out)
        tmp.unlink()
        print(yr, len(t["id"]), flush=True)

    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(get, years))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    d.mkdir(parents=True, exist_ok=True)
    if sys.argv[2] == "metadata":
        categories(d, range(7, 22))
    elif sys.argv[2] == "papers":
        papers(d, [int(i) for i in sys.argv[3:]])
    else:
        raise SystemExit("specify metadata or papers")
