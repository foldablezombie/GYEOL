"""Strict temporal split. Author metadata, back matter and reference identifiers never enter retrieval."""

from pathlib import Path
import sys, json, gzip, re, hashlib, struct, time
import numpy as np
from data_n import frames, put

ROOT = Path(__file__).resolve().parent
names = ["수학·물리", "화학·생물", "의학", "컴퓨터·공학", "경제·사회", "인문·예술"]


def clean(body):
    return re.sub(
        r"https?://\S+|\b(?:10\.\d{4,9}/\S+|PMC\d+|W\d{7,}|arxiv:\S+)|\[[\d, –\-;]+\]",
        " ",
        body,
        flags=re.I,
    )


def prepare(b):
    rows = []
    for f in sorted((b / "accepted").glob("*.json")):
        rows.extend(json.loads(f.read_bytes()))
    rows.sort(key=lambda x: (x["epoch"], x["group"], x["id"]))
    for key in ("id", "pmc", "digest"):
        assert len(set(r[key] for r in rows)) == 12000
    assert (
        max(r["publication_date"] for r in rows[:9600])
        < "2022"
        <= min(r["publication_date"] for r in rows[9600:])
    )
    assert all(
        len([r for r in rows if (r["group"], r["epoch"]) == (g, e)]) == n
        for g in range(6)
        for e, n in enumerate((1600, 400))
    )
    idx = {r["id"]: i for i, r in enumerate(rows[:9600])}
    with (b / "raw").open("wb") as raw, (b / "body").open("wb") as body, (b / "future").open(
        "wb"
    ) as future:
        for r in rows:
            art = json.loads(
                gzip.decompress((b / "articles" / (r["pmc"] + ".json.gz")).read_bytes())
            )
            assert r["digest"] == hashlib.sha256(art["body"].encode()).hexdigest()
            r["journal"] = art["journal"]
            x = clean(art["body"]).encode()
            if r["epoch"]:
                cut = len(x) * 3 // 4
                put(future, x[cut:])
                x = x[:cut]
            put(raw, art["raw"].encode())
            put(body, x)
            r["target"] = sorted({idx[k] for k in r.pop("refs") if k in idx and k != r["id"]})
    (b / "rows.json").write_text(json.dumps(rows))
    for g in range(6):
        q = [r for r in rows[9600:] if r["group"] == g and r["target"]]
        print(g, len(q), sum(len(r["target"]) for r in q))
    with (b / "manifest.tsv").open("w") as f:
        print("work", "pmcid", "date", "group", "field", "body_sha256", sep="\t", file=f)
        for r in rows:
            print(
                r["id"],
                r["pmc"],
                r["publication_date"],
                r["group"],
                r["field"],
                r["digest"],
                sep="\t",
                file=f,
            )


def frozen(n, b):
    past = np.fromfile(n / "past", "u1")
    assert past.sum() == 8467
    for suffix, width in [("tok", 65536), ("auto", 473196)]:
        df = np.zeros(width, "i")
        mass = np.zeros(width, "d")
        for ok, x in zip(past, frames(n / ("input." + suffix))):
            if ok:
                j, c = np.unique(np.frombuffer(x, "<u4"), return_counts=True)
                if suffix == "auto":
                    j = j - 65536
                df[j] += 1
                mass[j] += c
        np.savez(b / (suffix + ".npz"), df=df, mass=mass)


if __name__ == "__main__":
    b = Path(sys.argv[1])
    if len(sys.argv) > 2:
        frozen(Path(sys.argv[2]), b)
    else:
        prepare(b)
