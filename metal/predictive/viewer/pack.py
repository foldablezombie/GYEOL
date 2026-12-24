"""Build a portable data bundle for the project's WebGL2 renderer."""

import sys, json, gzip, re, csv, base64
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arms import Experiment, ARMS, read
from measure import predict
from setup_data import SEEDS


def papers(raw, ids):
    table = Path(__file__).resolve().parents[2] / "isomorphism/results/manifest.tsv"
    with table.open() as f:
        cats = {r["arxiv_id"]: r["category"] for r in csv.DictReader(f, delimiter="\t")}
    found = {}
    for line in gzip.open(raw / "0.gz"):
        record = json.loads(line)
        key = record["id"]
        if key not in cats:
            continue
        # Some converted preprints put the lab and report number above the title.
        text = record["text"].replace("\u200b", "").strip()
        for _ in range(3):
            prefix, sep, rest = text.partition("\n\n")
            if not sep or not re.match(
                r"EUROPEAN ORGANIZATION FOR NUCLEAR RESEARCH|Proceedings of the .*LHCP|"
                r"(?:CERN-|LHCb-(?:PAPER|PUB)|SNSN-|Nikhef-)|^[A-Z/-]+-\d[\d/-]*$",
                prefix.strip(),
            ):
                break
            text = rest.lstrip()
        heading = re.search(r"(?m)^# (?!#)", text[:1200])
        if heading:
            text = text[heading.end() :]
        title = re.split(r"\n\s*\n|111(?=[a-zA-Z†*])|††|\\thanks", text, 1)[0]
        title = " ".join(title.split()).strip("# *")
        title = re.sub(r"\\kern\s*[-\d.]+pt", "", title)
        if (
            len(title) < 6
            or title.lower()
            in {
                "abstract",
                "contents",
                "supplementary information",
                "category:",
                "diplomarbeit",
                "1\\. notation",
            }
            or title.startswith(("[table]", "[arabic]", ">", "##"))
            or len(title) > 310
            or "@" in title
            or "http" in title
        ):
            title = "arXiv " + key
        authors = " ".join(str(record.get("metadata", {}).get("authors") or "").split())
        found[key] = [key, cats[key], title, authors[:200] + ("…" if len(authors) > 200 else "")]
    assert len(found) == len(ids) == 10000
    return [found[k] for k in ids]


def quant(x):
    amp = np.max(np.abs(x))
    return base64.b64encode(np.rint(x / amp * 32767).astype("<i2").tobytes()).decode()


def build(root, src, folder):
    folder.mkdir(exist_ok=True)
    ids = (root / "corpus/ids.txt").read_text().splitlines()
    meta = papers(src, ids)
    (folder / "papers.json").write_text(json.dumps(meta, ensure_ascii=False))
    print("titles", sum(not t.startswith("arXiv ") for _, _, t, _ in meta), flush=True)
    data = {"papers": meta, "models": ARMS[:8]}
    for split in ("random", "time"):
        d = root / split
        e = Experiment(d)
        t = np.loadtxt(d / "test.tsv", int)
        q, row = np.unique(t[:, 0], return_inverse=True)
        addr = e.g.addr
        paths = [
            "".join(str(1 + ((int(code) >> (2 * k)) & 3)) for k in range(min(int(depth), e.h)))
            for code, depth in addr
        ]
        o = data[split] = dict(
            train=e.g.arcs.tolist(),
            test=t.tolist(),
            paths=paths,
            scores=(
                read(d / "report.json")["quality"]
                if (d / "report.json").exists()
                else read(d / "bootstrap.json")["all"]["means"]
            ),
            depth=e.h,
            dim=e.dim,
            seeds={},
        )
        with (d / "metrics.csv").open() as f:
            stats = {(int(z["seed"]), z["model"]): z for z in csv.DictReader(f)}
        for seed in SEEDS:
            runs = o["seeds"][seed] = {}
            for name in ARMS[:8]:
                _, x = e.get(seed, name)
                p, _ = predict(e, seed, name, q, False)
                thresholds = np.partition(p, -10, axis=1)[:, -10]
                frac = (10 - (p > thresholds[:, None]).sum(1)) / (p == thresholds[:, None]).sum(1)
                sc = p[row, t[:, 1]]
                cut = thresholds[row]
                credit = (sc > cut).astype(float) + (sc == cut) * frac[row]
                recall = (np.bincount(row, weights=credit) / np.bincount(row)).mean()
                record = stats[seed, name]
                assert abs(recall - float(record["all_r10"])) < 1.0e-8, (name, recall)
                runs[name] = dict(
                    points=quant(x) if name not in ("A", "C") else None,
                    credit=np.round(credit, 7).tolist(),
                    r10=recall,
                    mrr=float(record["all_mrr"]),
                    bits=float(record["all_bits"]),
                )
                print(split, seed, name, round(recall * 100, 2), flush=True)
    (folder / "map.json").write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
