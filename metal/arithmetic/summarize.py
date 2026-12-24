"""Export shareable results only. Do not copy article bodies or environment files."""

import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from statistics import mean, median

import numpy as np
import scipy
import zstandard


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def contribution(rows):
    b = {k: mean(r[k] for r in rows) for k in ("0", "T", "Z", "TZ")}
    b.update(
        T_given_Z=b["Z"] - b["TZ"],
        Z_given_T=b["T"] - b["TZ"],
        total=b["0"] - b["TZ"],
        percent=100 * (1 - b["TZ"] / b["0"]),
    )
    return b


def export(d):
    out = d / "results"
    out.mkdir(exist_ok=True)
    for name in [
        "corpus.json",
        "content.json",
        "tree.json",
        "metrics.csv",
        "bootstrap.json",
        "choices.json",
        "body.json",
        "ids.txt",
        "train.tsv",
        "test.tsv",
    ]:
        source = d / name
        (out / name).write_text(source.read_text().rstrip() + "\n")
    seeds = ["42", "43", "44"]
    detail = {}
    traces = []
    for seed in seeds:
        folder = d / seed
        detail[seed] = {
            k: read(folder / (k + ".json")) for k in ("baseline", "text", "graph", "plain", "codec")
        }
        with (folder / "trace.csv").open() as f:
            detail[seed]["hierarchy"] = list(csv.DictReader(f))
        for kind in ("text", "graph", "plain"):
            for dim in detail[seed][kind]["dim"]:
                with (folder / (kind + dim + ".csv")).open() as f:
                    for row in csv.DictReader(f):
                        traces.append(dict(seed=seed, model=kind, dim=dim, **row))
    save(out / "runs.json", detail)
    with (out / "steps.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=traces[0], lineterminator="\n")
        w.writeheader()
        w.writerows(traces)
    with (out / "metrics.csv").open() as f:
        metrics = list(csv.DictReader(f))
    corpus = read(d / "corpus.json")
    train = np.loadtxt(d / "train.tsv", dtype=int)
    test = np.loadtxt(d / "test.tsv", dtype=int)
    assert len(train) == corpus["train"] and len(test) == corpus["test"]
    assert not set(map(tuple, train)).intersection(map(tuple, np.sort(test, axis=1)))
    assert len(set(map(tuple, train))) == len(train)
    assert len(set(map(tuple, test))) == len(test)
    assert len(set(test[:, 0])) == corpus["sources"]
    rows = list(detail.values())
    body = read(d / "body.json")
    choices = read(d / "choices.json")
    assert len(choices) == len(seeds)
    times = dict(
        prepare=corpus["seconds"],
        content=read(d / "content.json")["seconds"],
        tree=read(d / "tree.json")["seconds"],
        mera2=median(r["baseline"]["mera2"] for r in rows),
        hierarchy_with_tree=median(
            r["baseline"]["tree"] + r["baseline"]["hierarchy"] for r in rows
        ),
        body_sweep=body["seconds"],
        graph_codec_sweeps=sum(c["seconds"] for r in rows for c in r["codec"].values()),
    )
    for kind in ("text", "graph", "plain"):
        times[kind + "_3d"] = median(
            r[kind]["setup"]
            + r[kind]["dim"]["3"]["wall"]
            + (r["baseline"]["tree"] if kind == "graph" else 0)
            for r in rows
        )
        times[kind + "_3d_gpu"] = median(r[kind]["dim"]["3"]["gpu"] for r in rows)
        times[kind + "_all_dims"] = median(
            r[kind]["setup"]
            + sum(v["wall"] for v in r[kind]["dim"].values())
            + (r["baseline"]["tree"] if kind == "graph" else 0)
            for r in rows
        )
    for name in ["mera2", "hierarchy", "unified"]:
        for key in ("gpu_score_seconds", "score_wall", "seconds"):
            times[name + "_" + key] = median(float(r[key]) for r in metrics if r["model"] == name)
    all_dims = [
        v for r in rows for kind in ("text", "graph", "plain") for v in r[kind]["dim"].values()
    ]
    results = dict(
        device=rows[0]["text"]["dim"]["3"]["device"],
        system=platform.mac_ver()[0],
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        zstd=zstandard.ZSTD_VERSION,
        seconds=times,
        max_abs_error=dict(
            prob=max(float(r["probability_error"]) for r in metrics),
            nll_per_link=max(v["nll_error"] for v in all_dims),
            direction=max(v["step_error"] for v in all_dims),
        ),
        training_buffer_bytes=rows[0]["text"]["dim"]["3"]["bytes"],
        choices=[c["best"] for c in choices],
        mean_auto_bytes=mean(c["combined"][c["best"]] for c in choices),
        body={},
        graph={},
    )
    for name in rows[0]["codec"]:
        b = [r for r in body["rows"] if r["model"] == name and r["dim"] == 3]
        assert len(b) == 3
        s = [r["codec"][name] for r in rows]
        results["body"][name] = contribution([{k: r[k] for k in ["0", "T", "Z", "TZ"]} for r in b])
        results["graph"][name] = contribution(
            [{k: r["bytes"][k + "3" if "Z" in k else k] for k in ("0", "T", "Z", "TZ")} for r in s]
        )
        results["graph"][name]["payload"] = {
            k: mean(r["details"][k]["payload"] for r in s) for k in ("0", "T", "Z3", "TZ3")
        }
    for source in ("graph", "body"):
        table = results[source]
        table["refit"] = contribution(
            [
                {
                    "0": table["text"]["0"],
                    "T": table["text"]["T"],
                    "Z": table["plain"]["Z"],
                    "TZ": table["text"]["TZ"],
                }
            ]
        )
    save(out / "report.json", results)
    (out / "SHA256SUMS").write_text(
        "".join(
            hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n"
            for f in sorted(out.iterdir())
            if f.name != "SHA256SUMS"
        )
    )
    print(out / "report.json")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
