"""Create a small, public result bundle. No original text or compiled models."""

import sys, csv, hashlib, platform
from pathlib import Path
from statistics import mean, median
import numpy as np
import scipy, zstandard
from setup_data import save, SEEDS
from arms import read, ARMS


def copy(src, dest):
    dest.write_text(src.read_text().rstrip() + "\n")


def summary(root):
    out = root / "results"
    out.mkdir(exist_ok=True)
    corpus = root / "corpus"
    for file in ("ids.txt", "directed.tsv", "tree.json", "content.json"):
        copy(corpus / file, out / file)
    for file in ("new.json", "body_cost.json"):
        copy(root / file, out / file)
    details = read(corpus / "corpus.json")
    # Drop the superseded split counts from the original corpus builder.
    metadata = {
        k: details[k]
        for k in (
            "n",
            "reference_sections",
            "explicit_ids",
            "newer_excluded",
            "directed",
            "undirected",
            "manifest_sha",
            "clean_bytes",
            "seconds",
        )
    }
    metadata.update(
        system=platform.mac_ver()[0],
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        zstd=zstandard.ZSTD_VERSION,
    )
    save(out / "source.json", metadata)
    for split in ("random", "time"):
        d = root / split
        dest = out / split
        dest.mkdir(exist_ok=True)
        for file in (
            "arcs.tsv",
            "test.tsv",
            "split.json",
            "selection.json",
            "fits.json",
            "metrics.csv",
            "bootstrap.json",
            "storage.json",
            "bodies.json",
        ):
            copy(d / file, dest / file)
        timing = []
        traces = []
        for seed in SEEDS:
            folder = d / str(seed)
            old = read(folder / "text.json")
            base = read(folder / "baseline.json")
            timing.append(dict(seed=seed, baseline=base, original=old))
            for trace in sorted(folder.glob("*.csv")):
                if trace.name == "trace.csv":
                    continue
                with trace.open() as f:
                    for row in csv.DictReader(f):
                        traces.append(
                            [seed, trace.stem, *[row[k] for k in ("iter", "nats", "kl", "step")]]
                        )
        save(dest / "baseline.json", timing)
        with (dest / "trace.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["seed", "run", "iteration", "nats", "kl", "step"])
            writer.writerows(traces)
        with (d / "metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        body = read(d / "bodies.json")
        graph = read(d / "storage.json")
        fits = read(d / "fits.json")
        sel = read(d / "selection.json")
        h, k = sel["depth"], sel["dim"]
        run = {}
        for kind, depth in [("D", 0), ("E", h)]:
            part = [v for v in fits if v["dim"] == k and v["depth"] == depth]
            assert len(part) == 3
            run[kind] = dict(
                wall=median(v["wall"] + v["tree"] for v in part),
                gpu=median(v["gpu"] for v in part),
                bytes=part[0]["bytes"],
                prior=part[0]["tree"],
            )
        run["B"] = dict(
            wall=median(v["original"]["setup"] + v["original"]["dim"]["3"]["wall"] for v in timing),
            gpu=median(v["original"]["dim"]["3"]["gpu"] for v in timing),
        )
        run["mera2"] = dict(wall=median(v["baseline"]["mera2"] for v in timing))
        run["hierarchy"] = dict(
            wall=median(v["baseline"]["tree"] + v["baseline"]["hierarchy"] for v in timing)
        )
        for name in ARMS[:8]:
            row = run.setdefault(name, {})
            for key in ["score_gpu", "score_wall", "score_bytes"]:
                row[key] = median(float(v[key]) for v in rows if v["model"] == name)
        stats = read(d / "bootstrap.json")["all"]["means"]

        def avg(data, key):
            return {
                name: mean(float(z[key]) for z in data if z["model"] == name)
                for name in dict.fromkeys(v["model"] for v in data)
            }

        table = dict(
            macro_bits={k: v["bits"] for k, v in stats.items()},
            micro_bits=avg(rows, "event_bits"),
            conditional=avg(rows, "bytes"),
            conditional_payload=avg(rows, "payload"),
            graph=avg(graph, "bytes"),
            graph_payload=avg(graph, "payload"),
            body=avg(body, "bytes"),
        )
        for values in table.values():
            values.update(
                T_given_Z=values["D"] - values["E"],
                Z_given_T=values["C"] - values["E"],
                fixed_T_given_Z=values["Z"] - values["E"],
                joint=values["A"] - values["E"],
            )
        validate = dict(
            max_probability_error=max(float(v["score_error"]) for v in rows),
            max_direction_error=max(v["step_error"] for v in fits),
            max_nll_error=max(v["nll_error"] for v in fits),
        )
        select = {}
        for v in sel["records"]:
            key = f"h{v['depth']}d{v['dim']}"
            rec = select.setdefault(key, [0, 0])
            rec[0] += v["bits"]
            rec[1] += v["events"]
        select = {key: cost / n for key, (cost, n) in select.items()}
        report = dict(
            split=read(d / "split.json"),
            device=fits[0]["device"],
            tuning_seconds=sel["seconds"],
            inner_bits=select,
            best=min(select, key=select.get),
            timing=run,
            quality=stats,
            validation=validate,
            costs=table,
        )
        save(dest / "report.json", report)
        print(split, report["best"], validate)
    (out / "SHA256SUMS").write_text(
        "".join(
            hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f.relative_to(out)) + "\n"
            for f in sorted(out.rglob("*"))
            if f.is_file() and f.name != "SHA256SUMS"
        )
    )


if __name__ == "__main__":
    summary(Path(sys.argv[1]))
