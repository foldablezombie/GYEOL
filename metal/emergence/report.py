import base64, csv, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from citations import KEYS, HERE


def transfer_map(b):
    # Common text-only frame. Fit axes on past papers, then project the query prefixes.
    past = np.fromfile(b / "past", "u1").astype(bool)
    anchors = np.load(b / "calib.npy")
    scores = np.load(b / "input2.npy", mmap_mode="r")[-len(anchors) :].T.astype(float)
    scores[~past] = np.load(b / "unseen2.npy", mmap_mode="r")[:, anchors]
    scores[anchors, np.arange(len(anchors))] = 0
    scores /= np.maximum(scores.sum(1, keepdims=True), 1e-30)
    z = 2 * np.sqrt(scores)
    z -= z[past].mean(0)
    eig, v = np.linalg.eigh(z[past].T @ z[past])
    axes = v[:, -3:][:, ::-1]
    axes *= np.sign(axes[abs(axes).argmax(0), np.arange(3)])
    x = z @ axes
    x /= x[past].std(0)
    return base64.b64encode(np.rint(x * 30000 / np.abs(x).max()).astype("<i2").tobytes()).decode()


def main(b, v):
    def read(k):
        return json.loads((b / (k + ".json")).read_text())

    def save(file, x):
        file.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    a = {file.name.split(".")[0]: json.loads(file.read_text()) for file in b.glob("*.archive.json")}
    for k, row in a.items():
        assert (b / (k + ".arc")).stat().st_size == row["full_B"]
    c = read("cite")
    t = read("formula")
    field = read("field")
    ab = read("controls")
    ab["flat"] = read("flat")
    for r in ab["bench"].values():
        r["median_ms"] = np.median(r["trials"], axis=1).tolist()
        r["shared_wins"] = int((np.diff(r["trials"], axis=0) < 0).sum())
    gpu = [read("input" + str(i)) for i in range(7)]
    info = json.loads((HERE.parent / "activation/results/strict.json").read_text())
    sizes = {i: Counter() for i in range(1, 5)}
    for line in (b / "slots.tsv").open():
        fields = line.split()
        sizes[int(fields[0])][int(fields[3])] += 1
    slots = {
        i: dict(
            rules=sum(s.values()),
            cells=sum(k * n for k, n in s.items()),
            max=max(s),
            hist=dict(sorted(s.items())),
        )
        for i, s in sizes.items()
    }
    counts = sum(1 for l in (b / "grammar.tsv").open())
    rows = {}
    for k in KEYS:
        j = min(int(k[1]), 6)
        if k.startswith("M"):
            g = info["structure"][k]
            axes = g["axes"]
            active = g.get("active", g.get("leaves"))
        else:
            g = gpu[j]
            axes = g["input_dim"]
            active = g["used"]
        row = c["scores"][k]
        nomen = "n_retrieval_ms" if k.startswith("N") else "m_score_ms"
        rows[k] = dict(
            model=k,
            **a[k],
            **t[k],
            **{s: row[s] for s in ["archive_B", "event_bits", "r10", "mrr"]},
            axes=axes,
            active=active,
            n_retrieval_ms=None,
            m_score_ms=None
        )
        rows[k][nomen] = (
            (g["shared"] if k == "N7" else g)["ms"] if k.startswith("N") else row["gpu_ms"]
        )
        print(
            k,
            " ".join(
                str(round(rows[k][j], 6))
                for j in [
                    "ratio",
                    "full_B",
                    "net_suffix_B",
                    "formula_r10",
                    "hit10",
                    "r10",
                    "mrr",
                    "event_bits",
                    "archive_B",
                    "axes",
                    "active",
                ]
            ),
        )
    for i, j in [("M6", "M7"), ("N6", "N7")]:
        assert (b / (i + ".arc")).read_bytes() == (b / (j + ".arc")).read_bytes()
        assert np.array_equal(np.load(b / (i + ".eval.npy")), np.load(b / (j + ".eval.npy")))
    with (out / "strict.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows["N0"]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows.values())
    tests = read("maps")
    n = np.unique(np.array(tests["test"])[:, 0], return_counts=True)[1]
    rng = np.random.default_rng(7001)
    boot = rng.integers(len(n), size=(5000, len(n)))
    valid = np.load(b / "N0.eval.npy")[:, 3] > 0
    fboot = rng.integers(valid.sum(), size=(3000, valid.sum()))

    def ci(x):
        return np.percentile(x, [2.5, 97.5]).tolist()

    def compare(i, j):
        d = {}
        if i in c["scores"] and j in c["scores"]:
            x = np.load(b / (j + ".per.npy")) - np.load(b / (i + ".per.npy"))
            d.update(
                recall_pp=x[:, 0].mean() * 100,
                recall_ci=ci(100 * x[boot, 0].mean(1)),
                ideal_bits=float(-x[:, 2] @ n),
                citation_B=c["scores"][i]["archive_B"] - c["scores"][j]["archive_B"],
            )
        if i in a and j in a:
            d["raw_B"] = a[i]["full_B"] - a[j]["full_B"]
        if i in t and j in t:
            x, y = [np.load(b / (k + ".eval.npy")) for k in (i, j)]
            assert np.array_equal(x[:, 3], y[:, 3])
            delta = 100 * (y[valid, 2] - x[valid, 2]) / x[valid, 3]
            d.update(
                suffix_B=int((y[:, 1] - x[:, 1]).sum()),
                formula_pp=delta.mean(),
                formula_ci=ci(delta[fboot].mean(1)),
            )
        return d

    pairs = (
        list(zip(KEYS, KEYS[1:8]))
        + [(i, j) for i in ("M2", "M6") for j in ["N2", "N3", "N5", "N6"]]
        + [
            ("N4", "residual"),
            ("residual", "N5"),
            ("N5", "fisher"),
            ("fixed", "N6"),
            ("fisher", "N6"),
            ("N2random", "N2"),
            ("random", "N6"),
            ("N4", "N4four"),
            ("N4four", "N5"),
            ("N5one", "N5"),
            ("N6one", "N6"),
            ("M2four", "N6"),
            ("M6four", "N6"),
            ("N2four", "N6"),
            ("N4", "N6"),
        ]
    )
    changes = {i + "->" + j: compare(i, j) for i, j in pairs}
    report = dict(
        rows=rows,
        slots=slots,
        rules=counts,
        contrasts=changes,
        controls=ab,
        field=field,
        gpu=gpu,
        archives=a,
        transfer=t,
        citation=c,
    )
    save(out / "results.json", report)
    posts = np.flatnonzero(~np.fromfile(b / "past", "u1").astype(bool))
    examples = {k: dict(zip(map(str, posts), np.load(b / (k + ".eval.npy")).tolist())) for k in KEYS}
    save(
        v / "emergence.json",
        dict(
            **tests,
            rows=rows,
            slots=slots,
            rules=counts,
            changes=changes,
            bench=ab["bench"],
            flat=ab["flat"],
            field=field,
            examples=examples,
            transferMap=transfer_map(b)
        ),
    )
    print("control", ab["unlabeled"], {i: r["median_ms"] for i, r in ab["bench"].items()})
    print("slots", [(k, r["rules"], r["cells"], r["max"]) for k, r in slots.items()])
    for k in ["M2->N2", "M6->N2", "N4four->N5", "M2->N3"]:
        print(k, changes[k])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
