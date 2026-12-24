"""Open test labels only after training and MDL selection."""

import sys, time, csv, json, struct, subprocess, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from model import Graph, Arithmetic, levels, probs
from codec import raw_layout


def metrics(w, targets):
    # Scores zero only for known neighbours, self or excluded candidates.
    assert np.all(w[targets] > 0)
    best = w[targets].max()
    before = int((w > best).sum())
    tie = int((w == best).sum())
    nt = int((w[targets] == best).sum())
    # Expected reciprocal rank of first positive, under a uniform tie order.
    k = np.arange(tie - nt + 1)
    survive = np.r_[1.0, np.cumprod(1 - nt / (tie - k[:-1]))]
    mrr = (survive * nt / (tie - k) / (before + 1 + k)).sum()
    threshold = np.partition(w, -10)[-10]
    share = (10 - (w > threshold).sum()) / (w == threshold).sum()
    rec = (w[targets] > threshold).mean() + share * (w[targets] == threshold).mean()
    bits = np.log2(w.sum() / w[targets]).mean()
    return np.array([rec, mrr, bits])


def metric_test():
    # For one correct choice among 20 tied documents, recall@10 = 1/2.
    v = metrics(np.ones(20), [3])
    assert np.allclose(v, [0.5, (1 / np.arange(1, 21)).mean(), np.log2(20)])
    assert np.allclose(metrics(np.array([1, 1] + [0] * 10), [0, 1]), [1, 1, 1])


def metal(d, g, q, local, a, x):
    t = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=d) as folder:
        src = Path(folder) / "queries"
        dst = Path(folder) / "weights"
        positions = np.zeros((g.n, 4), "<f4")
        positions[:, 3] = g.deg
        if x is not None:
            positions[g.active, : x.shape[1]] = x
        addr = a.all if a else np.zeros((g.n, 2), "<u4")
        w = np.asarray(a.w if a else [1], "<f4")
        mask = np.zeros((len(q), g.n), "u1")
        for row, i in enumerate(q):
            if local[i] >= 0:
                mask[row, g.active] = g.edges[local[i]]
        with src.open("wb") as f:
            f.write(struct.pack("<4I", g.n, a.mode if a else 0, len(w) - 1, len(q)))
            for v in [positions, addr, w, q.astype("<u4"), mask]:
                v.tofile(f)
        seconds = float(subprocess.check_output([d / "predict", src, dst]))
        pred = np.fromfile(dst, "<f4").reshape(len(q), g.n)
        assert np.isfinite(pred).all() and np.max(abs(pred.sum(axis=1) - 1)) < 1.0e-5
        return pred, seconds, time.perf_counter() - t


def assess(d):
    metric_test()
    g = Graph(d)
    n = g.n
    act = g.active
    e = np.loadtxt(d / "test.tsv", dtype=int, ndmin=2)
    local = np.full(n, -1, dtype=int)
    local[act] = np.arange(len(act))
    target = defaultdict(list)
    for i, j in e:
        assert i != j and (min(local[i], local[j]) < 0 or not g.edges[local[i], local[j]])
        target[i].append(j)
    q = np.array(sorted(target))
    arms = {
        "plain": (None, "plain", 3),
        "textPlain": ("text", "plain", 3),
        "degree": (None, None, 0),
        "mera2": (None, "mera2", 3),
        "hierarchy": ("graph", "hierarchy", 3),
        "graphOnly": ("graph", "graph", 3),
        "unified": ("text", "text", 3),
        "textT": ("text", None, 0),
        "graphT": ("graph", None, 0),
        "textZ": (None, "text", 3),
        "hierarchyZ": (None, "hierarchy", 3),
        "graphMera": ("graph", "mera2", 3),
        "textMera": ("text", "mera2", 3),
        "textHierarchy": ("text", "hierarchy", 3),
        "unified1": ("text", "text", 1),
        "unified2": ("text", "text", 2),
    }
    choices = json.loads((d / "choices.json").read_text())
    table = defaultdict(list)
    seeds = []
    for seed in [42, 43, 44]:
        trees = {k: Arithmetic(g, seed, k) for k in ["text", "graph"]}
        choice = next(z["best"] for z in choices if z["seed"] == seed)
        arms["auto"] = (
            "text" if "T" in choice else None,
            "text" if "Z" in choice else None,
            int(choice[-1]) if "Z" in choice else 0,
        )
        for name, (kind, layout, dim) in arms.items():
            t = time.perf_counter()
            a = trees.get(kind)
            weights = np.tile(g.deg + 0.5, (len(q), 1))
            if a is not None:
                depth = levels(a.all[q], a.all, a.mode, a.cap)
                mul = a.w[depth]
                if not a.mode:
                    # Missing graph addresses carry no affinity information.
                    mul[:, local < 0] = 1.0
                    mul[local[q] < 0, :] = 1.0
                weights *= mul
            weights[np.arange(len(q)), q] = 0
            pos = None
            if layout:
                pos = raw_layout(g, seed, layout, dim)
                base = a.base if a is not None else g.unweighted
                active_prob = probs(base, pos)
            allrows = []
            warm = []
            cold = []
            for ix, i in enumerate(q):
                w = weights[ix]
                u = local[i]
                if u >= 0:
                    if layout:
                        # Keep total prior mass of active candidates equal across layouts.
                        w[act] = active_prob[u] * w[act].sum()
                    w[act[g.edges[u].astype(bool)]] = 0
                allrows.append(metrics(w, target[i]))
                good = [local[j] for j in target[i] if u >= 0 and local[j] >= 0]
                if good:
                    warm.append(metrics(w[act], good))
                missing = [j for j in target[i] if u < 0 or local[j] < 0]
                if missing:
                    cold.append(metrics(w, missing))
            cpu = time.perf_counter() - t
            pred, seconds, wall = metal(d, g, q, local, a, pos)
            weights /= weights.sum(axis=1, keepdims=True)
            err = float(np.max(abs(weights - pred)))
            assert err < 1.0e-5, (name, err)
            info = dict(
                seed=seed,
                model=name,
                seconds=cpu,
                gpu_score_seconds=seconds,
                score_wall=wall,
                probability_error=err,
            )
            for subset, z in [("all", allrows), ("warm", warm), ("cold", cold)]:
                z = np.asarray(z)
                table[subset, name].append(z)
                info[subset + "_sources"] = len(z)
                for label, val in zip(["recall10", "mrr", "bits"], z.mean(axis=0)):
                    info[subset + "_" + label] = val
            seeds.append(info)
            print(seed, name, info["all_recall10"], info["all_mrr"], info["all_bits"], flush=True)
    with (d / "metrics.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=seeds[0], lineterminator="\n")
        w.writeheader()
        w.writerows(seeds)
    rng = np.random.default_rng(7301)
    report = {}
    for subset in ["all", "warm", "cold"]:
        avg = {name: np.mean(table[subset, name], axis=0) for name in arms}
        m = len(avg["unified"])
        boot = rng.integers(m, size=(3000, m))
        parts = dict(sources=m, average={k: v.mean(axis=0).tolist() for k, v in avg.items()})
        for k in [
            "mera2",
            "hierarchy",
            "graphOnly",
            "textT",
            "textMera",
            "textHierarchy",
            "plain",
            "textPlain",
            "textZ",
        ]:
            delta = avg["unified"] - avg[k]
            samples = delta[boot].mean(axis=1)
            parts["minus_" + k] = dict(
                delta=delta.mean(axis=0).tolist(),
                ci=np.percentile(samples, [2.5, 97.5], axis=0).tolist(),
            )
        report[subset] = parts
        for k in ["mera2", "hierarchy", "unified"]:
            delta = avg["auto"] - avg[k]
            samples = delta[boot].mean(axis=1)
            parts["auto_minus_" + k] = dict(
                delta=delta.mean(axis=0).tolist(),
                ci=np.percentile(samples, [2.5, 97.5], axis=0).tolist(),
            )
    (d / "bootstrap.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    assess(Path(sys.argv[1]))
