"""Attach verified, per-citation predictions to an existing arXiv viewer bundle."""

import sys, json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "tensor"))
from family import load, Tree, Features, counts, checkpoint, prior, SEEDS
from paths import Routes, reference
from pack import quant


def read(path):
    return json.loads(path.read_text())


def prediction(p, q, rows, y, score):
    thresholds = np.partition(p, -10, axis=1)[:, -10]
    frac = (10 - (p > thresholds[:, None]).sum(1)) / (p == thresholds[:, None]).sum(1)
    actual = p[rows, y[:, 1]]
    cut = thresholds[rows]
    credit = (actual > cut).astype(float) + (actual == cut) * frac[rows]
    recall = (np.bincount(rows, weights=credit) / np.bincount(rows)).mean()
    assert abs(recall - score["r10"]) < 1e-8
    assert abs(-np.log2(actual).mean() - score["event_bits"]) < 1e-8
    # Keep a stable sample of ten for display. Fractional scores use the entire tie.
    top = {}
    for src, w, bar in zip(q, p, thresholds):
        best = np.flatnonzero(w > bar)
        ties = np.flatnonzero(w == bar)
        ids = np.r_[best[np.argsort(-w[best], kind="stable")], ties[: 10 - len(best)]]
        top[int(src)] = [[int(j), float(f"{w[j]:.5g}")] for j in ids]
    return dict(
        credit=credit.round(7).tolist(),
        r10=recall,
        top=top,
        loss=(-np.log2(actual)).round(3).tolist(),
    )


def build(root, folder):
    o = root / "base"
    legacy = read(folder / "map.json")
    assert [p[0] for p in legacy["papers"]] == (o / "corpus/ids.txt").read_text().splitlines()
    output = {}
    for part in ("random", "time", "strict/time"):
        tag = part.split("/")[0]
        d = o / part
        g, h, k = load(d)
        X = counts(o, part)
        tr = Tree(g, h)
        power = read(d / "step.json")["power"]
        y = np.loadtxt(d / "test.tsv", int)
        q, rows = np.unique(y[:, 0], return_inverse=True)
        rows = rows.ravel()
        mask = g.mask(q)
        routes = Routes(tr, q, mask)
        stats = read(root / "results" / (tag + ".json"))
        plan = stats["plan"]
        new = read(root / part / "scores.json")["results"]
        old = read(d / "benchmark.json")["results"]
        lookup = {(r["seed"], r["model"]): r for r in new + old}
        # Keep the selected prior and all matched text ablations in one map.
        keys = [f"G{i}" for i in range(6)] + list(
            dict.fromkeys(
                plan[v]
                for v in (
                    "auto",
                    "text",
                    "space",
                    "address",
                    "fixed_dimension",
                    "matched_top",
                    "fixed_order",
                    "rank1",
                )
            )
        )
        paths = [
            "".join(str(1 + ((int(code) >> (2 * i)) & 3)) for i in range(min(int(depth), h)))
            for code, depth in g.addr
        ]
        if tag != "strict":
            assert legacy[tag]["test"] == y.tolist() and legacy[tag]["train"] == g.arcs.tolist()
            assert legacy[tag]["paths"] == paths
        info = output[tag] = dict(
            train=g.arcs.tolist(),
            test=y.tolist(),
            paths=paths,
            depth=h,
            dim=k,
            scores={key: stats["models"][key] for key in keys},
            seeds={},
            plan=plan,
            queries=len(q),
        )
        fixed = {}
        for seed in SEEDS:
            x = checkpoint(d, seed, h, k)
            info["seeds"][seed] = runs = {}
            runs["G0"] = {"points": quant(x)}
            if tag != "strict":
                assert runs["G0"]["points"] == legacy[tag]["seeds"][str(seed)]["E"]["points"]
            for key in keys:
                score = lookup[seed, key]
                if key not in fixed:
                    if key.startswith("G"):
                        p = reference(tr, x, q, mask, routes, key, power)
                    else:
                        a, b = key.split("-")
                        B = prior(g, q, a, h, x)
                        p = B if b == "none" else Features(X, g, b).cpu(B, q)
                    rec = prediction(p, q, rows, y, score)
                    if key[0] not in "GE":
                        fixed[key] = rec
                    del p
                else:
                    rec = fixed[key]
                    assert abs(rec["r10"] - score["r10"]) < 1e-8
                runs.setdefault(key, {}).update(rec)
            print(tag, seed, len(keys), plan["auto"], flush=True)
    tmp = folder / "tensor.json.tmp"
    tmp.write_text(json.dumps(output, separators=(",", ":")))
    tmp.replace(folder / "tensor.json")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
