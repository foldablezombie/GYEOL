"""Sensitivity to publication venue. Mask same-journal candidates before measuring recall."""

from pathlib import Path
import sys, json
import numpy as np
from prepare import ROOT, names, frames
from search import profile, top
from evaluate import P, MODELS
from report import writecsv


def check(b):
    papers = json.loads((b / "rows.json").read_bytes())
    journal = np.array([row["journal"].strip().casefold() for row in papers])
    assert all(journal)
    labels = np.unique(journal, return_inverse=True)[1]
    active = [
        (i - P, np.array([j for j in row["target"] if labels[i] != labels[j]], int))
        for i, row in enumerate(papers)
        if i >= P
    ]
    active = [(i, t) for i, t in active if len(t)]
    x = np.stack([profile(a) for a in frames(b / "all/input")])
    table = []
    for tag in ["S"] + MODELS:
        scores = (
            np.load(b / "all" / (tag + ".npy"), mmap_mode="r")
            if tag != "S"
            else np.einsum("ij,kj->ik", x[P:], x[:P])
        )
        by = []
        for i, t in active:
            v = scores[i].copy()
            v[labels[:P] == labels[i + P]] = -1
            ranked = top(v, 10)
            by.append((papers[i + P]["group"], len(t), np.isin(ranked, t).mean() * 10 / len(t)))
        values = np.array(by)
        for g, name in enumerate(names + ["전체"]):
            y = values if g == 6 else values[values[:, 0] == g]
            table.append(
                dict(
                    model=tag,
                    group=name,
                    queries=len(y),
                    citations=int(y[:, 1].sum()),
                    recall=y[:, 2].mean(),
                )
            )
            if g == 6:
                print(table[-1], flush=True)
    writecsv(ROOT / "results/journal.csv", table)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
