"""Layout and address lookup shared by compression and ranking."""

import json
import numpy as np
from geometry import Data, Tree
from model import Graph
from codec import raw_layout

ARMS = ["A", "B", "C", "D", "E", "F", "mera2", "hierarchy", "Z", "late", "oldC", "Dopt", "E3"]


def read(file):
    return json.loads(file.read_text())


class Experiment:
    def __init__(self, d):
        self.d = d
        self.g = g = Data(d, np.loadtxt(d / "arcs.tsv", int), np.load(d / "eligible.npy"))
        self.legacy = Graph(d)
        assert np.array_equal(self.legacy.active, g.active)
        self.sel = sel = read(d / "selection.json")
        self.h, self.dim = sel["depth"], sel["dim"]
        self.t = Tree(g, self.h)
        self.null = Tree(g, 0)
        new = g.addr
        g.addr = np.fromfile(d / "text.addr", "<u4").reshape(-1, 2)
        self.original = Tree(g, self.h)
        g.addr = new

    def get(self, seed, name):
        g = self.g
        if name == "oldC":
            return self.original, np.zeros((g.n, 3))
        if name in ("A", "C"):
            return self.t if name == "C" else self.null, np.zeros((g.n, 3))
        if name in ("B", "mera2", "hierarchy", "F"):
            arm = {"B": "text", "F": "mera2"}.get(name, name)
            x = raw_layout(self.legacy, seed, arm, 3)
            if name == "F":
                return self.t, self.t.expand(x)
            y = np.zeros((g.n, 3))
            y[g.active] = x
            return None, y
        h = self.h if name in ("E", "Z", "E3") else 0
        dim = {"Dopt": self.sel["D_dim"], "E3": 3}.get(name, self.dim)
        y = np.load(self.d / str(seed) / f"h{h}d{dim}.npy")
        if name == "late":
            return self.t, self.t.expand(y[g.active])
        return self.t if name in ("E", "E3") else self.null, y
