"""Complete the width × pair factorial using the same conditional receiver and rANS."""

import sys
from pathlib import Path
import numpy as np
from experiment import write
from structure import context, SEEDS, checkpoint, save, PARTS, Rules, prior, joint
from motion import combine
from bench import metrics, HEADER, decode, cdf


def run(t, r, part):
    out = r / part
    g, h, dim, a, X = context(t, part)
    pair = Rules(joint(X, g))
    full = Rules(X)
    y = np.loadtxt(g.d / "test.tsv", int)
    q, ix, cnt = np.unique(y[:, 0], return_inverse=True, return_counts=True)
    targets = np.split(y[:, 1], np.cumsum(cnt)[:-1])
    ix = ix.ravel()
    rows = []
    for seed in SEEDS:
        folder = out / "cross" / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        B = prior(g, q, a, h, checkpoint(g.d, seed, h, dim))
        p = combine([full.cpu(B, q), pair.cpu(B, q), B, 0])
        rule = bytes([9, int(a == "E"), 0, 16, 13])
        size = write(folder, seed, 9, rule, p, y, ix)
        encoded = (folder / "H9.hr").read_bytes()
        _, _, length, z = HEADER.unpack_from(encoded)
        end = HEADER.size + z
        assert encoded[end : end + length] == rule
        assert np.array_equal(decode(cdf(p), ix, encoded[end + length :]), y[:, 1])
        per = np.stack([metrics(u, v) for u, v in zip(p, targets)])
        rec, mrr, _ = per.mean(0)
        loss = float(np.average(per[:, 2], weights=cnt))
        np.save(folder / "pairFull.npy", per)
        rows.append(
            dict(
                seed=seed,
                model="pairFull",
                r10=rec,
                mrr=mrr,
                event_bits=loss,
                d=8192,
                order=4,
                **size
            )
        )
        print(part, seed, size, flush=True)
    save(out / "control.json", rows)


if __name__ == "__main__":
    t, r = map(Path, sys.argv[1:3])
    for part in PARTS:
        run(t, r, part)
