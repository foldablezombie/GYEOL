"""What does another paper contribute after the first 75% is known?"""

import sys, json, time
from pathlib import Path
import numpy as np
from data_n import frames
from archive import candidates, compress, expand


def main(b):
    ok = np.fromfile(b / "past", "u1").astype(bool)
    posts = np.flatnonzero(~ok)
    texts = list(frames(b / "input"))
    observed = list(frames(b / "unseen"))
    suffix = [texts[i][len(x) :] for i, x in zip(posts, observed)]
    assert all(x + y == texts[i] for x, y, i in zip(observed, suffix, posts))

    def size(y, prior):
        z = compress(y, prior)
        assert expand(z, prior) == y
        return len(z)

    local = np.array([size(y, x) for x, y in zip(observed, suffix)])
    # Choose solely from the prefix. No suffix scores enter this step.
    cache = {}

    def choose(i, ids):
        def length(j):
            if (i, j) not in cache:
                cache[i, j] = len(compress(observed[i], texts[j]))
            return cache[i, j], j

        return min(ids, key=length)

    records = {}
    names = (
        ["random"]
        + ["N" + str(i) for i in range(8)]
        + ["M2", "M6", "M7", "N4four", "N5one", "N6one", "M2four", "M6four"]
    )
    for name in names:
        if name == "random":
            ids = np.random.default_rng(122).choice(np.flatnonzero(ok), len(posts))
        else:
            k = {"N7": "N6", "M7": "M6"}.get(name[:2], name[:2])
            f = "unseen" + (k[1:] if k[0] == "N" else k) + ".npy"
            score = np.load(b / f, mmap_mode="r")
            shortlist = candidates(
                score, ok, 4 if name.endswith("four") or name in ["N5", "N6", "N7"] else 1
            )
            ids = [choose(i, j) if len(j) > 1 else j[0] for i, j in enumerate(shortlist)]
        per = []
        for i, j in enumerate(ids):
            assert ok[j]
            cost = size(suffix[i], texts[j] + observed[i]) + 2
            per.append([j, local[i] - cost, 0, 0])
        x = np.array(per)
        np.save(b / (name + ".transfer.npy"), x)
        res = dict(
            suffix_B=int(local.sum()),
            net_suffix_B=int(x[:, 1].sum()),
            wins=int((x[:, 1] > 0).sum()),
            unique=len(set(ids)),
        )
        records[name] = res
        print(name, res, flush=True)
    for k, j in [("N6", "N7"), ("M6", "M7")]:
        assert records[k] == records[j]
    (b / "transfer.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
