"""Separate transfer beyond a field label and beyond copied lines."""

from data_n import frames, HERE
from archive import compress, expand
import numpy as np, json, sys, csv
from pathlib import Path
from collections import Counter


def main(d, b):
    ids = (d / "arxiv-t1/base/strict/time/ids.txt").read_text().splitlines()
    cat = {
        r["arxiv_id"]: r["category"]
        for r in csv.DictReader(
            (HERE.parent / "isomorphism/results/manifest.tsv").open(), delimiter="\t"
        )
    }
    label = np.array([cat[k] for k in ids])
    past = np.fromfile(b / "past", "u1").astype(bool)
    docs = list(frames(b / "input"))
    rows = np.flatnonzero(~past)
    x = list(frames(b / "unseen"))

    def size(t, s):
        z = compress(t, s)
        assert expand(z, s) == t
        return len(z)

    rng = np.random.default_rng(712)
    match = np.array([rng.choice(np.flatnonzero(past & (label == label[i]))) for i in rows])
    vals = {}
    for k in ["field", "random", "N0", "N1", "N2", "N3", "N4", "N5", "N6", "M2", "M6"]:
        src = match if k == "field" else np.load(b / (k + ".transfer.npy"))[:, 0]
        agree = np.mean(label[src] == label[rows])
        record = dict(agree=agree)
        if k in ["field", "N2", "N3", "N6", "M2"]:
            orig = []
            diff = []
            for i, pre, j in zip(rows, x, src):
                y = docs[i][len(pre) :]
                if k == "field":
                    orig.append(size(y, pre) - size(y, docs[j] + pre) - 2)
                # Hold the selected donor fixed. Keep only target lines absent in the donor.
                # A post-hoc diagnostic, not an alternative coding protocol.
                lines = set(docs[j].splitlines(keepends=True))
                filtered = b"".join(l for l in y.splitlines(keepends=True) if l not in lines)
                diff.append(
                    size(filtered, pre) - size(filtered, docs[j] + pre) - 2 if filtered else -2
                )
            if orig:
                record.update(net=sum(orig))
                np.save(b / "field.npy", orig)
            record.update(unmatched_lines=sum(diff))
        vals[k] = record
        print(k, record, flush=True)
    (b / "field.json").write_text(json.dumps(vals))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
