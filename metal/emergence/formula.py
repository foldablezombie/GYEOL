"""Only the evaluator sees complete formula spans, never the retrieval pipeline."""

from collections import Counter
from pathlib import Path
from data_n import HERE, frames
import numpy as np, sys, json

sys.path.insert(0, str(HERE.parent / "isomorphism"))
from features import MATH, whole


def main(b):
    records = json.loads((b / "transfer.json").read_text())
    docs = list(frames(b / "input"))
    ok = np.fromfile(b / "past", "u1").astype(bool)
    posts = np.flatnonzero(~ok)
    arrays = {k: np.load(b / (k + ".transfer.npy")) for k in records}
    need = set(int(i) for x in arrays.values() for i in x[:, 0])
    assert all(ok[list(need)])
    vocab = {}

    def codes(x):
        return [vocab.setdefault(v, len(vocab)) for v in whole(x.decode())]

    # Ties by first appearance in the donor. Values are built only from past papers.
    donors = {j: [k for k, n in Counter(codes(docs[j])).most_common()] for j in sorted(need)}
    crossing = 0
    for i, (j, pre) in enumerate(zip(posts, frames(b / "unseen"))):
        text = docs[j].decode()
        boundary = len(pre.decode())
        seen = set(codes(pre))
        # A partial formula at the split contributes to neither the answers nor their count.
        spans = list(MATH.finditer(text))
        crossing += any(s.start() < boundary < s.end() for s in spans)
        hidden = {
            vocab.setdefault(v, len(vocab))
            for s in spans
            if s.start() >= boundary
            for v in whole(s.group(0))
        } - seen
        for x in arrays.values():
            pred = [k for k in donors[x[i, 0]] if k not in seen][:10]
            x[i, 2:] = [len(hidden.intersection(pred)), len(hidden)]
    for name, x in arrays.items():
        valid = x[:, 3] > 0
        records[name].update(
            n=int(valid.sum()),
            novel=int(x[:, 3].sum()),
            formula_r10=float((x[valid, 2] / x[valid, 3]).mean()),
            hit10=float((x[valid, 2] > 0).mean()),
            crossing=int(crossing),
        )
        np.save(b / (name + ".eval.npy"), x)
        print(name, records[name]["n"], records[name]["formula_r10"], flush=True)
    (b / "formula.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
