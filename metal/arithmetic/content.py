"""Learn a shared rule vocabulary from the redacted 10k bodies only."""

import time, json, sys, re
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isomorphism"))
import features as ft


def extract(text):
    # Unigrams, non-overlapping repetitions of adjacent words, alpha-normal forms.
    prose = ft.MATH.sub(" ", text).lower()
    words = re.findall("[a-z]{3,}", prose)
    counts = Counter(words)
    pairs = Counter(zip(words, words[1:]))
    for (a, b), n in pairs.items():
        if n >= 3 and a != b:
            counts[a + " " + b] = n
    # Repeated mathematical forms are reused across papers.
    for form, n in Counter(ft.whole(text)).items():
        if n >= 2 and len(form) <= 256:
            counts["$" + form] = n
    return {w: k for w, k in counts.items() if k >= 2}


def main(d):
    t = time.monotonic()
    df = Counter()
    with ProcessPoolExecutor(4) as pool, (d / "texts.jsonl").open() as f, (d / "rules.jsonl").open(
        "w"
    ) as out:
        # Bounded batches avoid putting the whole corpus in the executor queue.
        import itertools

        rows = map(json.loads, f)
        for _ in range(100):
            for counts in pool.map(extract, list(itertools.islice(rows, 100))):
                df.update(counts.keys())
                out.write(json.dumps(counts) + "\n")
            if _ % 10 == 9:
                print("read", (_ + 1) * 100, flush=True)
    vocab = [w for w, count in df.most_common(8192) if count >= 5]
    code = {w: i for i, w in enumerate(vocab)}
    (d / "rules.json").write_text(json.dumps(vocab))
    ptr = [0]
    idx = []
    value = []
    with (d / "rules.jsonl").open() as f:
        for l in f:
            for w, n in json.loads(l).items():
                if w in code:
                    idx.append(code[w])
                    value.append(n)
            ptr.append(len(idx))
    x = sparse.csr_matrix((np.array(value, dtype=np.int32), idx, ptr), shape=(10000, len(code)))
    x.sort_indices()
    sparse.save_npz(d / "counts.npz", x)
    summary = dict(
        vocabulary=len(code),
        phrases=sum(" " in w and w[0] != "$" for w in code),
        formula=sum(w[0] == "$" for w in code),
        nonzero=x.nnz,
        seconds=time.monotonic() - t,
    )
    print(summary)
    (d / "content.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
