"""Recompute a differently chosen document per batch directly from the bytes.
Catch accidental reuse of a different depth's Metal buffer before selection."""

from collections import Counter
from pathlib import Path
import sys, math
import numpy as np
from data_n import frames

z, r, w = map(Path, sys.argv[1:])
N, P = 40000, 16902
docs = list(frames(z / "samples"))
assert len(docs) == N
hits = np.fromfile(r / "retrieval", dtype=[("score", "f"), ("doc", "i")]).reshape(N, 6, 32)["doc"]


def path(s, i):
    x, y, z = (s[i - j] if i >= j else 0 for j in (1, 2, 3))
    return (x, 256 + x + 256 * (y % 4), 1280 + x + 256 * (y % 4) + 1024 * (z % 4))


def rounded(x):
    return round(4096 * x)


def entropy(n):
    return n * math.log2(n) if n else 0.0


def delta(n):
    return rounded(entropy(n + 1) - entropy(n))


def load(s, query):
    counts = Counter()
    sizes = Counter()
    js = Counter()
    odds = Counter()
    for i, x in enumerate(s):
        prev = None
        for key in path(s, i):
            if query:
                a, n = counts[key, x], sizes[key]
                h = delta(n) - delta(a)
                b = rounded(math.log2(16 * n + 256)) - rounded(math.log2(16 * a + 1))
                if prev is not None:
                    js[prev] += last_h - h
                    odds[prev] += last_b - b
                prev, last_h, last_b = key, h, b
            counts[key, x] += 1
            sizes[key] += 1
    return counts, sizes, js, odds


def bits(a, n):
    return math.log2((16 * a + 1) / (16 * n + 256))


seen = 0
with (w / "scores").open("rb") as f, (w / "support").open("rb") as g:
    for start in range(P, N, 256):
        n = min(256, N - start)
        offset = (start * 31) % n
        doc = start + offset
        split = (start - P) // 256 % 3
        slot = (offset * 3 + split) * 32 + (start % 32)
        base = f.tell()
        first = n * 96 * 4
        pos = base + first * 2 + slot * 128 * 8
        f.seek(pos)
        actual = np.fromfile(f, "f", 256).reshape(128, 2)
        supportbase = g.tell()
        g.seek(supportbase + slot * 128)
        present = g.read(128)
        donor = docs[hits[doc, split, start % 32]]
        s = docs[doc]
        half = len(s) // 2
        a, b, js, odds = load(s[:half], True)
        c, d, _, _ = load(donor, False)
        total = [0.0, 0.0, 0.0]
        for l in range(128):
            i = half + (len(s) - half - 1) * l // 127
            x = s[i]
            chain = path(s, i)
            for mode in range(3):
                k = chain[0]
                for child in chain[1:]:
                    if not (b[child] >= 8, js[k] > rounded(1.5 * math.log2(1 + b[k])), odds[k] > 0)[
                        mode
                    ]:
                        break
                    k = child
                gain = bits(c[k, x], d[k]) - bits(a[k, x], b[k])
                total[mode] += gain
                if mode == 2:
                    pooled = bits(a[k, x] + c[k, x], b[k] + d[k]) - bits(a[k, x], b[k])
                    assert abs(gain - actual[l, 0]) < 1e-4 and abs(pooled - actual[l, 1]) < 1e-4
                    assert present[l] == (c[k, x] > 0)
                    seen += 1
        for mode in (0, 1):
            f.seek(base + mode * first + slot * 4)
            assert abs(total[mode] - np.fromfile(f, "f", 1)[0]) < 0.002
        f.seek(base + first * 2 + n * 96 * 128 * 8)
        g.seek(supportbase + n * 96 * 128)
    assert not f.read(1) and not g.read(1)
print("checked from source", seen, "positions, all three context rules")
