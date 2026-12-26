from collections import Counter, defaultdict
from itertools import permutations, combinations


def compile_terms(edges):
    """All ordered input rows; complete their columns. Never prescribe output support."""
    pos = defaultdict(list)
    rows = []
    for r in sorted(edges):
        for a, b, c in permutations(r):
            rows.append((a, b, c, r))
            pos[a, b].append((c, r))
    T = defaultdict(Counter)
    for a, b, c, v in rows:
        for d, p, f, w in rows:
            for i, r in pos.get((a, d), ()):
                for j, s in pos.get((b, p), ()):
                    if i >= j:
                        continue
                    for k, t in pos.get((c, f), ()):
                        if j >= k:
                            continue
                        e = (i, j, k)
                        E = (v, w, r, s, t)
                        if e not in E:
                            T[e][tuple(sorted(E))] += 1
    return T
