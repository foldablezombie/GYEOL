"""Induce a binary grammar by reducing the fixed-width code of a token stream."""

from collections import Counter
import re

TOKEN = re.compile(r"\\[a-zA-Z]+|[^\W\d_]+|\d+|[^\s]")


def induce(s, check=False):
    # The vocabulary is shared between the two encodings of this one paper.
    vocab = {}
    stream = [vocab.setdefault(t, len(vocab)) for t in TOKEN.findall(s.lower())]
    original = stream
    nodes = list(vocab)
    rules = []
    while len(stream) > 2:
        freq = Counter(zip(stream, stream[1:]))
        potential = {p: 0 for p, c in freq.items() if c >= 3}
        if not potential:
            break
        # Count only disjoint occurrences. Every accepted rule pays two IDs.
        positions = []
        k = 0
        while k + 1 < len(stream):
            pair = (stream[k], stream[k + 1])
            if pair in potential:
                potential[pair] += 1
                positions.append((k, pair))
                k += 2
            else:
                k += 1
        ids = {p: len(nodes) + i for i, p in enumerate(p for p, n in potential.items() if n >= 3)}
        if not ids:
            break
        nodes.extend(ids)
        rules.extend(ids)
        result = []
        left = 0
        for pos, p in positions:
            if p in ids:
                result.extend(stream[left:pos])
                result.append(ids[p])
                left = pos + 2
        result.extend(stream[left:])
        stream = result
    if check:

        def expand(i):
            if i < len(vocab):
                yield i
            else:
                for child in nodes[i]:
                    yield from expand(child)

        assert [t for i in stream for t in expand(i)] == original
        assert len(stream) + 2 * len(rules) <= len(original)

    # Compare the ordered derivation subtrees modulo renaming of content words.
    # Retain the equality pattern of repeated words and literal syntax.
    def code(i, names):
        t = nodes[i]
        if isinstance(t, tuple):
            return "(" + code(t[0], names) + "," + code(t[1], names) + ")"
        if t.isalpha():
            return "w" + str(names.setdefault(t, len(names)))
        if t.isdecimal():
            return "n"
        return repr(t)

    motifs = [
        code(i, {})
        for i, (a, b) in enumerate(rules, len(vocab))
        if a >= len(vocab) or b >= len(vocab)
    ]
    return motifs, len(original), len(stream) + 2 * len(rules)
