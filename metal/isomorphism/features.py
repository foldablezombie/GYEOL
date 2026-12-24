"""Per-document prefix features and disjoint held-out outcomes. No fitted vocabulary."""

import re, random, math, csv, hashlib, sys, struct, functools, concurrent.futures
from pathlib import Path
from collections import Counter
from grammar import induce
import numpy as np
import zstandard as zstd

MATH = re.compile(r"(?<!\\)[$]{1,2}([^$]{1,4096}?)[$]{1,2}")
TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|[0-9]+(?:\.[0-9]+)?|[^\s]")
WORDS = re.compile(r"[^\W\d_]{3,}")
GREEK = set(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi varphi chi psi omega".split()
)


@functools.lru_cache(maxsize=16384)
def atom(sym):
    cmd = sym.lstrip("\\")
    if sym[0].isdecimal():
        return "#", 1
    if sym.isalpha() or cmd.lower() in GREEK:
        return "@" + sym, 0
    if sym in "{}()[]" or cmd in ("langle", "rangle", "lvert", "rvert"):
        return sym, 2
    if sym in ("_", "^"):
        return sym, 3
    if sym in ("=", "<", ">") or cmd in (
        "le",
        "ge",
        "leq",
        "geq",
        "neq",
        "approx",
        "sim",
        "in",
        "subset",
        "to",
    ):
        return sym, 4
    if sym in "+-*/" or cmd in ("frac", "cdot", "times", "pm", "sqrt"):
        return sym, 5
    if cmd in ("sum", "int", "prod", "lim", "partial", "nabla", "oint"):
        return sym, 6
    return sym, 7


def canonical(seq):
    # Equality of these keys is isomorphism of *ordered* binary interval trees
    # with leaf colours and local variable-equality relations, modulo renaming.
    names = {}
    return " ".join(str(names.setdefault(t, len(names))) if t.startswith("@") else t for t in seq)


def fingerprint(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def fragments(seq):
    if len(seq) < 5:
        return
    yield fingerprint(canonical(seq))
    # Power-of-two aligned children. The complete formula is counted once.
    for width in (8, 16, 32, 64):
        if width >= len(seq):
            break
        for j in range(0, len(seq) - width + 1, width):
            yield fingerprint(canonical(seq[j : j + width]))


def formulas(s):
    for match in MATH.finditer(s):
        seq = [
            atom(t)
            for t in TOKEN.findall(match[1])
            if t not in ("\\left", "\\right", "\\,", "\\;", "\\!")
        ]
        if seq:
            yield seq


def formula_symbols(s):
    # Keep actual operator tokens, replace variable names and numerical values.
    # 0 marks formula boundaries. 1,2 variables and literals. 63 rare operators.
    for seq in formulas(s):
        yield 0
        for token, k in seq:
            yield k + 1 if k < 2 else OPS.get(token, 63)


OPS = {
    t: i + 3
    for i, t in enumerate(
        r"{ } ( ) [ ] ^ _ + - * / = < > , . : ; | \frac \sum \prod \cdot \times \int \partial \nabla \in \leq \geq \neq \sim \to \sqrt \pm \approx \infty \log \exp \sin \cos \mathbb \mathcal \mathrm \text \mathbf \langle \rangle \ldots \cdots \bar \hat \vec \lim \equiv \subset \cup \cap".split()
    )
}
assert max(OPS.values()) < 63


def counts(tokens, vocab):
    x = np.asarray(tokens, dtype=np.int32)
    return np.bincount(x[:-1] * vocab + x[1:], minlength=vocab * vocab).astype("<u4")


def text(row):
    raw = (Path(row["folder"]) / (row["arxiv_id"] + ".txt")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["body_sha256"]
    s = raw.decode()
    n = int(row["prefix_chars"])
    return s[:n], s[n:]


def arrays(s, hidden, seed):
    rng = random.Random(seed)
    motifs = []
    control = []
    hist = []
    for seq in formulas(s):
        words = [t for t, k in seq]
        motifs.extend(fragments(words))
        rng.shuffle(words)
        control.extend(fragments(words))
        hist.append(np.bincount([k for t, k in seq], minlength=8))
    if not hist:
        hist = [np.zeros(8)]
    hist = np.array(hist, dtype="<u4")
    lex = Counter(WORDS.findall(MATH.sub(" ", s).lower()))
    # Weighted bag of prose words, separate from math.
    lexical = sorted(fingerprint(w) for w, n in lex.items() for _ in range(1 + int(math.log2(n))))
    a = [np.array(sorted(z), dtype="<u8") for z in (motifs, control, lexical)]
    learned, initial, coded = induce(s, check=True)
    a.append(np.array(sorted(map(fingerprint, learned)), dtype="<u8"))
    a.append(hist)
    for v in [256, 64]:
        for part in [s, hidden]:
            tokens = (
                np.frombuffer(part.encode(), np.uint8) if v == 256 else list(formula_symbols(part))
            )
            a.append(counts(tokens, v))
    return a, initial, coded


def compress(raw, targets):
    dictionary = zstd.ZstdCompressionDict(raw, dict_type=zstd.DICT_TYPE_RAWCONTENT)
    c = zstd.ZstdCompressor(level=3, dict_data=dictionary)
    dec = zstd.ZstdDecompressor(dict_data=dictionary)
    result = []
    for b in targets:
        encoded = c.compress(b)
        if dec.decompress(encoded) != b:
            raise ValueError("dictionary round trip")
        result.append(len(encoded) + 2)
    return result


def whole(s):
    for seq in formulas(s):
        if len(seq) >= 5:
            yield canonical([t for t, k in seq])


def novel(documents, extract):
    # Do the ten guesses recover entire types absent from the target prefix?
    # Break count ties by first appearance, never using either suffix.
    known = [Counter(extract(p)) for p, h in documents]
    ranked = [[x for x, n in c.most_common()] for c in known]
    rows = []
    for i, (p, h) in enumerate(documents):
        actual = set(extract(h)) - known[i].keys()
        scores = []
        for donor in ranked[10:] if i < 10 else ranked[:10]:
            guesses = []
            for x in donor:
                if x not in known[i]:
                    guesses.append(x)
                    if len(guesses) == 10:
                        break
            scores.append(len(actual.intersection(guesses)))
        rows.append([len(actual)] + scores)
    return rows


def prose(s):
    return (w for w in WORDS.findall(MATH.sub(" ", s).lower()) if len(w) >= 5)


def solo(body):
    encoded = zstd.ZstdCompressor(level=3).compress(body)
    if zstd.ZstdDecompressor().decompress(encoded) != body:
        raise ValueError("solo round trip")
    return len(encoded)


def block(rows):
    folder = Path(rows[0]["folder"])
    j = rows[0]["block"]
    raw = []
    stats = []
    parts = []
    prefix = []
    suffix = []
    documents = []
    for row in rows:
        s, h = text(row)
        documents.append((s, h))
        a, initial, coded = arrays(s, h, row["arxiv_id"])
        body = (s + h).encode()
        raw.append(body)
        prefix.append(s.encode())
        suffix.append(h.encode())
        stats.append(
            [
                len(body),
                len(s.encode()),
                solo(body),
                len(a[0]),
                len(a[4]),
                int(a[8].sum()),
                initial,
                coded,
                len(a[3]),
                solo(h.encode()),
            ]
        )
        parts.append(a)
    # At this point all matching features are frozen.
    binary = folder / ("block-" + j + ".bin")
    with binary.open("wb") as f:
        for i, arr in enumerate(parts):
            f.write(struct.pack("<5I", *[len(z) for z in arr[:5]]))
            for z in arr:
                f.write(z.tobytes())
    sizes = [compress(r, raw[10:] if i < 10 else raw[:10]) for i, r in enumerate(raw)]
    unseen = [compress(r, suffix[10:] if i < 10 else suffix[:10]) for i, r in enumerate(prefix)]
    math_hits = novel(documents, whole)
    word_hits = novel(documents, prose)
    with (folder / ("sizes-" + j + ".tsv")).open("w") as f:
        for i, st in enumerate(stats):
            f.write(
                "\t".join(map(str, st + sizes[i] + unseen[i] + math_hits[i] + word_hits[i])) + "\n"
            )
    return j


def main(folder):
    with (folder / "manifest.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["folder"] = str(folder)
    groups = [rows[i : i + 20] for i in range(0, len(rows), 20)]
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        for i, j in enumerate(pool.map(block, groups, chunksize=1)):
            if i % 25 == 0:
                print("processed blocks", i + 1, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
