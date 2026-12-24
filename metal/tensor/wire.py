"""Conditional archives. The receiver needs shared training and text, no test targets."""

import struct
import numpy as np
import zstandard as zs
from family import descriptor, parse
from bench import HEADER, compress, cdf, encode, decode
from codec import LOW, NORM


def envelope(bank, rows, targets):
    # This mode updates only past scores. No score is fitted to the next label.
    logq = np.zeros(3)
    tab = np.empty((len(rows), bank[0].shape[1] + 1), "<i4")
    extra = loss = 0.0
    for t, (row, j) in enumerate(zip(rows, targets)):
        a = np.array([b[row] for b in bank])
        raw = (a * np.exp2(logq - logq.max())[:, None]).max(0)
        z = raw.sum()
        tab[t] = cdf((raw / z)[None, :])[0]
        extra += np.log2(z)
        loss -= np.log2(raw[j] / z)
        logq += np.log2(a[:, j])
    assert abs(loss + max(logq) - extra) < 1.0e-7
    return encode(tab, np.arange(len(rows)), targets), dict(bits=loss, regret_bits=extra)


def unpack_online(bank, rows, payload):
    (state,) = struct.unpack_from("<Q", payload)
    at = 8
    scores = np.zeros(3)
    out = []
    for row in rows:
        p = np.array([b[row] for b in bank])
        raw = (p * np.exp2(scores - scores.max())[:, None]).max(0)
        cut = cdf((raw / raw.sum())[None, :])[0]
        point = state & (NORM - 1)
        j = int(np.searchsorted(cut, point, side="right")) - 1
        state = int(cut[j + 1] - cut[j]) * (state // NORM) + point - int(cut[j])
        while state < LOW:
            state = 256 * state + payload[at]
            at += 1
        scores += np.log2(p[:, j])
        out.append(j)
    if state != LOW or at != len(payload):
        raise ValueError("incomplete stream")
    return np.asarray(out)


def write(file, seed, specs, bank, y):
    n = bank[0].shape[1]
    freq = np.bincount(y[:, 0], minlength=n)
    side = compress(freq)
    rule = b"".join(map(descriptor, specs))
    rows = np.searchsorted(np.flatnonzero(freq), y[:, 0])
    if len(bank) == 3:
        tail, info = envelope(bank, rows, y[:, 1])
    else:
        tail = encode(cdf(bank[0]), rows, y[:, 1])
        info = {}
    frame = HEADER.pack(b"TNS1", seed, len(bank), len(side)) + side + rule + tail
    file.write_bytes(frame)
    return dict(archive_B=len(frame), payload_B=len(tail), rule_B=len(rule), **info)


def restore(file, predict):
    blob = file.read_bytes()
    magic, seed, k, m = HEADER.unpack_from(blob)
    if magic != b"TNS1" or k not in (1, 3):
        raise ValueError("bad format")
    start = HEADER.size + m
    freq = np.frombuffer(zs.ZstdDecompressor().decompress(blob[HEADER.size : start]), "<u2")
    q = np.flatnonzero(freq)
    rows = np.repeat(np.arange(len(q)), freq[q])
    bank = [predict(seed, parse(blob[i : i + 3]), q) for i in range(start, start + 3 * k, 3)]
    assert bank[0].shape == (len(q), len(freq))
    tail = blob[start + 3 * k :]
    ids = unpack_online(bank, rows, tail) if k == 3 else decode(cdf(bank[0]), rows, tail)
    return np.c_[q[rows], ids]
