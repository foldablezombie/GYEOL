"""Actual byte savings from ordering. The body decoder needs only the permutation."""

import json, sys, time, struct
from pathlib import Path
import numpy as np
import zstandard as zs
from model import Graph
from codec import raw_layout


def morton(x):
    lo = x.min(axis=0)
    y = np.rint((x - lo) * 65535 / np.maximum(1.0e-20, np.ptp(x, axis=0))).astype(np.uint64)
    key = np.zeros(len(x), np.uint64)
    for bit in range(15, -1, -1):
        for axis in range(3):
            key = key * 2 + ((y[:, axis] >> bit) & 1)
    return key


def tree_key(addr):
    key = np.zeros(len(addr), np.uint64)
    for j in range(12):
        key = key * 5 + np.where(addr[:, 1] > j, 1 + ((addr[:, 0] >> (j * 2)) & 3), 0)
    return key


def run(d):
    t = time.perf_counter()
    g = Graph(d)
    texts = [json.loads(l).encode() for l in (d / "texts.jsonl").open()]
    assert len(texts) == g.n and g.n <= 65535
    # Identical framing and order for every shared segment, including the null.
    c = zs.ZstdCompressor(level=3)
    dec = zs.ZstdDecompressor()
    standalone = 0
    for b in texts:
        blob = c.compress(b)
        assert dec.decompress(blob) == b
        standalone += len(blob)
    cache = {}

    def size(order):
        sig = order.astype("<u2").tobytes()
        if sig in cache:
            return cache[sig]
        total = 0
        # 64-document frames allow bounded working memory.
        for start in range(0, len(order), 64):
            ids = order[start : start + 64]
            raw = b"".join(struct.pack("<HI", i, len(texts[i])) + texts[i] for i in ids)
            blob = c.compress(raw)
            decoded = dec.decompress(blob)
            assert decoded == raw
            at = 0
            for orig in ids:
                i, n = struct.unpack_from("<HI", decoded, at)
                at += 6
                assert orig == i and decoded[at : at + n] == texts[i]
                at += n
            assert at == len(decoded)
            total += len(blob)
        cache[sig] = total
        return total

    active = g.active
    other = np.flatnonzero(g.deg == 0)
    textkey = tree_key(np.fromfile(d / "text.addr", "<u4").reshape(-1, 2))
    out = []
    choices = []
    for seed in (42, 43, 44):
        addr, _ = g.addr(seed, "graph")
        graphkey = addr[:, 1].astype(np.uint64) << 30
        for j in range(28):
            graphkey += ((addr[:, 0] >> j) & 1).astype(np.uint64) << (27 - j)
        assert len(np.unique(graphkey[active])) == len(active)
        for name, dim in [
            ("text", 1),
            ("text", 2),
            ("text", 3),
            ("graph", 3),
            ("plain", 3),
            ("hierarchy", 3),
            ("mera2", 3),
            ("textMera", 3),
            ("textHierarchy", 3),
        ]:
            layout = {"textMera": "mera2", "textHierarchy": "hierarchy"}.get(name, name)
            x = raw_layout(g, seed, layout, dim)
            z = morton(np.pad(x, ((0, 0), (0, 3 - dim))))
            T = textkey if name.startswith("text") or name == "plain" else graphkey
            record = {"seed": seed, "model": name, "dim": dim}
            for label in ("0", "T", "Z", "TZ"):
                key = T if "T" in label else np.zeros(g.n, np.uint64)
                order = active[np.lexsort((active, z if "Z" in label else active, key[active]))]
                rest = other[np.lexsort((other, key[other]))]
                record[label] = size(order) + size(rest)
            record.update(
                T_given_Z=record["Z"] - record["TZ"], Z_given_T=record["T"] - record["TZ"]
            )
            print(record, flush=True)
            out.append(record)
        costs = json.loads((d / str(seed) / "codec.json").read_text())["text"]["bytes"]
        # Combining two complete streams charges both headers and paper order.
        joint = {}
        for row in out:
            if row["seed"] == seed and row["model"] == "text":
                for label in ("0", "T", "Z", "TZ"):
                    arm = label + (str(row["dim"]) if "Z" in label else "")
                    joint[arm] = row[label] + costs[arm]
        choices.append(dict(seed=seed, combined=joint, best=min(joint, key=joint.get)))
    (d / "choices.json").write_text(json.dumps(choices, indent=2))
    (d / "body.json").write_text(
        json.dumps(
            dict(independent=standalone, rows=out, seconds=time.perf_counter() - t), indent=2
        )
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
