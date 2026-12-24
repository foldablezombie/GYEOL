"""Paired H0-H7 runs on the exact H0 outer splits. No fitting on outer labels."""

import base64, zstandard as zs
from structure import (
    np,
    Path,
    sys,
    json,
    time,
    checkpoint,
    context,
    groups,
    SEEDS,
    save,
    PARTS,
    here,
)
from motion import kernel, combine, checked, data_features, scores, learn
from bench import metrics, cdf, HEADER, compress, encode, decode

sys.path.append(str(here.parent / "predictive/viewer"))
from tensor_pack import prediction


def descriptor(k, a, d, rankcode):
    # H0 single rule (full=0), H1 split, H2+ explicit pair cap and alphabet exponent.
    width = 0 if d == 8192 or k == 0 else d
    var = bytes([width]) if width < 128 else bytes([128 + width % 128, width // 128])
    return (
        bytes([k, int(a == "E")])
        + var
        + (bytes([16, 13]) if 2 <= k <= 7 else b"")
        + (bytes([rankcode]) if k == 7 else b"")
    )


def write(path, seed, k, rule, p, y, rows):
    side = compress(np.bincount(y[:, 0], minlength=p.shape[1]))
    tail = encode(cdf(p), rows, y[:, 1])
    buf = HEADER.pack(b"HR01", seed, len(rule), len(side)) + side + rule + tail
    (path / f"H{k}.hr").write_bytes(buf)
    return dict(archive_B=len(buf), payload_B=len(tail), rule_B=len(rule))


def receiver(path, g, h, dim, features, w, rankcode):
    # Only the shared training state, unlabelled features and stream are needed.
    parsed = []
    for file in sorted(path.glob("H*.hr")):
        blob = file.read_bytes()
        magic, seed, m, z = HEADER.unpack_from(blob)
        end = HEADER.size + z
        freq = np.frombuffer(zs.ZstdDecompressor().decompress(blob[HEADER.size : end]), "<u2")
        rule = blob[end : end + m]
        k, b = rule[:2]
        a = ["C3", "E"][b]
        if magic != b"HR01" or rule != descriptor(k, a, features["adapt"].d, rankcode) or k > 8:
            raise ValueError("rule")
        if parsed:
            assert np.array_equal(freq, counts0) and (seed, a) == key
        counts0 = freq
        key = seed, a
        parsed.append((k, blob[end + m :]))
    q = np.flatnonzero(freq)
    ix = np.repeat(np.arange(len(q)), freq[q])
    banks, cache, *_ = scores(
        None, g, q, checkpoint(g.d, seed, h, dim), h, a, features, True, False
    )
    result = []
    for k, tail in parsed:
        if k in (0, 1, 2, 8):
            p = cache[a + {0: "full", 1: "adapt", 2: "joint", 8: "freq"}[k]]
        else:
            p = combine([cache[j] for j in banks[int(k >= 6)]], w[k - 3][q])
        result.append(np.c_[q[ix], decode(cdf(p), ix, tail)])
    return result


def projection(g, q, p, basis):
    # Candidate-side incoming predictions by source address. No held-out targets.
    # Ineligible papers receive their own predicted outgoing profile when queried.
    lab = groups(g.addr, 2)
    A = np.zeros((lab.max() + 1, g.n))
    np.add.at(A, lab[q], p)
    extra = np.flatnonzero(~g.eligible[q])
    if len(extra):
        bytarget = np.zeros((len(A), len(extra)))
        np.add.at(bytarget, lab, p[extra].T)
        A[:, q[extra]] = bytarget
    valid = A.sum(0) > 0
    z = 2 * np.sqrt(A[:, valid].T / A[:, valid].sum(0)[:, None])
    if not basis:
        mean = z.mean(0)
        _, v = np.linalg.eigh(np.cov(z.T))
        axes = v[:, ::-1][:, :3]
        axes *= np.sign(axes[abs(axes).argmax(0), np.arange(3)])
        basis.extend([mean, axes])
    x = np.zeros((g.n, 3))
    x[valid] = np.einsum("ij,jk->ik", z - basis[0], basis[1])
    # Fixed scale for all H models, radius of a difference on the square-root sphere <= 4.
    return base64.b64encode(np.rint(x * 8191).astype("<i2").tobytes()).decode()


def run(t, r, part):
    out = r / part
    g, h, dim, a, X = context(t, part)
    selection = json.loads((out / "split.json").read_text())
    d = selection["selected"]
    info = np.load(out / "motion.npz")
    weights, meta = learn(g, info["src"], info["obs"])
    assert np.allclose(info["weights"], weights)
    start = time.perf_counter()
    features = data_features(g, X, d)
    setup = time.perf_counter() - start
    y = np.loadtxt(g.d / "test.tsv", int)
    q, ix, cnt = np.unique(y[:, 0], return_inverse=True, return_counts=True)
    ix = ix.ravel()
    targets = np.split(y[:, 1], np.cumsum(cnt)[:-1])
    assert np.array_equal(y[:, 0], np.repeat(q, cnt)) and not g.mask(q)[ix, y[:, 1]].any()
    assert not set(map(tuple, np.sort(g.arcs, axis=1))).intersection(map(tuple, np.sort(y, axis=1)))
    base = json.loads((t / part / "scores.json").read_text())["results"]
    records = []
    times = []
    for seed in SEEDS:
        folder = out / str(seed)
        folder.mkdir(exist_ok=True)
        x = checkpoint(g.d, seed, h, dim)
        banks, cache, raw, stat, prior_ms = scores(r, g, q, x, h, a, features, True)
        viz = {}
        basis = []
        for k in range(9):
            if k in [0, 1, 2, 8]:
                name = a + {0: "full", 1: "adapt", 2: "joint", 8: "freq"}[k]
                p = cache[name]
                gpu = raw[name]
                used = {name}
            else:
                names = banks[int(k >= 6)]
                w = weights[k - 3][q]
                gpu, dev = kernel(r, [raw[n] for n in names], w)
                tick = time.perf_counter()
                p = combine([cache[n] for n in names], w)
                dev["cpu_ms"] = (time.perf_counter() - tick) * 1000
                name = "mix" + str(k)
                stat[name] = checked(gpu, p, dev)
                used = set(names + [name])
            for key in list(used):
                if key.endswith("joint"):
                    used.update([key[:-5] + "pair", key[:-5] + "adapt"])
            priors = {
                n[:2] if n.startswith("C") else n[:1] for n in used if not n.startswith("mix")
            }
            cpu_ms = sum(stat[n]["cpu_ms"] for n in sorted(used))
            gpu_ms = sum(stat[n]["gpu_ms"] for n in sorted(used))
            batch_ms = sum(stat[n]["batch_ms"] for n in sorted(used)) + sum(
                prior_ms[n] for n in sorted(priors)
            )
            peak = max(stat[n]["buffer_B"] for n in used)
            assert np.isfinite(p).all() and np.allclose(p.sum(1), 1) and (p[ix, y[:, 1]] > 0).all()
            per = np.stack([metrics(u, v) for u, v in zip(p, targets)])
            rec, mrr, _ = per.mean(0)
            loss = np.average(per[:, 2], weights=cnt)
            diff = abs(float(-np.log2(gpu[ix, y[:, 1]].astype(float)).mean()) - loss)
            assert diff < 1e-4
            rule = descriptor(k, a, d, meta["code"])
            size = write(folder, seed, k, rule, p, y, ix)
            if k == 0:
                ref = next(e for e in base if e["model"] == a + "-full" and e["seed"] == seed)
                assert (
                    size["archive_B"] == ref["archive_B"] and abs(loss - ref["event_bits"]) < 1e-8
                )
                baseline = size["archive_B"]
            label = f"H{k}" if k < 8 else "frequency"
            row = dict(
                seed=seed,
                model=label,
                r10=rec,
                mrr=mrr,
                event_bits=loss,
                order=4 if 2 <= k <= 7 else 3,
                d=8192 if k == 0 else d,
                net_B=baseline - size["archive_B"],
                gpu_ms=gpu_ms,
                cpu_ms=cpu_ms,
                batch_ms=batch_ms,
                buffer_B=peak,
                error=stat[name]["error"],
                delta_bits=diff,
                **size,
            )
            records.append(row)
            np.save(folder / (label + ".npy"), per)
            if k < 8:
                record = prediction(p, q, ix, y, row)
                record["points"] = projection(g, q, p, basis)
                viz[label] = record
            print(
                part,
                seed,
                label,
                round(rec * 100, 2),
                round(loss, 4),
                row["net_B"],
                round(gpu_ms, 1),
                flush=True,
            )
        times.append(dict(seed=seed, steps=stat, prior=prior_ms))
        (folder / "view.json").write_text(json.dumps(viz, separators=(",", ":")))
        del cache, raw, gpu, p
        decoded = receiver(folder, g, h, dim, features, weights, meta["code"])
        assert len(decoded) == 9 and all(np.array_equal(v, y) for v in decoded)
        print("verified", seed, flush=True)
        save(
            out / "eval.json",
            dict(
                results=records,
                features_s=setup,
                profile=times,
                bank=banks,
                queries=len(q),
                events=len(y),
            ),
        )


if __name__ == "__main__":
    t, r = map(Path, sys.argv[1:3])
    for part in sys.argv[3:] or PARTS:
        run(t, r, part)
