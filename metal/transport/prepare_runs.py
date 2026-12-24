"""Rebuild E, then repeat temporal training with a frozen pre-cutoff text tree."""

import sys, time, json, shutil
from pathlib import Path
from collections import Counter
import numpy as np
from scipy import sparse

base = Path(__file__).resolve().parents[1] / "predictive"
sys.path.insert(0, str(base))
import setup_data, train, prepare, content


def past_tree(out, ok):
    path = out / "strict"
    (path / "corpus").mkdir(parents=True)
    counts = Counter()
    data = out / "corpus/rules.jsonl"
    with data.open() as f:
        for past, line in zip(ok, f):
            if past:
                counts.update(json.loads(line).keys())
    vocab = {k: j for j, (k, v) in enumerate(counts.most_common(8192)) if v >= 5}
    ptr, idx, val = [0], [], []
    with data.open() as f:
        for line in f:
            for w, n in json.loads(line).items():
                if w in vocab:
                    idx.append(vocab[w])
                    val.append(n)
            ptr.append(len(idx))
    x = sparse.csr_matrix((np.array(val, np.int32), idx, ptr), shape=(len(ok), len(vocab)))
    x.sort_indices()
    sparse.save_npz(path / "corpus/counts.npz", x[ok])
    setup_data.refine(path)
    addr = np.zeros((len(ok), 2), "<u4")
    addr[ok] = np.fromfile(path / "new.addr", "<u4").reshape(-1, 2)
    z = x.astype(float).sqrt().multiply(1 / np.sqrt(np.maximum(1, np.asarray(x.sum(1))))).tocsr()

    # Descend the frozen tree with each new paper separately.
    def descend(past, new, depth):
        if not len(new):
            return
        if addr[past[0], 1] == depth:
            assert (addr[past, 1] == depth).all()
            addr[new] = addr[past[0]]
            return
        branch = (addr[past, 0] >> (2 * depth)) & 3
        sets = [past[branch == j] for j in np.unique(branch)]
        centers = np.vstack([np.asarray(z[ids].sum(0)) for ids in sets])
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1.0e-30)
        choose = (z[new] @ centers.T).argmax(1)
        for j, ids in enumerate(sets):
            descend(ids, new[choose == j], depth + 1)

    descend(np.flatnonzero(ok), np.flatnonzero(~ok), 0)
    assert np.all(addr[:, 1] > 0)
    addr.tofile(path / "new.addr")
    (path / "time").mkdir()
    for name in ["eligible.npy", "ids.txt", "arcs.tsv", "test.tsv"]:
        shutil.copyfile(out / "time" / name, path / "time" / name)
    (path / "bin").symlink_to("../bin", target_is_directory=True)
    return dict(vocab=len(vocab), past=int(sum(ok)))


def main(src, out):
    start = time.monotonic()
    c = out / "corpus"
    prepare.main(src, c, directed=True)
    for name in ("directed.tsv", "ids.txt"):
        assert (c / name).read_bytes() == (base / "results" / name).read_bytes()
    content.main(c)
    setup_data.refine(out)
    months = np.array([int(k[:4]) for k in (c / "ids.txt").read_text().splitlines()])
    edges = np.loadtxt(c / "directed.tsv", int)
    for name in ["random", "time"]:
        setup_data.split(out, edges, months, name)
        # The older comparison runner also links executables for legacy baselines.
        for legacy in ("text.addr", "sim", "predict", "hierarchy", "flow"):
            link = out / name / legacy
            if link.is_symlink():
                link.unlink()
        for f in ["arcs.tsv", "test.tsv"]:
            assert (out / name / f).read_bytes() == (base / "results" / name / f).read_bytes()
    info = dict(shared_s=time.monotonic() - start)
    start = time.monotonic()
    info.update(past_tree(out, months <= setup_data.CUTOFF))
    info["strict_extra_s"] = time.monotonic() - start
    for split in ["random", "time", "strict/time"]:
        d = out / split
        for seed in setup_data.SEEDS:
            (d / str(seed)).mkdir()
        start = time.monotonic()
        train.train(d)
        info[split] = time.monotonic() - start
        setup_data.save(out / "run.json", info)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
