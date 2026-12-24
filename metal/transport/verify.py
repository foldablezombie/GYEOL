"""Replay every archive in a fresh directory containing only shared training data."""

from pathlib import Path
import sys, tempfile, hashlib, json
import numpy as np
from bench import restore, names, SEEDS


def verify(d, shared):
    index = json.loads((d / "benchmark.json").read_text())
    folder = shared / "model"
    folder.mkdir()
    (shared / "new.addr").symlink_to((d.parent / "new.addr").resolve())
    for key in ["arcs.tsv", "eligible.npy", "selection.json"]:
        (folder / key).symlink_to((d / key).resolve())
    pos = f"h{index['h']}d{index['dim']}.npy"
    for seed in SEEDS:
        path = folder / str(seed)
        path.mkdir()
        (path / pos).symlink_to((d / str(seed) / pos).resolve())
    recovered = {}
    for item in index["results"]:
        key = (item["seed"], item["model"])
        file = d / str(key[0]) / (key[1] + ".gtc")
        assert hashlib.sha256(file.read_bytes()).hexdigest() == item["sha256"]
        recovered[key] = restore(folder, file)
    assert set(recovered) == {(seed, name) for seed in SEEDS for name in names}
    test = np.loadtxt(d / "test.tsv", int)
    assert all(np.array_equal(y, test) for y in recovered.values())
    print(d, len(recovered), "archives verified", flush=True)


if __name__ == "__main__":
    for part in ["random", "time", "strict/time"]:
        with tempfile.TemporaryDirectory() as tmp:
            verify(Path(sys.argv[1]) / part, Path(tmp))
