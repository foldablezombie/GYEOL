import sys, json, time, subprocess, shutil
from pathlib import Path


def run(d, seed):
    target = d / str(seed)
    target.mkdir(exist_ok=True)
    for file in ["nodes.bin", "adj.bin"]:
        shutil.copyfile(d / file, target / file)
    timing = {}

    def step(name, args):
        start = time.perf_counter()
        with (target / (name + ".log")).open("w") as f:
            subprocess.run(list(map(str, args)), stdout=f, stderr=subprocess.STDOUT, check=True)
        timing[name] = time.perf_counter() - start
        print(name, seed, timing[name], flush=True)

    tree = target / "tree.bin"
    step("tree", [d / "sim", "tree", target / "adj.bin", seed, tree])
    step("hierarchy", [d / "hierarchy", target, tree, seed, 8, target])
    step("mera2", [d / "sim", target, 9999999, 195, "mera2", seed, 60, 0.45, 0.45, 28, 100])
    (target / "baseline.json").write_text(json.dumps(timing, indent=2))


if __name__ == "__main__":
    for seed in [42, 43, 44]:
        run(Path(sys.argv[1]), seed)
