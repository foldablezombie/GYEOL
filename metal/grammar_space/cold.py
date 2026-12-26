"""Recreate a complete masked ranking from compressed components alone."""

import sys, subprocess, tempfile, time
from pathlib import Path
from bundle import ROOT, unpack, load, decode


def rank(m, src, dest):
    assert 0 <= m <= 7
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as work:
        p = Path(work)
        if m < 5:
            with (p / ("source" if m == 0 else "plain")).open("wb") as f:
                unpack(src / ("g6.gyl" if m == 0 else "compact.gyl"), f)
        else:
            code = min(m, 6)
            decode(src, "view", code, p / "restored")
            _, q = load(src, code)
            if m == 5:
                q[0].astype("u1").tofile(p / "universal")
            else:
                q.tofile(p / "reader.q")
        subprocess.run(
            [
                ROOT / "search",
                p,
                "real",
                Path(__file__).with_name("rank.metal"),
                str(m),
            ],
            check=True,
        )
        result = (p / f"AA{m}.top").read_bytes()
        assert len(result) == 23098 * 10 * 4
        dest.write_bytes(result)
        print("elapsed_s", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    rank(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
