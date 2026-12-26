"""Build blinded G6 streams. No titles or references are opened here."""

import sys, struct, subprocess as sp, time, json
from pathlib import Path

D = Path("data-local/experiments")
out = D / "multi-aa1"
inc = Path("metal/induction")
sys.path.insert(0, str(inc.resolve()))
import archive


def run(*args):
    sp.run([str(x) for x in args], check=True)


def build(kind):
    t = time.monotonic()
    p = out / kind
    p.mkdir(exist_ok=True, parents=True)
    if kind == "sim":
        # First-occurrence alphabet. Send the inverse permutation for every
        # document. No classes, source or ground truth enter this transform.
        src = p / "canonical"
        raw = D / "multi-w1/synthetic"
        with src.open("wb") as f, (p / "alphabet").open("wb") as table, raw.open(
            "rb"
        ) as r:
            for _ in range(512):
                s = archive.read(r)
                symbols = bytes(dict.fromkeys(s))
                assert len(symbols) == 6
                table.write(symbols)
                letters = [b" " + bytes([65 + j]) * 2 for j in range(6)]
                archive.write(
                    f,
                    b"".join(
                        letters[j]
                        for j in s.translate(bytes.maketrans(symbols, bytes(range(6))))
                    ),
                )
            assert not r.read(1)
        # With an empty English dictionary use G6's raw frame convention.
        (p / "native").mkdir(exist_ok=True)
        (p / "native/g6.tsv").write_bytes(b"")
        (p / "native/s6").unlink(missing_ok=True)
        (p / "native/s6").symlink_to(raw.resolve())
        archive.pack(p / "native", 6, 512)
        run(out / "learn", src, p, 256)
        n = 512
    else:
        src = D / "multi-q1/samples"
        for j in range(1, 6):
            (p / f"g{j}.tsv").write_bytes((D / f"induction/g{j}.tsv").read_bytes())
        n = 40000
    if (p / "uses.tsv").is_symlink():
        (p / "uses.tsv").unlink()
    run(out / "encode", src, p, n)
    if kind == "real":
        # The frozen full-text codebook must govern local aliases too.
        hist = (D / "induction/uses.tsv").resolve()
        (p / "uses.tsv").replace(p / "view.tsv")
        import shutil

        shutil.copyfile(hist, p / "uses.tsv")
    run(out / "slots", p, 16902 if kind == "real" else 256)
    if kind == "real":
        (p / "uses.tsv").unlink()
        assert (p / "g6.tsv").read_bytes() == (D / "induction/g6.tsv").read_bytes()
    archive.pack(p, 6, n)
    # Check even the hidden-input projection against its own original.
    with sp.Popen(
        [sys.executable, inc / "archive.py", p / "g6.gyl"], stdout=sp.PIPE
    ) as x, sp.Popen([out / "decode"], stdin=x.stdout, stdout=sp.PIPE) as y, src.open(
        "rb"
    ) as f:
        for i in range(n):
            assert archive.read(f) == archive.read(y.stdout), i
        assert not y.stdout.read(1) and not f.read(1) and not y.wait() and not x.wait()
    print(kind, "verified", n, time.monotonic() - t, flush=True)


if __name__ == "__main__":
    for kind in ("sim", "real"):
        build(kind)
