"""Check all externally materialized buffers against the archived inputs."""

from bundle import *
from model import describe

for ds, n in [("sim", 512), ("real", 40000)]:
    f = ROOT / ds
    with (f / "h6").open("rb") as r:
        assert r.read(4) == b"AA01" and num(r) == 6 and num(r) == n
        grammar = D.decompress(read(r))
        data = D.decompress(read(r))
    kernel = np.frombuffer(data[:4096], np.uint8).reshape(16, 256)
    w = np.frombuffer(data[4096:], np.uint8).reshape(n, 16)
    bank, idx = describe(w)
    assert kernel.max() <= 127 and (w.sum(1) == 16).all()
    for k, v in [("weights", w), ("basis", kernel), ("bank", bank), ("ids", idx)]:
        assert (f / k).read_bytes() == v.tobytes()
    assert (f / "expect").read_bytes() == load(f, 6)[1].tobytes()
    assert np.array_equal(load(f, 5)[1][0], np.fromfile(f / "universal", "u1"))
    assert (f / "view.checked").is_file()
    if ds == "real":
        assert (f / "full.checked").is_file()
        continue
    # Canonicalization is undone only by this validation oracle.
    raw = ROOT.parent / "multi-w1/synthetic"
    with (f / "alphabet").open("rb") as m, (f / "canonical").open("rb") as c, raw.open(
        "rb"
    ) as r:
        for i in range(n):
            x = read(c)
            s = read(r)
            a = exact(m, 6)
            assert (
                len(x) == 3 * len(s) and x[1::3] == x[2::3] and x[0::3] == b" " * len(s)
            )
            assert x[1::3].translate(bytes.maketrans(b"ABCDEF", a)) == s
        assert not r.read(1) and not c.read(1) and not m.read(1)
    # Native G6 has no productions on the byte corpus. Generate empty queries
    # after reading the empty grammar only. Do not visit any raw byte payload.
    with (f / "native/g6.gyl").open("rb") as src, (f / "raw-g6").open("wb") as out:
        assert exact(src, 4) == b"GYL1" and num(src) == n and read(src) == b""
        out.write(u(0) * (n + 1))
print("Archive model, projected streams and synthetic inverse verified")
