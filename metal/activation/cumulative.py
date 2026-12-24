"""Factorial controls with initial rather than previous-month support as anchor."""

from law_m import PARTS, Memory, read, save, np, Path, sys, I, queries, metrics
from dynamics import CUMULATIVE, rollout
from run_m import receive
from tune import load
import struct


def run(t, out, part):
    g, h, _ = load(t / "base" / part)
    y, q, ix, n = queries(g)
    folder = out / part
    rows = read(folder / "layout.json")["rows"]["mixed128"]
    z = np.load(folder / "z.npy")
    month = np.load(folder / "clock.npy")[q]
    order = np.argsort(month[ix], kind="stable")
    base = np.load(folder / "base.npy")
    X = np.load(folder / "mixed128.npy")
    extra = {}
    for j, label in enumerate(CUMULATIVE):

        def sim(index, reveal, inspect):
            return rollout(Memory(z, rows, g.arcs), X, q, month, index, base, label, reveal, inspect)

        p, _, _ = sim(ix, lambda events, *_: y[events, 1], False)
        rule = struct.pack("<BBHBH", 180 + j, h, 4096, max(map(len, rows)), len(rows))
        file = folder / (label + ".jc")
        row = I.archive(file, 42, rule, p, y[order], ix[order])
        back = receive(file, rule, g, q, month, sim)
        np.testing.assert_array_equal(back, y)
        per = np.stack([metrics(v, y[ix == i, 1]) for i, v in enumerate(p)])
        np.save(folder / (label + ".per.npy"), per)
        row.update(
            r10=per[:, 0].mean(),
            mrr=per[:, 1].mean(),
            event_bits=np.average(per[:, 2], weights=n),
            net_B=(folder / "M0.jc").stat().st_size - row["archive_B"],
        )
        extra[label] = row
    save(folder / "cumulative.json", extra)
    print(part, "verified", flush=True)


if __name__ == "__main__":
    for part in sys.argv[3:] or PARTS:
        run(Path(sys.argv[1]), Path(sys.argv[2]), part)
