"""No category supervision. The three proxies quantify shapes of a display, not physical structures."""

from geometry import *
import csv


def unit(rng, m):
    direction = rng.normal(size=(m, 3))
    return direction / np.linalg.norm(direction, axis=1, keepdims=True)


def sample(x, k):
    # Common sample IDs and common unit-volume probes, fixed before scoring.
    rng = np.random.default_rng(3179)
    i = rng.choice(n, 8192, replace=False)
    probes = unit(rng, 16384) * (rng.random((16384, 1)) ** (1.0 / 3))
    tree = cKDTree(x)
    dist, idx = tree.query(x[i], k + 1)
    cloud = x[idx[:, 1:]]
    center = cloud.mean(1)
    delta = cloud - center[:, None, :]
    cov = delta.transpose(0, 2, 1) @ delta
    val, vec = np.linalg.eigh(cov)
    linear = (val[:, 2] - val[:, 1]) / np.maximum(val[:, 2], 1.0e-18)
    # Reject one-sided tips when measuring possible through-lines.
    along = ((cloud - x[i, None]) @ vec[:, :, 2:]).squeeze(-1)
    sides = np.minimum((along > 0).mean(1), (along < 0).mean(1)) * 2
    return np.array(
        [
            np.median(dist[:, -1]),
            (sides * linear).mean(),
            np.mean(tree.query(probes)[0] > (k / (n * 0.9)) ** (1 / 3)),
        ]
    )


def analysis():
    rows = []
    for tag in ["U0", "U1", "U2", "U3", "U4", "U5", "U6", "U7", "O2", "mera2", "Pool"]:
        x = np.load(u / (tag + ".xyz.npy"))
        for k in [12, 24, 48] if tag in ["U0", "U7", "mera2"] else [24]:
            obs = sample(x, k)
            rows.append([tag, k, "map", 0, *obs])
            radius = np.linalg.norm(x, axis=1, keepdims=True)
            for i in range(9):
                rows.append(
                    [
                        tag,
                        k,
                        "angular",
                        i,
                        *sample(radius * unit(np.random.default_rng(2200 + i), n), k),
                    ]
                )
            print(
                tag,
                k,
                obs,
                "angular",
                np.mean([row[-3:] for row in rows[-9:]], 0),
                flush=True,
            )
    for i in range(9):
        z, vals, empty = project(*graph("U7"), shuffle=np.random.default_rng(7220 + i))
        z -= np.median(z, axis=0)
        z /= np.quantile(np.linalg.norm(z, axis=1), 0.9)
        if i == 0:
            np.save(u / "Null.xyz.npy", z)
        for k in [12, 24, 48]:
            rows.append(["U7", k, "rewired", i, *sample(z, k)])
        print("rewired", i, rows[-2], flush=True)
    # Hold the candidate graph fixed. Only break the assignment of the
    # nonzero reproduction weights to the candidates within each row.
    j, weight = graph("U7")
    pm, ax, _ = labels()
    rates = []
    for i in range(9):
        active = weight > 0
        order = np.where(
            active, np.random.default_rng(8400 + i).random(weight.shape), 2
        ).argsort(axis=1)
        mixed = weight.copy()
        mixed[active] = np.take_along_axis(weight, order, axis=1)[
            np.arange(weight.shape[1]) < active.sum(1, keepdims=True)
        ]
        assert np.array_equal(mixed > 0, active)
        assert np.array_equal(np.sort(weight, axis=1), np.sort(mixed, axis=1))
        z, _, _ = project(j, mixed)
        z -= np.median(z, axis=0)
        z /= np.quantile(np.linalg.norm(z, axis=1), 0.9)
        rates.append([i, same(z, pm)[0], same(z, ax)[0]])
        for k in [12, 24, 48]:
            rows.append(["U7", k, "weights", i, *sample(z, k)])
        print("weights", i, rows[-2], rates[-1], flush=True)
    with (u / "weights.csv").open("w") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["seed_index", "pmc", "arxiv"])
        w.writerows(rates)
    with (u / "morph.csv").open("w") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["model", "k", "case", "seed_index", "radius", "line", "void"])
        w.writerows(rows)


if __name__ == "__main__":
    analysis()
