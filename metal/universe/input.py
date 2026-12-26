from pathlib import Path
import json, struct
import numpy as np
from scipy import sparse as sp

d = Path("data-local/experiments")
u = d / "multi-u1"
a = d / "multi-t1"
p, n = 16902, 40000
v = n - p
year = np.fromfile(d / "multi-r1/meta", "i").reshape(n, 2)[:, 0]
hits = np.memmap(d / "multi-r1/retrieval", "f,i", "r", shape=(n, 6, 32))[:, 0]
ids = hits["f1"]
mask = (hits["f0"] > 0) & (ids >= 0) & (year[ids] < year[:, None])
if __name__ == "__main__":
    assert np.array_equal(ids[p:], np.load(a / "t0/plan.npz")["pool"][:, 0])
    assert (mask.sum(1)[p:] > 0).all()
    i, k = np.nonzero(mask)
    A = sp.csr_matrix((np.ones(len(i), np.int32), (i, ids[i, k])), shape=(n, n))
    A = A.maximum(A.T)
    A.sort_indices()
    print(A.nnz, year.min(), year.max(), sum(mask.sum(1) == 0))
    with (u / "adj.bin").open("wb") as f:
        f.write(struct.pack("<IIQ", 0x43574131, n, A.nnz // 2))
        A.indptr.astype("<u8").tofile(f)
        A.indices.astype("<u4").tofile(f)
    with (u / "nodes.bin").open("wb") as f:
        f.write(struct.pack("<II", 0x43574E31, n))
        for j in range(n):
            f.write(struct.pack("<QIfHBBHBB", j + 1, 0, 0.0, 0, 0, 0, 0, 0, 0))
