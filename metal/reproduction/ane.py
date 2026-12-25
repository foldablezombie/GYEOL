"""Finish the Boolean witness contraction using the local rule and its reversed counterpart."""

import json, sys, time
from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.models.compute_plan import MLComputePlan
from coremltools.converters.mil.mil import types

P, N = 16902, 40000
a = Path(sys.argv[1])
data = np.fromfile(a / "features", "u1").reshape(N, 896)
law = data[:, 512:].reshape(N, 6, 64)
hidden = np.fromfile(a / "hidden", "u1")
support = np.memmap(a / "witness", "u1", "r", shape=(N, 2, 64, 81))
# The consensus law records the modal destination at each ordered pair of roles.
freq = np.stack([(law[:P, 1] == k).sum(0) for k in range(1, 9)], 1)
h = np.eye(8, dtype=np.float32)[freq.argmax(1)]
h[freq.max(1) == 0] = 0
# Marginalize the joint histogram of ordered and swapped endpoints.
# Pack eight independent rows. 0 is a missing result, not a real symbol.
block = np.zeros((16, 81), "f")
for j in range(81):
    if j // 9:
        block[j // 9 - 1, j] = 1
    if j % 9:
        block[8 + j % 9 - 1, j] = 1
weight = np.kron(np.eye(8, dtype="f"), block).astype("e")
B = 800


@mb.program(
    input_specs=[mb.TensorSpec(shape=(1, 648, B // 8, 64), dtype=types.fp16)],
    opset_version=ct.target.macOS14,
)
def program(x):
    return mb.conv(x=x, weight=weight[:, :, None, None], name="reproduction")


unit = ct.ComputeUnit.CPU_AND_NE
t = time.monotonic()
model = ct.convert(
    program,
    convert_to="mlprogram",
    minimum_deployment_target=ct.target.macOS14,
    compute_units=unit,
)
plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=unit)
usage = {}
for op in plan.model_structure.program.functions["main"].block.operations:
    if op.operator_name == "const":
        continue
    u = plan.get_compute_device_usage_for_mlprogram_operation(op)
    usage[op.operator_name] = (
        type(u.preferred_compute_device).__name__ if u else "unspecified"
    )
print(usage, flush=True)
assert any("NeuralEngine" in d for d in usage.values()), usage
if sys.argv[2:] == ["bench"]:
    from bench_ane import compare

    compare(a, support, model, block, B)
    raise SystemExit(0)
info = dict(plan=usage, compute_units=unit.name, setup_s=time.monotonic() - t)
out = np.zeros((N, 2, 64, 2), dtype=np.uint8)
mi = verify = pack = 0
for j in range(0, N, B // 2):
    t = time.monotonic()
    x = np.asarray(support[j : j + B // 2]).reshape(B, 64, 81).astype("f")
    buf = np.ascontiguousarray(
        x.reshape(B // 8, 64, 648).transpose(2, 0, 1)[None], dtype=np.float16
    )
    pack += time.monotonic() - t
    t = time.monotonic()
    pred = (
        next(iter(model.predict({"x": buf}).values()))[0]
        .transpose(1, 2, 0)
        .reshape(B, 64, 16)
    )
    mi += time.monotonic() - t
    t = time.monotonic()
    # Exact integer sums <=64, no tolerance. The returned Core ML tensor feeds the scorer.
    assert np.array_equal(pred, x @ block.T)
    verify += time.monotonic() - t
    votes = pred.reshape(B // 2, 2, 64, 2, 8)
    out[j : j + B // 2] = np.where(votes.max(-1) > 0, votes.argmax(-1) + 1, 0)
law[:, 3] = out[:, 0, :, 0]
data.tofile(a / "contracted")
out.tofile(a / "predicted")
np.savetxt(a / "consensus.csv", freq, fmt="%d", delimiter=",")
idx = np.arange(P, N)
mask = hidden[P:]
truth = law[idx, 1, mask]
support_mask = truth > 0
pred = out[idx, 1, mask]
valid = pred[:, 0] > 0
info.update(
    predict_s=mi,
    packing_s=pack,
    cpu_check_s=verify,
    values=N * 2 * 64 * 16,
    documents=N,
    held_out=int(support_mask.sum()),
    covered=int((support_mask & valid).sum()),
)
for label, v in [
    ("normal", pred[:, 0]),
    ("swapped", pred[:, 1]),
    ("marginal", h.argmax(1)[mask] + 1),
]:
    info[label] = int(((truth == v) & support_mask).sum())
info["unique_pairs"] = int(
    (
        np.fromfile(a / "partition", "i").reshape(N, 3)[:, 1]
        == np.fromfile(a / "partition", "i").reshape(N, 3)[:, 2]
    ).sum()
)
print(info)
(a / "ane.json").write_text(json.dumps(info, indent=2))
