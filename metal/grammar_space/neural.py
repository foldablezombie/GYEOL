"""Integer-representable fp16 projections. Timing includes prediction,
packing, and reassembly. The plan reports preference, not a device trace."""

from pathlib import Path
import csv, sys, json, time
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
from model import ROOT


def create(basis, units):
    # Integer factorization of each event weight into four base-4 digits.
    # Larger conv graph for the accelerator. All partial sums stay <=2032.
    b = basis.T.astype("i")
    digits = np.concatenate([(b // (4**j)) % 4 for j in range(4)], axis=0).astype("e")
    eye = np.eye(256, dtype="e")
    combine = np.concatenate([(4**j) * eye for j in range(4)], axis=1).astype("e")

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 16, 8, 64), dtype=types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def net(x):
        z = mb.conv(x=x, weight=digits[:, :, None, None].copy(), name="digits")
        return mb.conv(
            x=mb.relu(x=z), weight=combine[:, :, None, None].copy(), name="predict"
        )

    model = ct.convert(
        net,
        convert_to="mlprogram",
        compute_units=units,
        minimum_deployment_target=ct.target.macOS14,
    )
    plan = MLComputePlan.load_from_path(
        model.get_compiled_model_path(), compute_units=units
    )
    devices = {}
    for op in plan.model_structure.program.functions["main"].block.operations:
        if op.operator_name == "const":
            continue
        use = plan.get_compute_device_usage_for_mlprogram_operation(op)
        devices[str(len(devices)) + "-" + op.operator_name] = (
            type(use.preferred_compute_device).__name__ if use else "unknown"
        )
    return model, devices


def run(model, data, idx):
    padded = np.pad(data, ((0, (-len(data)) % 512), (0, 0))).astype("e")
    scores = np.empty((len(padded), 256), "e")
    ms = 0
    for i in range(0, len(padded), 512):
        x = np.ascontiguousarray(padded[i : i + 512].T.reshape(1, 16, 8, 64))
        start = time.perf_counter()
        y = next(iter(model.predict({"x": x}).values()))
        ms += 1000 * (time.perf_counter() - start)
        scores[i : i + 512] = y.reshape(256, -1).T
    if not np.all(np.isfinite(scores)) or not np.all(scores == np.rint(scores)):
        raise ArithmeticError("non-integer projection")
    out = scores[: len(data)].astype("<u4")
    if idx is not None:
        out = out[idx[:, 0]] + out[idx[:, 1]] + out[idx[:, 2]] + out[idx[:, 3]]
    return out, ms, padded.nbytes, scores.nbytes


writer = csv.writer(sys.stdout)
writer.writerow(
    "dataset device mode round rows input_B output_B lookup_B core_ms wall_ms mismatches".split()
)
plans = {}
for ds in ("sim", "real"):
    f = ROOT / ds
    labels = np.fromfile(f / "ids.native", "<u4").reshape(-1, 4)
    ref = np.fromfile(f / "expect", "<u4").reshape(-1, 256)
    basis = np.fromfile(f / "basis", "u1").reshape(16, 256).astype("e")
    for tag, unit in [
        ("MLCPU", ct.ComputeUnit.CPU_ONLY),
        ("NE", ct.ComputeUnit.CPU_AND_NE),
    ]:
        t = time.perf_counter()
        model, dev = create(basis, unit)
        plans[ds + tag] = dict(devices=dev, setup_s=time.perf_counter() - t)
        for epoch in range(8):
            sharing = epoch % 4 in (1, 2)
            data = np.fromfile(
                f / ("bank.native" if sharing else "weights"), "u1"
            ).reshape(-1, 16)
            for i in range(-1, 5):
                t = time.perf_counter()
                result, ms, inp, output = run(model, data, labels if sharing else None)
                wall = 1000 * (time.perf_counter() - t)
                errors = int(np.count_nonzero(result != ref))
                if i >= 0:
                    writer.writerow(
                        [
                            ds,
                            tag,
                            "shared" if sharing else "direct",
                            i + (epoch // 2) * 5,
                            len(data),
                            inp,
                            output,
                            labels.nbytes if sharing else 0,
                            ms,
                            wall,
                            errors,
                        ]
                    )
                assert not errors, errors
            if sharing and tag == "NE":
                result.tofile(f / "ne.q")
            sys.stdout.flush()
(ROOT / "plan.json").write_text(json.dumps(plans, indent=2))
