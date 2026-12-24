#!/usr/bin/env python3
"""Paired layout experiments. Requires numpy and scipy only for offline evaluation."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree


MODES = {
    'mera2': (),
    'force': ('0.75', '0', 'tree'),
    'metric': ('0', '0.75', 'tree'),
    'both': ('0.75', '0.75', 'tree'),
    'shuffle': ('0.75', '0.75', 'shuffle'),
}


# Independent factors for the field-only experiment. Always use theta=0.
GEOMETRY = {
    'metal_field': ('unit', 1),
    'metal_curvature': ('unit', 2),
    'metal_strength': ('strength', 1),
    'metal_strength_curvature': ('strength', 2),
}

LEARNED = {'metal_mdl', 'metal_mdl_fixed'}

METAL = {
    'metal': ('pullback_metal', 'tree'),
    'metal_none': ('pullback_metal', 'tree'),
    **{name: ('pullback_metal', 'tree') for name in GEOMETRY},
    'metal_mdl': ('pullback_metal', 'mdl'),
    'metal_mdl_fixed': ('pullback_metal', 'mdl_fixed'),
    'metal_both': ('pullback_metal', 'tree'),
    'metal_plain': ('pullback_metal', 'plain'),
    'metal_shuffle': ('pullback_metal', 'shuffle'),
    'metal_fine': ('pullback_fine', 'tree'),
}


def validate_trace(path, theta, field):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or int(rows[0]['step']) != 0:
        raise ValueError(f'Missing initial energy in {path}')
    prev = math.inf
    for step, row in enumerate(rows):
        energy = float(row['free_energy'])
        u = float(row.get('field_energy', 0))
        expected = float(row['attraction']) + u - 0.5 * theta * float(row['logdet_pair'])
        if (not math.isclose(energy, expected, abs_tol=1.e-6, rel_tol=1.e-8)
                or (u <= 0 if field else u != 0)):
            raise ValueError(f'Wrong field or entropy contribution at {path}, step {step}')
        if (int(row['step']) != step or not all(math.isfinite(float(v)) for v in row.values())
                or not energy < prev or not 0 <= float(row['residual']) <= 1e-4):
            raise ValueError(f'Invalid energy or solve at {path}, step {step}')
        prev = energy


def score(coords, graph, *, average_ties=False):
    # Labels are only accessed here, after the simulator has written the layout.
    stars = np.fromfile(coords, offset=12, dtype=[
        ('xyz', '<i2', 3), ('field', 'u1'), ('domain', 'u1'), ('cite', 'u1'),
        ('connected', 'u1'), ('community', 'i1'), ('score', 'u1')])
    n = len(stars)
    path = graph / 'adj.bin'
    offsets = np.memmap(path, mode='r', dtype='<u8', shape=n+1, offset=16)
    adj = np.memmap(path, mode='r', dtype='<u4', offset=16+8*(n+1))
    if len(adj) != offsets[-1] or not np.array_equal(np.diff(offsets)>0, stars['connected']):
        raise ValueError('Graph and coordinates do not match')
    eligible = np.flatnonzero(stars['connected'] & (stars['field']>0) & (stars['domain']>0))
    xyz = stars['xyz'][eligible].astype(np.float64)
    labels = stars['field'][eligible]
    domains = stars['domain'][eligible]
    rng = np.random.default_rng(42)
    a = rng.integers(len(xyz), size=300000)
    b = (a + rng.integers(1, len(xyz), size=len(a))) % len(xyz)
    dist = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    ratio = dist[domains[a] != domains[b]].mean() / dist[labels[a] == labels[b]].mean()

    # Query up to 20,000 fixed nodes, remove the query itself even at identical positions.
    q = rng.choice(len(xyz), min(20000, len(xyz)), replace=False)
    tree = cKDTree(xyz)
    d, idx = tree.query(xyz[q], k=12)
    rows, cols = np.where(idx == q[:, None])
    d[rows, cols] = np.inf
    # Break distance ties with the project index within this candidate set.
    order = np.lexsort((idx, d))
    cand = np.take_along_axis(idx, order, axis=1)[:, :10]
    sorted_d = np.take_along_axis(d, order, axis=1)
    field_hits = (labels[cand] == labels[q, None]).mean()
    edge_hits = 0
    for u, neighbors in zip(eligible[q], eligible[cand]):
        row = adj[offsets[u]:offsets[u+1]]
        edge_hits += np.count_nonzero(np.isin(neighbors, row))
    tied = sorted_d[:,9] == sorted_d[:,10]
    extra = {}
    if average_ties:
        # Include *all* tied candidates, including those beyond the k=12 query.
        # Distances squared in the output coordinates are exact integers here.
        direct, same = float(edge_hits), float(field_hits * cand.size)
        for row_id in np.flatnonzero(tied):
            v = q[row_id]
            ids = np.asarray(tree.query_ball_point(xyz[v], sorted_d[row_id,9]+1.e-8))
            ids = ids[ids != v]
            d2 = np.sum((xyz[ids]-xyz[v])**2, axis=1)
            at_cutoff = d2 == d2.max()
            weight = np.ones(len(ids))
            weight[at_cutoff] = (10 - (~at_cutoff).sum()) / at_cutoff.sum()
            u = eligible[v]
            links = adj[offsets[u]:offsets[u+1]]
            close = cand[row_id]
            same += (weight * (labels[ids] == labels[v])).sum() - (labels[close] == labels[v]).sum()
            direct += ((weight * np.isin(eligible[ids], links)).sum()
                       - np.isin(eligible[close], links).sum())
        extra = dict(edge_at_10_tie_avg=direct/cand.size, field_at_10_tie_avg=same/cand.size)
    return dict(eligible=len(eligible), ratio=float(ratio), field_at_10=float(field_hits),
                edge_at_10=edge_hits / cand.size, cutoff_ties=float(tied.mean()),
                coords_sha256=hashlib.sha256(coords.read_bytes()).hexdigest(), **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--exe', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43,44,45,46])
    parser.add_argument('--modes', nargs='+', choices=[*MODES, *METAL], default=list(MODES))
    parser.add_argument('--theta', type=float, default=0.75)
    parser.add_argument('--mesh-side', type=int, choices=[64,128], default=128)
    parser.add_argument('--mesh-step', type=float, default=0.25,
                        help='fixed dimensionless mesh spacing for field modes')
    parser.add_argument('--length', type=float, default=100.0)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--budget-seconds', type=float,
                        help='target layout time, tested after each fine step, --steps is still a hard ceiling')
    args = parser.parse_args()
    if LEARNED.intersection(args.modes) and args.budget_seconds is not None:
        parser.error('metal_mdl requires complete model selection passes')
    if args.budget_seconds is not None and (not math.isfinite(args.budget_seconds)
            or args.budget_seconds <= 0 or not set(args.modes) <= {'mera2', *METAL}):
        parser.error('positive time target requires mera2 or Metal modes')
    if (args.steps < 1 or not math.isfinite(args.theta) or args.theta < 0
            or not math.isfinite(args.length) or args.length <= 0):
        parser.error('positive steps and length, nonnegative finite theta required')
    if not math.isfinite(args.mesh_step) or args.mesh_step <= 0:
        parser.error('positive finite mesh step required')
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.modes)) != len(args.modes):
        parser.error('duplicate seed or mode')
    if args.exe is None:
        args.exe = Path('sim_metal_3d' if any(mode in METAL for mode in args.modes) else 'sim_cosmic_3d')
    if not args.exe.is_file():
        parser.error(f'Build the simulator first. Missing {args.exe}')
    graph = args.graph.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((graph/'manifest.json').read_text())
    for name in ('nodes.bin', 'adj.bin'):
        if hashlib.sha256((graph/name).read_bytes()).hexdigest() != manifest['sha256'][name]:
            raise ValueError('Mismatched binary: ' + name)
    (out/'input.json').write_text(json.dumps(manifest, indent=2)+'\n')
    config = dict(modes=args.modes, seeds=args.seeds, theta=args.theta, length=args.length,
                  steps=args.steps, mesh_step=args.mesh_step, mesh_side=args.mesh_side,
                  budget_seconds=args.budget_seconds,
                  geometry={m: GEOMETRY.get(m, ('strength', 2)) for m in args.modes
                            if m in GEOMETRY or m in LEARNED},
                  learned={m:dict(theta=0, search=(m == 'metal_mdl')) for m in args.modes if m in LEARNED},
                  exe_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest())
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    with (out/'runs.csv').open('w', newline='') as table:
        writer = None
        for step, seed in enumerate(args.seeds):
            # Rotate the start order to spread timing effects across the configurations.
            i = step % len(args.modes)
            for mode in args.modes[i:]+args.modes[:i]:
                run = f'{mode}-{seed}'
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    work = Path(temp)
                    for name in ('nodes.bin', 'adj.bin'):
                        (work/name).symlink_to(graph/name)
                    if mode in METAL:
                        cli_mode, affinity = METAL[mode]
                        theta = 0.0 if mode == 'metal_none' or mode in LEARNED or mode in GEOMETRY else args.theta
                        params = (str(theta), str(args.length), affinity)
                        field = mode in GEOMETRY or mode in LEARNED or mode == 'metal_both'
                        if field:
                            params += ('field', str(args.mesh_step), str(args.mesh_side))
                        if mode in GEOMETRY or mode in LEARNED:
                            mass, power = GEOMETRY.get(mode, ('strength', 2))
                            params += (mass, str(power))
                    else:
                        cli_mode = 'mera2' if mode == 'mera2' else 'mera2_arith'
                        params = MODES[mode]
                    cmd = [args.exe.resolve(), work, '9999999', '195', cli_mode, str(seed),
                           '60', '0.45', '0.45', '28', str(args.steps), *params]
                    if args.budget_seconds:
                        cmd.extend(['--budget-seconds', str(args.budget_seconds)])
                    started = time.monotonic()
                    with (out/(run+'.log')).open('wb') as log:
                        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
                    elapsed = time.monotonic() - started
                    if mode in METAL:
                        for level in ([0] if mode == 'metal_fine' else [1, 0]):
                            trace = out / f'{run}-L{level}.csv'
                            (work/f'pullback-L{level}.csv').replace(trace)
                            validate_trace(trace, theta, field)
                    if mode in LEARNED:
                        for path in work.glob('mdl-*'):
                            if path.name.startswith('mdl-coarse-'):
                                validate_trace(path, 0, True)
                            path.replace(out/f'{run}-{path.name}')
                    coords = work / 'coords_3d.bin'
                    result = dict(seed=seed, mode=mode, seconds=round(elapsed,3), **score(coords, graph))
                    if args.budget_seconds:
                        timing = re.search(r'\[budget\] L0 steps=(\d+) elapsed=([\d.]+)',
                                           (out/(run+'.log')).read_text())
                        if not timing:
                            raise ValueError(f'{run} finished before the time target. Check stop or increase --steps.')
                        result.update(fine_steps=int(timing[1]), layout_seconds=float(timing[2]))
                    coords.replace(out/(run+'.bin'))
                if writer is None:
                    writer = csv.DictWriter(table, fieldnames=result.keys(), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(result)
                table.flush()
                print(f"{run} {elapsed:.1f}s  ratio {result['ratio']:.4f}  "
                      f"field@10 {result['field_at_10']:.4f}  edge@10 {result['edge_at_10']:.4f}", flush=True)


if __name__ == '__main__':
    main()
