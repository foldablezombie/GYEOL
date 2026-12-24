#!/usr/bin/env python3
"""Pool compatible experiment directories. Run after compare_mera2.py. Needs NumPy."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path
import statistics
import sys

import numpy as np


def compression(exe, adjfile, coords, mode, seed, curves):
    text = subprocess.check_output([exe, adjfile, coords], text=True)
    rows = list(csv.DictReader(text.splitlines()))
    if [int(r['depth']) for r in rows] != list(range(17)):
        raise ValueError('Incomplete compression curve')
    start = int(rows[0]['bits'])
    best = min(rows, key=lambda r: int(r['bits']))
    for sample in rows:
        if int(sample['selected']) != (sample is best):
            raise ValueError('Incorrect depth selection')
        curves.append(dict(mode=mode, seed=seed, **sample))
    bits = int(best['bits'])
    packed_start, packed = int(rows[0]['packed_bytes']), int(best['packed_bytes'])
    return dict(depth=best['depth'], baseline_bits=start, bits=bits,
                percent_saved=round(100*(1-bits/start), 6),
                baseline_bytes=packed_start, packed_bytes=packed,
                packed_percent_saved=round(100*(1-packed/packed_start), 6))


def geometry_log(log, level, config, mass, power):
    prefix = f'[metal] {level} '
    if f'{prefix}mass={mass} metric_power={power}\n' not in log:
        raise ValueError(f'Incorrect mass or metric power at {level}')
    lines = [l for l in log.splitlines() if l.startswith(prefix)]
    values = dict(re.findall(r'(\w+)=([^\s]+)', '\n'.join(lines)))
    timed = level == 'L0' and config.get('budget_seconds')
    allowed_stops = ('time_limit',) if timed else ('budget','stationary','converged')
    if (float(values['theta']) != 0 or values['affinity'] != 'tree'
            or not np.isclose(float(values['mesh_step']), config['mesh_step'])
            or not np.isclose(float(values['length']), config['length'])
            or int(values['mesh_side']) != config['mesh_side']
            or values['stop'] not in allowed_stops):
        raise ValueError(f'Incorrect field settings or failed line search at {level}')
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph', type=Path)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--check-ties', action='store_true',
                        help='re-score coordinates with fractional credit for all cutoff ties')
    design = parser.add_mutually_exclusive_group()
    design.add_argument('--geometry', action='store_true',
                        help='require mera2 and four field-only mass/metric modes per seed')
    parser.add_argument('--compression', type=Path, metavar='EXE',
                        help='compiled metal/compression.cpp for undirected graph bit estimates')
    parser.add_argument('--depths', type=Path, metavar='CSV', help='write all resolution costs')
    design.add_argument('--factorial', action='store_true',
                        help='require one mera2 baseline and all four paired field modes per seed')
    args = parser.parse_args()
    strict = args.factorial or args.geometry
    if bool(args.compression) != bool(args.depths):
        parser.error('specify --compression and --depths together')
    if args.depths and args.depths.exists():
        parser.error(f'depth output already exists: {args.depths}')
    curves = []
    if args.check_ties or strict:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from compare_mera2 import GEOMETRY, score, validate_trace
    graph = args.graph
    meta = json.loads((graph/'manifest.json').read_text())
    n = meta['nodes']
    adjfile = graph/'adj.bin'
    if hashlib.sha256(adjfile.read_bytes()).hexdigest() != meta['sha256']['adj.bin']:
        raise ValueError('adjacency hash mismatch')
    off = np.memmap(adjfile, '<u8', 'r', offset=16, shape=n+1)
    adj = np.memmap(adjfile, '<u4', 'r', offset=16+8*(n+1))
    # Keep both endpoint degree distributions fixed. This diagnostic is independent of labels.
    rng = np.random.default_rng(42)
    slots = rng.integers(0, len(adj), size=300000, dtype=np.uint64)
    i = np.searchsorted(off, slots, side='right')-1
    j = adj[slots]
    shuffled = rng.permutation(j)
    results = []
    by_mode = {}
    seen = set()
    paired = {}
    settings = {}
    starts = {}
    conditions = {'mera2','metal_none','metal','metal_field','metal_both'}
    if args.geometry:
        conditions = {'mera2', *GEOMETRY}
    for folder in args.runs:
        source = json.loads((folder/'input.json').read_text())
        for name in ('nodes.bin', 'adj.bin'):
            if source['sha256'][name] != meta['sha256'][name]:
                raise ValueError(f'Different graph used in {folder}')
        config = None  # Historical CPU-only baselines predate config.json.
        with (folder/'runs.csv').open() as f:
            for row in csv.DictReader(f):
                run = f"{row['mode']}-{row['seed']}"
                if run in seen:
                    raise ValueError(f'Duplicate run {run}')
                seen.add(run)
                mode, seed = row['mode'], row['seed']
                if strict:
                    if mode not in conditions:
                        raise ValueError(f'Unexpected condition {mode}')
                    if config is None and (args.geometry or mode != 'mera2'):
                        config = json.loads((folder/'config.json').read_text())
                    paired.setdefault(seed, set()).add(mode)
                    if args.geometry:
                        target = config.get('budget_seconds')
                        if target != settings.setdefault('budget_seconds',target):
                            raise ValueError(f'Mismatched time target in {run}')
                        if target and not (target <= float(row['layout_seconds']) <= float(row['seconds'])+0.001):
                            raise ValueError(f'Wrong layout timer in {run}')
                        for key in ('steps','exe_sha256'):
                            if config[key] != settings.setdefault(key,config[key]):
                                raise ValueError(f'Mismatched {key} in {run}')
                        if int(seed) not in config['seeds'] or mode not in config['modes']:
                            raise ValueError(f'Undeclared run {run}')
                        row['mass'], row['metric_power'] = GEOMETRY.get(mode, ('', ''))
                        if mode in GEOMETRY:
                            if config['geometry'][mode] != list(GEOMETRY[mode]):
                                raise ValueError(f'Mismatched geometry in {run}')
                            log = (folder/(run+'.log')).read_text()
                    if mode != 'mera2':
                        field = args.geometry or mode in ('metal_field', 'metal_both')
                        entropy = mode in ('metal', 'metal_both')
                        theta = float(config['theta']) if entropy else 0
                        if entropy and not theta > 0:
                            raise ValueError(f'Missing entropy in {run}')
                        keys = ['length','steps'] + (['theta'] if entropy else []) + (['mesh_step','mesh_side'] if field else [])
                        for key in keys:
                            if config[key] != settings.setdefault(key,config[key]):
                                raise ValueError(f'Mismatched {key} in {run}')
                coords = folder/(run+'.bin')
                if hashlib.sha256(coords.read_bytes()).hexdigest() != row['coords_sha256']:
                    raise ValueError(f'Coordinate hash mismatch for {run}')
                if args.compression:
                    row.update(compression(args.compression.resolve(), adjfile, coords, mode, seed, curves))
                if args.check_ties:
                    scored = score(coords, graph, average_ties=True)
                    for key in ('field_at_10','edge_at_10','cutoff_ties','ratio'):
                        if not np.isclose(scored[key], float(row[key]), rtol=0, atol=1.e-12):
                            raise ValueError(f'Inconsistent {key} for {run}')
                    for key in ('edge_at_10_tie_avg', 'field_at_10_tie_avg'):
                        row[key] = scored[key]
                points = np.memmap(coords, '<i2', 'r', offset=12, shape=(n,6))[:,:3]
                a = points[i].astype(float)
                edge = np.linalg.norm(a-points[j], axis=1).mean()
                null = np.linalg.norm(a-points[shuffled], axis=1).mean()
                row['edge_length_ratio'] = round(edge/null, 7)
                for level in ('L1','L0'):
                    trace = folder/f'{run}-{level}.csv'
                    for what in ('steps','initial','final','max_residual'):
                        row[f'{level}_{what}'] = ''
                    if args.geometry:
                        for key in ('mean_pcg','backtracks','max_exterior','shared_bytes','stop'):
                            row[f'{level}_{key}'] = ''
                    if strict and mode != 'mera2':
                        validate_trace(trace, theta, field)
                    if trace.exists():
                        with trace.open() as tf:
                            steps = list(csv.DictReader(tf))
                        if args.geometry and mode in GEOMETRY:
                            info = geometry_log(log, level, config, *GEOMETRY[mode])
                            if int(info['accepted']) != len(steps)-1 or (info['stop']=='budget' and
                                    len(steps)-1 != (80 if level=='L1' else config['steps'])):
                                raise ValueError(f'Wrong step count for {trace}')
                            if info['stop']=='time_limit' and int(row['fine_steps']) != len(steps)-1:
                                raise ValueError(f'Timer and step count disagree in {trace}')
                            row[f'{level}_mean_pcg'] = round(sum(int(v['pcg']) for v in steps)/max(len(steps)-1,1), 4)
                            row[f'{level}_backtracks'] = sum(int(v['backtracks']) for v in steps)
                            row[f'{level}_max_exterior'] = info['max_exterior_including_trials']
                            row[f'{level}_shared_bytes'] = info['final_shared_bytes']
                            row[f'{level}_stop'] = info['stop']
                        if strict and level == 'L1' and mode != 'mera2':
                            # Changing G changes logdet even at identical positions.
                            keys = ('attraction',) if args.geometry else ('attraction','logdet_pair')
                            for key in keys + (('field_energy',) if field else ()):
                                value = float(steps[0][key])
                                if not np.isclose(value, starts.setdefault((seed,key),value), rtol=1.e-6):
                                    raise ValueError(f'Inconsistent initial {key} in {run}')
                        energies = [float(v['free_energy']) for v in steps]
                        peak = max(float(v['residual']) for v in steps)
                        if peak > 1.e-4 or not np.all(np.diff(energies)<0):
                            raise ValueError(f'Invalid step in {trace}')
                        row[f'{level}_steps'] = len(steps)-1
                        row[f'{level}_initial'] = energies[0]
                        row[f'{level}_final'] = energies[-1]
                        row[f'{level}_max_residual'] = peak
                results.append(row)
                by_mode.setdefault(row['mode'], []).append(row)
    if strict and (not paired or any(modes != conditions for modes in paired.values())):
        raise ValueError(f'Incomplete design: {paired}')
    if args.compression:
        if not results or len({(r['baseline_bits'],r['baseline_bytes']) for r in results}) != 1:
            raise ValueError('Expected one common degree-only baseline')
        with args.depths.open('x', newline='') as depth_file:
            writer = csv.DictWriter(depth_file, fieldnames=curves[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(curves)
    if results:
        writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    for mode, rows in by_mode.items():
        def avg(key):
            return statistics.mean(float(r[key]) for r in rows)
        print(f"{mode} n={len(rows)} seconds={avg('seconds'):.3f} "
              f"direct={avg('edge_at_10')*100:.4f}% field={avg('field_at_10')*100:.4f}% "
              f"separation={avg('ratio'):.4f} edge_length_ratio={avg('edge_length_ratio'):.4f}",
              file=sys.stderr)


if __name__ == '__main__':
    main()
