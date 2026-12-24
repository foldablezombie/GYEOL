#!/usr/bin/env python3
"""Recheck saved controls and rescore layouts without passing labels to the optimizer."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from compare_mera2 import score

SEEDS = [42, 43, 44]
MODES = ['warm', 'cold']
CONTROL = ['mera2', 'metal_strength_curvature', 'metal_mdl', 'metal_mdl_fixed']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, records[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def inputs(graph, old):
    results = ROOT / 'metal/results'
    meta = json.loads((results / 'openalex-1m-input.json').read_text())
    for file in ('adj.bin', 'nodes.bin'):
        require(sha(graph/file) == meta['sha256'][file], 'unexpected input ' + file)
    records = rows(results/'mdl-1m.csv') + rows(results/'mdl-fixed.csv')
    index = {(int(r['seed']), r['mode']): r for r in records}
    for seed in SEEDS:
        tree = sha(old/'full'/f'metal_mdl-{seed}-mdl-tree.bin')
        require(tree == index[seed, 'metal_mdl']['tree_sha256'], 'tree mismatch')
        fixed = fixed_dir(old, seed)
        require(tree == sha(fixed/f'metal_mdl_fixed-{seed}-mdl-tree.bin'), 'fixed tree mismatch')
    return index


def fixed_dir(old, seed):
    folder = old / f'fixed-{seed}'
    return folder if folder.is_dir() else old/'fixed'


def evaluate(graph, old, out):
    index = inputs(graph, old)
    result = []
    for seed in SEEDS:
        for mode in CONTROL:
            directory = {'metal_mdl': old/'full',
                         'metal_mdl_fixed': fixed_dir(old, seed)}.get(mode, old/'controls')
            path = directory/f'{mode}-{seed}.bin'
            ref = index[seed, mode]
            metrics = score(path, graph, average_ties=True)
            require(metrics['coords_sha256'] == ref['coords_sha256'], 'changed baseline')
            for col in ('edge_at_10_tie_avg', 'field_at_10_tie_avg', 'ratio', 'cutoff_ties'):
                require(math.isclose(metrics[col], float(ref[col]), abs_tol=1e-10), 'baseline '+col)
            result.append(dict(seed=seed, mode=mode, stage='control', **metrics))
            print(seed, mode, metrics['ratio'], flush=True)
    for seed in SEEDS:
        for mode in MODES:
            folder = out/f'{mode}-{seed}'
            for stage in ('initial', 'level2'):
                metrics = score(folder/(stage+'.bin'), graph, average_ties=True)
                require(metrics['eligible'] == 951108, 'bad label or connectivity mask')
                result.append(dict(seed=seed, mode=mode, stage=stage, **metrics))
                print(seed, mode, stage, metrics['edge_at_10_tie_avg'], metrics['ratio'], flush=True)
    write(out/'scores.csv', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('graph', 'old', 'out'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    evaluate(args.graph, args.old, args.out)
