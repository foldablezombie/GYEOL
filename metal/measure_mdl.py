#!/usr/bin/env python3
"""Verify one or more paired MDL experiments and record all four code lengths."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_mera2 import score, validate_trace

D = 'metal_strength_curvature'
MDL = 'metal_mdl'
FAMILIES = ['base','tree','space','joint','fixed']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def require(ok, what):
    if not ok:
        raise ValueError(what)


def selected(folder, seed, level):
    rows = read(folder/f'{MDL}-{seed}-mdl-search-L{level}.csv')
    best = None
    for row in rows:
        for key in row:
            row[key] = float(row[key]) if key == 'length' else int(row[key])
        require(row['bits'] == min(row['space'], row['joint']), 'wrong drawable code')
        changed = best is None or row['bits'] < best['bits']
        require(row['improved'] == changed, 'incorrect checkpoint selection')
        if changed:
            best = row
    require(best is not None, 'empty search')
    return best, [dict(seed=seed,level=level,chosen=int(r is best),**r) for r in rows]


def evaluate(args, folder, run, coords, tree, dim, shuffle):
    with tempfile.TemporaryDirectory() as tmp:
        curve = Path(tmp)/'curve.csv'
        cmd = [args.codec.resolve(), args.graph/'adj.bin', coords, tree, run['seed'], str(dim), curve]
        result = subprocess.check_output(cmd+(['shuffle'] if shuffle else []), text=True)
        rows = list(csv.DictReader(io.StringIO(result)))
        require([r['family'] for r in rows] == FAMILIES, 'incomplete compression comparison')
        curves = read(curve)
    keyed = {row['family']: row for row in rows}
    for row in rows:
        for key in row:
            if key != 'family' and row[key]:
                row[key] = int(row[key])
        if not shuffle:
            require(row['verified_bytes'] > 0, 'no decoded bytes')
        if row['family'] != 'fixed':
            choices = [r for r in curves if (int(r['t'])>0)==(row['t']>0)
                       and (int(r['b'])>0)==(row['b']>0)]
            require(row['bits'] == min(int(r['bits']) for r in choices), 'incorrect minimum')
    require(keyed['fixed']['t'] == keyed['tree']['t'] and
            keyed['fixed']['b'] == keyed['space']['b'], 'unmatched marginal precisions')
    return keyed


def measure(args, seed, configs, runs):
    chosen, search = selected(args.new, seed, 1)
    fine, probes = selected(args.new, seed, 0)
    require(len(search)==5 and [r['axes'] for r in search[:3]] == [3,2,1], 'coarse candidates')
    require([p['step'] for p in probes] == [0, configs[MDL]['steps']//2, configs[MDL]['steps']],
            'missing fine checkpoint')
    require((chosen['axes'],chosen['length']) == (fine['axes'],fine['length']), 'inconsistent fine model')
    tree = args.new/f'{MDL}-{seed}-mdl-tree.bin'
    metrics, codes = [], []
    control = {}
    for mode in (MDL,D,'mera2'):
        folder = args.new if mode == MDL else args.controls
        run = f'{mode}-{seed}'
        rec = runs[mode,seed]
        coords = folder/(run+'.bin')
        recheck = score(coords, args.graph, average_ties=True)
        for key, value in recheck.items():
            if key in rec:
                require(value==rec[key] if isinstance(value,str) else
                        math.isclose(value,float(rec[key]),rel_tol=1e-12), 'bad score or hash '+run)
        dim = fine['axes'] if mode==MDL else 3
        traces = []
        if mode != 'mera2':
            text = (folder/(run+'.log')).read_text()
            affinity = 'mdl' if mode==MDL else 'tree'
            expected = 6 if mode==MDL else 2
            require(text.count('mass=strength metric_power=2')==expected and
                    text.count('affinity='+affinity+' ')==expected and
                    text.count('stop=budget')==expected, 'unexpected physics '+run)
            paths = ([folder/f'{run}-mdl-coarse-{j}.csv' for j in range(5)] if mode==MDL
                     else [folder/f'{run}-L1.csv'])
            if mode==MDL:
                require(sha(paths[chosen['candidate']])==sha(folder/f'{run}-L1.csv'),'bad L1 selection')
            paths.append(folder/f'{run}-L0.csv')
            for path in paths:
                validate_trace(path,0,True)
                trace = read(path)[1:]
                require(len(trace)==(configs[mode]['steps'] if path==paths[-1] else 80), 'short trace')
                traces.extend(trace)
            buffers = max(int(v) for v in re.findall(r'final_shared_bytes=(\d+)',text))
        measured = evaluate(args, folder, rec, coords, tree, dim, False)
        if mode==MDL:
            # Inside the solver L0 contains only the active vertices. The
            # offline bit count also pays for every isolated vertex.
            n = json.loads((folder/'input.json').read_text())['isolates']
            for name in FAMILIES[:4]:
                require(measured[name]['bits']==fine['degree' if name=='base' else name]+4*n,
                        'online/offline code mismatch '+name)
        shuffled = evaluate(args, folder, rec, coords, tree, dim, True)
        for name in ('base','space'):
            require(measured[name]['bits']==shuffled[name]['bits'],'permutation changed X or base')
        for name in ('base','tree'):
            require(control.setdefault(name,measured[name])==measured[name], 'inconsistent shared controls')
        for perm, source in ((0,measured),(721,shuffled)):
            codes.extend(dict(seed=seed,mode=mode,axes=dim,shuffle=perm,**c) for c in source.values())
        details = dict(seed=seed,mode=mode,axes=dim,length=fine['length'] if mode==MDL else
                       (configs[D]['length'] if mode==D else ''),selected_step=fine['step'] if
                       mode==MDL else configs[D]['steps'],seconds=rec['seconds'],**recheck,
                       tree_sha256=sha(tree),steps=len(traces) if traces else '',
                       max_residual=max((float(r['residual']) for r in traces),default=''),
                       peak_reported_buffer_bytes=buffers if traces else '')
        for key in ('bits','verified_bytes'):
            base,t,x,both,fixed = [measured[f][key] for f in FAMILIES]
            for family in FAMILIES:
                details[family+'_'+key] = measured[family][key]
            details.update({
                'tree_given_space_'+key: x-both, 'space_given_tree_'+key: t-both,
                'tree_given_space_fixed_'+key: x-fixed, 'space_given_tree_fixed_'+key: t-fixed,
                'shared_'+key: base-t-x+both})
        metrics.append(details)
        print(f"{run} {dim}D  T|X={details['tree_given_space_bits']:,}  "
              f"X|T={details['space_given_tree_bits']:,}  joint={details['joint_verified_bytes']:,} B",
              flush=True)
    write(args.dest/f'mdl-{seed}.csv', metrics)
    write(args.dest/f'mdl-codes-{seed}.csv', codes)
    write(args.dest/f'mdl-selection-{seed}.csv', search+probes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('graph','controls','new','codec','dest'):
        p.add_argument(name,type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    args=p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    inputs = {k:sha(args.graph/k) for k in ('nodes.bin','adj.bin')}
    configs, runs = {}, {}
    for folder, modes in ((args.controls,{'mera2',D}),(args.new,{MDL})):
        meta=json.loads((folder/'input.json').read_text())
        require(all(inputs[k]==meta['sha256'][k] for k in inputs), 'different input')
        config=json.loads((folder/'config.json').read_text())
        for mode in modes:
            configs[mode]=config
        for row in read(folder/'runs.csv'):
            mode=row['mode']
            key=mode,int(row['seed'])
            require(mode in modes and key not in runs, 'unexpected mode or duplicate')
            runs[key]=row
    for key in ('steps','length','mesh_step','mesh_side','budget_seconds'):
        require(configs[D][key]==configs[MDL][key],'different settings '+key)
    for seed in args.seeds:
        require(all((mode,seed) in runs for mode in configs),'missing condition')
        measure(args,seed,configs,runs)


if __name__=='__main__':
    main()
