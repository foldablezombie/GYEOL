#!/usr/bin/env python3
"""Audit all seeds and factor the observed code lengths in four complementary ways."""
import argparse
import math
import statistics
from pathlib import Path
from evaluate import inputs, require, rows, sha, write, SEEDS, MODES, CONTROL

FACTORS = ('tree', 'macro', 'middle', 'paper')


def contributions(cost):
    """Savings are positive. Shapley averages all 4! addition orders."""
    require(set(cost) == set(range(16)), 'missing mask')
    results = []
    for index, name in enumerate(FACTORS):
        bit = 1 << index
        phi = sum((cost[m] - cost[m | bit]) / (4*math.comb(3, bin(m).count('1')))
                  for m in cost if not m & bit)
        results.append(dict(factor=name, standalone=cost[0]-cost[bit],
                            sequential=cost[bit-1]-cost[2*bit-1],
                            conditional=cost[15-bit]-cost[15], shapley=phi))
    for key in ('sequential', 'shapley'):
        require(abs(sum(v[key] for v in results)-(cost[0]-cost[15]))<1e-5, key+' sum mismatch')
    return results


def aggregate(args):
    out = args.out
    records = inputs(args.graph, args.old)
    layout, subsets, attribution, traces, choices = [], [], [], [], []
    scores = rows(out/'scores.csv')
    require(len(scores) == 24 and len({(r['seed'],r['mode'],r['stage']) for r in scores}) == 24,
            'missing or duplicate results')
    for row in scores:
        seed, mode, stage = int(row['seed']), row['mode'], row['stage']
        ref = records[seed, 'metal_mdl']
        if mode in CONTROL:
            rec = records[seed, mode]
            require(row['coords_sha256'] == rec['coords_sha256'], 'control hash mismatch')
            seconds = rec['seconds']
            costs = {key: int(rec[key]) for key in ('base_bits','tree_bits','space_bits','joint_bits',
                    'base_verified_bytes','tree_verified_bytes','space_verified_bytes','joint_verified_bytes')}
        else:
            folder = out/f'{mode}-{seed}'
            require(sha(folder/(stage+'.bin')) == row['coords_sha256'], 'coordinate hash mismatch')
            times = rows(folder/'time.csv')[0]
            require([int(times[k]) for k in ('seed','n','edges','t0','t1')]==[seed,1000000,16558609,20,23],
                    'unexpected graph or cutoffs')
            seconds = times['seconds'] if stage=='level2' else ''
            codes = rows(folder/(stage+'-joint.csv'))
            require([r['family'] for r in codes]==['base','tree','space','joint','fixed'], 'joint code missing')
            costs = {r['family']+'_'+k: int(r[k]) for r in codes[:4] for k in ('bits','verified_bytes')}
        for prefix in ('tree', 'base'):
            for suffix in ('_bits', '_verified_bytes'):
                key = prefix+suffix
                require(costs[key]==int(ref[key]), 'inconsistent shared reference')
        layout.append(dict(**row,seconds=seconds,tree_sha256=ref['tree_sha256'],**costs))
    for mode in MODES:
        for seed in SEEDS:
            d = out/f'{mode}-{seed}'
            tag = dict(seed=seed, mode=mode)
            trace = rows(d/'trace.csv')
            for l in range(3):
                block = [r for r in trace if int(r['level'])==l]
                require([int(r['step']) for r in block]==list(range(9)), 'incomplete trajectory')
                for i, r in enumerate(block):
                    require(all(math.isfinite(float(x)) for x in r.values()), 'nonfinite trajectory')
                    if i:
                        require(float(r['bits_per_swap'])<float(block[i-1]['bits_per_swap']), 'bad step')
                    require(int(r['comparisons'])>0 and float(r['length'])>0, 'empty level')
                    traces.append(dict(**tag, **r))
            tables = {}
            for precision, filename in [('fixed5','fixed5.csv'), ('fit','subsets.csv')]:
                costs = {}
                for r in rows(d/filename):
                    data = {k:int(v) for k,v in r.items()}
                    m = data['mask']
                    require(m not in costs and data['verified_bytes']>0, 'duplicate or unverified mask')
                    if precision=='fixed5':
                        require(data['b']==(5 if m&14 else 0), 'unexpected precision')
                    require(data['t']==(23 if m&1 else 0), 'depth mismatch')
                    require(data['total_bits']==4000160+sum(data[k+'_bits'] for k in
                            ('tree','space','count','rank')), 'missing side information')
                    costs[m]=data
                    subsets.append(dict(**tag,precision=precision,**data))
                tables[precision] = costs
                for col in ('total_bits','verified_bytes'):
                    values = {m:c[col] for m,c in costs.items()}
                    for stats in contributions(values):
                        attribution.append(dict(**tag,precision=precision,measure=col,**stats))
            costs = tables['fit']
            for mask, candidate in costs.items():
                fixed = tables['fixed5'][mask]
                require(candidate['total_bits']<=fixed['total_bits'], 'missed 5-bit candidate')
                if fixed['b']==candidate['b']:
                    require(candidate==fixed, 'inconsistent matched precision')
            stream = d/'selected.arh'
            winner = min(costs,key=lambda m:costs[m]['verified_bytes'])
            estimator = min(costs,key=lambda m:costs[m]['total_bits'])
            with stream.open('rb') as file:
                require(file.read(13)[12]==winner, 'wrong selected stream')
            require(stream.stat().st_size==costs[winner]['verified_bytes'], 'byte mismatch')
            graph_sha = (d/'verified.txt').read_text().split()[0]
            require(graph_sha==sha(args.graph/'adj.bin'), 'adjacency not recovered')
            choices.append(dict(**tag,estimate_mask=estimator,estimate_bits=costs[estimator]['total_bits'],
                                bytes_mask=winner,verified_bytes=stream.stat().st_size,
                                stream_sha256=sha(stream),adj_sha256=graph_sha))
    dest = out/'results'
    dest.mkdir(exist_ok=True)
    for name, data in [('1m',layout),('subsets',subsets),('attribution',attribution),
                       ('trace',traces),('selected',choices)]:
        write(dest/f'hierarchy-{name}.csv', data)
    def means(data, group, columns):
        for k in sorted(set(tuple(r[a] for a in group) for r in data)):
            selected = [r for r in data if tuple(r[a] for a in group)==k]
            require(len(selected)==3, 'seed count')
            print(*k, *(round(statistics.mean(float(r[a]) for r in selected),7) for a in columns))
    means(layout, ('mode','stage'), ('edge_at_10_tie_avg','field_at_10_tie_avg','ratio','cutoff_ties',
                                     'space_bits','joint_bits','space_verified_bytes','joint_verified_bytes'))
    means(attribution, ('precision','mode','measure','factor'), ('standalone','sequential','conditional','shapley'))
    means(choices, ('mode',), ('estimate_bits','verified_bytes'))
    means([t for t in traces if t['step'] in ('0','8')], ('mode','level','step'),
          ('bits_per_swap','comparisons','relative_cg_residual'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('graph','old','out'):
        parser.add_argument(arg,type=Path)
    aggregate(parser.parse_args())
