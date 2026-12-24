#!/usr/bin/env python3
"""Pool verified seed tables, record depth concentration and optional figure."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import statistics

from measure_mdl import read, write, require, score, sha, validate_trace, D, MDL, FAMILIES

NAMES = {'mera2':'mera2', D:'D', MDL:'Metal MDL'}


def concentration(folder, seed):
    name=f'{MDL}-{seed}'
    log=(folder/f'{name}.log').read_text()
    summary=[]
    for level in (1,0):
        matches=re.findall(rf'\[mdl\] L{level} axes=\d+ tree_depth=(\d+) block=(\d+)',log)
        require(len(set(matches))==1,'inconsistent learned tree')
        t,w=map(int,matches[0])
        data = read(folder/f'{name}-mdl-affinity-L{level}.csv')
        grouped=defaultdict(lambda:[0,0,0.])
        for row in data:
            k=int(row['bucket'])
            edges=int(row['edges'])
            grouped[k][0]+=int(row['candidates'])
            grouped[k][1]+=edges
            grouped[k][2]+=edges*float(row['lift'])
        m=sum(row[1] for row in grouped.values())
        total=sum(row[2] for row in grouped.values())
        for k,(pairs,edges,weight) in sorted(grouped.items()):
            summary.append(dict(seed=seed,level=level,t=t,w=w,bucket=k,
                                candidates=pairs,edges=edges,edge_share=edges/m,
                                strength_share=weight/total))
    return summary


def ablation(graph, folder, new):
    # Only the arithmetic weights change relative to D. Verify that the learned
    # weights and the initial 3D trajectory match the first search candidate.
    entry, = read(folder/'runs.csv')
    seed=entry['seed']
    run='metal_mdl_fixed-'+seed
    require(entry['mode']=='metal_mdl_fixed','wrong control')
    require(sha(folder/f'{run}-mdl-tree.bin')==sha(new/f'{MDL}-{seed}-mdl-tree.bin'),
            'different initial tree')
    require(sha(folder/f'{run}-L1.csv')==sha(new/f'{MDL}-{seed}-mdl-coarse-0.csv'),
            'different 3D trajectory')
    for lv in (0,1):
        validate_trace(folder/f'{run}-L{lv}.csv',0,True)
        require(sha(folder/f'{run}-mdl-affinity-L{lv}.csv')==
                sha(new/f'{MDL}-{seed}-mdl-affinity-L{lv}.csv'), 'different learned weights')
    values=score(folder/f'{run}.bin', graph, average_ties=True)
    require(values['coords_sha256']==entry['coords_sha256'],'ablation coordinate hash changed')
    entry.update(values)
    codes=read(folder/'codes.csv')
    require([row['family'] for row in codes]==FAMILIES,'missing verified byte counts')
    for code in codes:
        for key in ('t','b','bits','verified_bytes'):
            entry[code['family']+'_'+key]=code[key]
    for key in ('bits','verified_bytes'):
        for name,other in (('tree','space'),('space','tree')):
            entry[f'{name}_given_{other}_{key}']=int(entry[other+'_'+key])-int(entry['joint_'+key])
    return entry


def figure(rows,output):
    from PIL import Image, ImageDraw, ImageFont
    bg='#0b1523'
    img=Image.new('RGB',(1820,885),bg)
    draw=ImageDraw.Draw(img)
    def label(x,y,value,size=32,color='#eef5fa',weight=4,anchor='lm'):
        font=ImageFont.truetype('/System/Library/Fonts/AppleSDGothicNeo.ttc',size,index=weight)
        draw.text((x,y),value,font=font,fill=color,anchor=anchor)
    label(62,68,'다른 구조가 있을 때 추가로 줄어든 기록 길이',53,weight=6)
    label(1755,70,f"OpenAlex 100만 편   /   시드 {len({r['seed'] for r in rows})}개 평균",30,'#b2c2d6',anchor='rm')
    colors=['#43d8be','#f1b965']
    for j,what in enumerate(['좌표에 산술 주소 추가','산술 주소에 좌표 추가']):
        x=65+490*j
        draw.rounded_rectangle((x,134,x+39,154),5,fill=colors[j])
        label(x+57,144,what,33)
    draw.line((60,202,1760,202),fill='#33465a',width=2)
    for i,mode in enumerate(NAMES):
        label(60,354+i*160+31,NAMES[mode],36,weight=6)
    for j,(field,title) in enumerate([('bits','조합 수 추정   ·   Mbit'),('verified_bytes','실제 저장   ·   MB')]):
        values=[]
        for mode in NAMES:
            records=[r for r in rows if r['mode']==mode]
            for key in ('tree_given_space_','space_given_tree_'):
                values.append(statistics.mean(float(r[key+field]) for r in records)/1e6)
        low=min(0,min(values))
        high=max(0,max(values))
        left=330+j*765
        width=545
        def pos(value):
            return round(left+width*(value-low)/(high-low or 1))
        label(left+width/2,258,title,37,weight=6,anchor='mm')
        draw.line((pos(0),305,pos(0),768),fill='#93a5b7',width=2)
        for k,val in enumerate(values):
            y=354+(k//2)*160+(k%2)*62
            x=pos(val)
            draw.rectangle((min(x,pos(0)),y-15,max(x,pos(0)),y+15),fill=colors[k%2])
            label(x+(14 if val>=0 else -14),y,f'{val:+.2f}',31,colors[k%2],5,
                  'lm' if val>=0 else 'rm')
    label(60,827,'양수는 절약한 양, 음수는 늘어난 양입니다. 각 부호에 필요한 주소와 설정 비용을 포함했습니다.',30,'#b2c2d6')
    img.save(output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('new',type=Path)
    p.add_argument('measurements',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--plot',type=Path)
    p.add_argument('--ablation',type=Path,nargs='+',metavar='PATH',
                   help='graph directory followed by one fixed-layout directory per seed')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    args=p.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    require(len(args.seeds)==len(set(args.seeds)), 'duplicate seed')
    result,details,selection,sharing=[],[],[],[]
    for seed in args.seeds:
        metrics=read(args.measurements/f'mdl-{seed}.csv')
        codes=read(args.measurements/f'mdl-codes-{seed}.csv')
        choices=read(args.measurements/f'mdl-selection-{seed}.csv')
        require(all(int(r['seed'])==seed for r in metrics+codes+choices),'incorrect seed')
        require(len(metrics)==3 and {r['mode'] for r in metrics}==set(NAMES),'missing model')
        require(len(codes)==30 and len(choices)==8,'missing code or search')
        for r in metrics:
            for kind in FAMILIES:
                match=[c for c in codes if c['mode']==r['mode'] and c['family']==kind and c['shuffle']=='0']
                require(len(match)==1 and all(match[0][k]==r[kind+'_'+k] for k in ('bits','verified_bytes')),
                        'score and code mismatch')
            for k in ('bits','verified_bytes'):
                require(int(r['base_'+k])-int(r['joint_'+k])==
                        sum(int(r[name+k]) for name in ('tree_given_space_','space_given_tree_','shared_')),
                        'decomposition mismatch')
            for size in ('bits','verified_bytes'):
                # Report the unconstrained winner alongside the drawable one.
                r['shortest_'+size]=min(FAMILIES[:4],key=lambda name:int(r[name+'_'+size]))
        result.extend(metrics)
        details.extend(codes)
        selection.extend(choices)
        sharing.extend(concentration(args.new,seed))
    for mode in NAMES:
        records=[r for r in result if r['mode']==mode]
        def avg(field):
            return statistics.mean(float(r[field]) for r in records)
        print(mode, 'axes', [r['axes'] for r in records],
              'edge@10',avg('edge_at_10_tie_avg')*100,'field@10',avg('field_at_10_tie_avg')*100,
              'ratio',avg('ratio'),'seconds',avg('seconds'))
        for key in ('bits','verified_bytes'):
            print(key, {k:round(avg(k+'_'+key)/1e6,6)
                        for k in FAMILIES+['tree_given_space','space_given_tree','shared']})
    if args.ablation:
        graph,*folders=args.ablation
        records=[ablation(graph,folder,args.new) for folder in folders]
        require([int(r['seed']) for r in records]==args.seeds,'unpaired fixed controls')
        for record in records:
            paired=next(r for r in result if r['mode']==MDL and r['seed']==record['seed'])
            for name in ('base','tree'):
                for key in ('bits','verified_bytes'):
                    field=name+'_'+key
                    require(record[field]==paired[field], 'incorrect fixed control')
        write(args.dest/'mdl-fixed.csv',records)
    if args.plot:
        figure(result,args.plot)
    for key,rows in [('1m',result),('codes',details),('selection',selection),('strength',sharing)]:
        write(args.dest/f'mdl-{key}.csv',rows)


if __name__=='__main__':
    main()
