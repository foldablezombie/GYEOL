#!/usr/bin/env python3
"""End-to-end regression including isolates, multiple roots and truncated streams."""
import csv
import io
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
from summary import contributions, require

def test(binaries, d):
    n, active, h = 2049, 2048, 10
    rng = random.Random(42)
    # Two roots. Encoded branches are least significant bit first.
    ids = list(range(active))
    rng.shuffle(ids)
    paths = [((i >> h) << 32) | int(f'{i%1024:010b}'[::-1], 2) for i in ids]
    tree = d/'test.tree'
    tree.write_bytes(struct.pack('<4I',0x31544641,active,h,42) + struct.pack(f'<{active}Q',*paths))
    graph = [set() for _ in range(n)]
    rank = sorted(range(active),key=lambda i:ids[i])
    for j,i in enumerate(rank):
        for delta in (1,2,3,4,5,8,11,14,21,65,rng.randrange(1,active)):
            v = rank[(j+delta)%active]
            graph[i].add(v)
            graph[v].add(i)
    with (d/'nodes.bin').open('wb') as f:
        f.write(struct.pack('<II',0x43574e31,n))
        f.write(bytes(n*24))
    off=[0]
    neighbors=[]
    for row in graph:
        neighbors.extend(sorted(row))
        off.append(len(neighbors))
    adj = d/'adj.bin'
    adj.write_bytes(struct.pack('<IIQ',0x43574131,n,len(neighbors)//2) +
                    struct.pack(f'<{n+1}Q',*off)+struct.pack(f'<{len(neighbors)}I',*neighbors))
    command=[d,tree,'42']
    subprocess.run([binaries/'engine',*command,'2',d],check=True)
    trace=list(csv.DictReader((d/'trace.csv').read_text().splitlines()))
    require({int(r['level']) for r in trace} == {0,1,2},'missing level')
    for level in ('0','1','2'):
        values=[float(r['bits_per_swap']) for r in trace if r['level']==level]
        require(len(values)>=2 and values[-1]<values[0], 'bad descent')
    codec=binaries/'codec'
    table=subprocess.check_output([codec,*command,d],text=True)
    stats=list(csv.DictReader(io.StringIO(table)))
    contributions({int(r['mask']):int(r['total_bits']) for r in stats})
    winner=min(stats,key=lambda r:int(r['verified_bytes']))
    stream=d/'selected.arh'
    require(stream.stat().st_size==int(winner['verified_bytes']), 'selection error')
    for mask in [None,0,1,3,7,14,15]:
        if mask is not None:
            trial=subprocess.check_output([codec,*command,d,str(mask)],text=True)
            require(list(csv.DictReader(io.StringIO(trial)))==[stats[mask]],'single mask differs')
        subprocess.run([codec,'unpack',stream,d/'out'],check=True)
        require((d/'out').read_bytes()==adj.read_bytes(), 'CSR roundtrip failed')
    stream.write_bytes(stream.read_bytes()[:-1])
    run=subprocess.run([codec,'unpack',stream,d/'out'],capture_output=True)
    require(run.returncode!=0, 'truncated graph accepted')
    print('Three levels, 16 masks, stream selection, CSR round trips and truncation passed.')

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as directory:
        test(Path(sys.argv[1]).resolve(),Path(directory))
