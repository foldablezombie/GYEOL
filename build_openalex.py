#!/usr/bin/env python3
"""Convert the cached OpenAlex works to an induced, undirected ArithField graph."""
from array import array
import argparse
from bisect import bisect_left
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile

from fetch_openalex import BATCH, CACHE, ROOT, batch_path, check, project_ids, work_id

NODE = struct.Struct('<QIfHBBHBB')


def topic_id(topic, level):
    url = (topic.get(level) or {}).get('id')
    return int(url.rsplit('/', 1)[1]) if url else 0


def build(allow_partial=False):
    if sys.byteorder != 'little' or array('I').itemsize != 4 or array('Q').itemsize != 8:
        raise SystemExit('Requires a little-endian platform with 32/64 bit arrays')
    ids = project_ids()
    batches = [i for i in range((len(ids)+BATCH-1)//BATCH) if batch_path(i).exists()]
    selected = [i for b in batches for i in range(b*BATCH, min((b+1)*BATCH, len(ids)))]
    if not selected:
        raise SystemExit('No data. Run fetch_openalex.py first.')
    if len(selected) != len(ids) and not allow_partial:
        raise SystemExit(f'Only {len(selected)}/{len(ids)} IDs queried. Use --partial for a subset.')
    # Preserve original node order. Never present an unreturned ID as an isolated paper.
    index = {ids[i]: j for j, i in enumerate(selected)}
    nodes = [None] * len(index)
    adj = [array('I') for _ in index]
    dates = []
    counts = Counter()
    for b in batches:
        obj = json.loads(gzip.decompress(batch_path(b).read_bytes()))
        dates.append(obj['received'])
        wanted = ids[b*BATCH:(b+1)*BATCH]
        if obj['requested'] != wanted:
            raise ValueError(f'Cache ID mismatch in batch {b}')
        check(obj['works'], wanted)
        for w in obj['works']:
            wid = work_id(w['id'])
            i = index[wid]
            topic = w['primary_topic'] or {}
            for key in ('cited_by_count', 'fwci', 'publication_year', 'primary_topic'):
                counts['null_'+key] += w[key] is None
            nodes[i] = NODE.pack(wid, w['cited_by_count'] or 0, w['fwci'] or 0,
                                 w['publication_year'] or 0, topic_id(topic, 'domain'),
                                 topic_id(topic, 'field'), topic_id(topic, 'subfield'), 0, 0)
            counts['references'] += len(w['referenced_works'])
            for ref in w['referenced_works']:
                j = index.get(work_id(ref))
                if j is not None and i != j:
                    adj[i].append(j)
                    adj[j].append(i)

    missing = [ids[selected[i]] for i, node in enumerate(nodes) if node is None]
    keep = [i for i, node in enumerate(nodes) if node is not None]
    if missing and not allow_partial:
        raise SystemExit(f'OpenAlex omitted {len(missing)} IDs. Use --partial for the returned works.')
    n = len(keep)
    if not n:
        raise SystemExit('No matched works')
    remap = {old: new for new, old in enumerate(keep)} if missing else None
    name = 'graph' if n == len(ids) else f'partial-{n}'
    destination = CACHE / name
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        with (stage/'nodes.bin').open('wb') as out:
            out.write(struct.pack('<II', 0x43574E31, n))
            out.writelines(nodes[i] for i in keep)
        (stage/'project_index.u32').write_bytes(array('I', (selected[i] for i in keep)).tobytes())
        offsets = array('Q', [0])
        header_size = 16 + (n+1)*8
        with (stage/'adj.bin').open('wb') as out:
            out.seek(header_size)
            for i in keep:
                row = set(adj[i])
                if remap is not None:
                    row = {remap[j] for j in row if j in remap}
                out.write(array('I', sorted(row)).tobytes())
                offsets.append(offsets[-1] + len(row))
                counts['isolates'] += not row
            if offsets[-1] % 2:
                raise ValueError('Odd number of adjacency entries')
            out.seek(0)
            out.write(struct.pack('<IIQ', 0x43574131, n, offsets[-1]//2))
            offsets.tofile(out)
        if (stage/'adj.bin').stat().st_size != header_size+offsets[-1]*4:
            raise ValueError('Invalid adjacency file length')
        report = dict(source='https://api.openalex.org/works', first_utc=min(dates),
                      last_utc=max(dates), target=len(ids), requested=len(selected),
                      missing_ids=missing, nodes=n, undirected_edges=offsets[-1]//2,
                      complete=n == len(ids), **counts,
                      notes=['Only exact OpenAlex ID matches, in project order.',
                             'No self-loops. Parallel and reciprocal citations collapse into one edge.',
                             'Unknown layer, flags and null metadata use zero.',
                             'Live OpenAlex export. Original graph and auxiliary files may differ.'],
                      sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in stage.iterdir()})
        (stage/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
        if destination.exists():
            if (destination/'manifest.json').read_bytes() != (stage/'manifest.json').read_bytes():
                raise SystemExit(f'Different graph already exists at {destination}')
        else:
            stage.rename(destination)
    print(f'{destination}: {n:,} nodes, {offsets[-1]//2:,} edges, {len(missing)} missing IDs')


def verify(folder):
    """Check both directions of every edge and compare release metadata on matched IDs."""
    report = json.loads((folder/'manifest.json').read_bytes())
    for name in ('nodes.bin', 'adj.bin', 'project_index.u32'):
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != report['sha256'][name]:
            raise ValueError(f'Bad checksum on {name}')
    ids = memoryview((ROOT/'data/oa_ids.bin').read_bytes()).cast('Q')
    indices = memoryview((folder/'project_index.u32').read_bytes()).cast('I')
    nodes = (folder/'nodes.bin').read_bytes()
    raw = memoryview((folder/'adj.bin').read_bytes())
    n, m = report['nodes'], report['undirected_edges']
    header = 16 + (n+1)*8
    if (len(nodes) != 8+n*NODE.size or len(indices) != n or len(raw) != header+8*m
            or struct.unpack_from('<II', nodes) != (0x43574E31, n)
            or struct.unpack_from('<IIQ', raw) != (0x43574131, n, m)):
        raise ValueError('Invalid graph header or size')
    off, adj = raw[16:header].cast('Q'), raw[header:].cast('I')
    if off[0] or off[-1] != 2*m:
        raise ValueError('Invalid adjacency bounds')
    for u, idx in enumerate(indices):
        if ((u and idx <= indices[u-1]) or struct.unpack_from('<Q', nodes, 8+u*NODE.size)[0] != ids[idx]
                or off[u] > off[u+1]):
            raise ValueError(f'Bad ID or offset at node {u}')
        last = -1
        for v in adj[off[u]:off[u+1]]:
            if v == u or v <= last or v >= n:
                raise ValueError(f'Bad neighbor {u} -> {v}')
            last = v
            k = bisect_left(adj, u, off[v], off[v+1])
            if k >= off[v+1] or adj[k] != u:
                raise ValueError(f'Missing reverse edge {v} -> {u}')
    print(f'Verified {n:,} ordered IDs and both directions of {m:,} distinct edges.')
    if n != len(ids):
        return
    # The public map stores quantized degrees, not the exact historical edge set.
    insights = (ROOT/'data/insights_3d.bin').read_bytes()
    if struct.unpack_from('<4sI', insights) != (b'INS3', n):
        raise ValueError('Unrecognized release metadata')
    same_year = same_degree_bin = 0
    for u in range(n):
        year, bucket = struct.unpack_from('<HxB', insights, 8+u*8)
        degree = off[u+1]-off[u]
        q = min(255, int(0.5 + 255*math.log1p(degree)/math.log1p(2000)))
        same_degree_bin += q == bucket
        same_year += year == struct.unpack_from('<H', nodes, 8+u*NODE.size+16)[0]
    print(f'Matches to public map: year {same_year:,}, quantized degree {same_degree_bin:,}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--partial', action='store_true', help='Build a separately labeled subset')
    mode.add_argument('--verify', type=Path, metavar='GRAPH_DIR', help='Verify a previously built graph')
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        build(args.partial)
