"""Cross-check the production estimator against explicit pair enumeration on tiny graphs."""
import csv
from collections import Counter
from itertools import combinations
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest


def brute_cost(points, edges, depth):
    degree = Counter(i for edge in edges for i in edge)
    active = sorted(degree)
    possible, present = Counter(), Counter()
    for i, j in combinations(active, 2):
        # Test each prefix independently, without interleaving bits or sorting by cell.
        shared = 0
        for b in range(1, depth+1):
            if any((x+32768) >> (16-b) != (y+32768) >> (16-b)
                   for x, y in zip(points[i], points[j])):
                break
            shared += 1
        tag = tuple(sorted((degree[i].bit_length(), degree[j].bit_length()))) + (shared,)
        possible[tag] += 1
        if (i, j) in edges:
            present[tag] += 1
    # Exact integer ranks, including empty and fully occupied strata.
    ranks = sum((math.comb(count, present[key])-1).bit_length() for key, count in possible.items())
    return 128 + len(points)*4 + len(active)*3*depth + (depth+1)*120*32 + ranks


EXE = None


class CompressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if EXE is not None:
            cls.exe = EXE
            return
        # Also support unit-test discovery without writing binaries in the repo.
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name)/'compression'
        flags = []
        if sys.platform == 'darwin':
            sdk = subprocess.check_output(['xcrun', '--sdk', 'macosx', '--show-sdk-path'], text=True)
            flags = ['-isysroot', sdk.strip()]
        subprocess.run(['c++', *flags, '-std=c++17', Path(__file__).with_name('compression.cpp'),
                        '-o', cls.exe], check=True)

    def run_fixture(self, points, edges):
        n = len(points)
        neighbors = [[] for _ in points]
        for i, j in edges:
            neighbors[i].append(j)
            neighbors[j].append(i)
        offsets = [0]
        for row in neighbors:
            offsets.append(offsets[-1] + len(row))
        with tempfile.TemporaryDirectory() as tmp:
            graph, coords = Path(tmp)/'adj.bin', Path(tmp)/'coords_3d.bin'
            with graph.open('wb') as f:
                f.write(struct.pack('<IIQ', 0x43574131, n, len(edges)))
                f.write(struct.pack(f'<{n+1}Q', *offsets))
                for row in neighbors:
                    f.write(struct.pack(f'<{len(row)}I', *sorted(row)))
            with coords.open('wb') as f:
                f.write(struct.pack('<IIf', 0x43573344, n, 1000))
                for point, row in zip(points, neighbors):
                    f.write(struct.pack('<3h6B', *point, 1, 1, 0, bool(row), 0, 0))
            raw = subprocess.check_output([self.exe, graph, coords], text=True)
            rows = list(csv.DictReader(raw.splitlines()))
            costs = [brute_cost(points, edges, b) for b in range(17)]
            # Zero-depth stream has a 13-byte header and one bit per vertex,
            # then row sizes and forward gaps. Cross-check every byte count.
            active = [i for i in range(n) if neighbors[i]]
            rank = {v:i for i,v in enumerate(active)}
            def size(value):
                return max(1, (value.bit_length()+6)//7)
            expected = 13 + (n+7)//8
            for i in active:
                row = [rank[j] for j in sorted(neighbors[i]) if j>i]
                expected += size(len(row))
                expected += sum(size(b-a-1) for a,b in zip([rank[i]]+row, row))
            self.assertEqual(int(rows[0]['packed_bytes']), expected)
            self.assertTrue(rows[costs.index(min(costs))]['packed_bytes'])
            self.assertEqual([int(r['bits']) for r in rows], costs)
            self.assertEqual([int(r['depth']) for r in rows if int(r['selected'])],
                             [costs.index(min(costs))])

    def test_coincident_isolated_and_extreme_coordinates(self):
        points = [(0,0,0)]*5 + [(-1,-1,-1), (32767,-32768,0), (1,2,3)]
        self.run_fixture(points, {(0,1), (0,2), (0,3), (1,3), (3,4), (3,6), (5,6)})

    def test_separated_cliques(self):
        # Enough vertices to pay the extra stratum headers at the optimal depth.
        points = [(-1,0,0)]*80 + [(0,0,0)]*80
        self.run_fixture(points, {e for e in combinations(range(160),2) if e[0]//80==e[1]//80})

    def test_multibyte_gaps_and_row_counts(self):
        points = [(i,0,0) for i in range(165)]
        edges = {(0,i) for i in range(1,165)} | {(1,164)}
        self.run_fixture(points, edges)

    def test_random(self):
        rng = random.Random(42)
        for n in (13, 29):
            points = [tuple(rng.randrange(-32768,32768) for _ in range(3)) for _ in range(n)]
            self.run_fixture(points, {e for e in combinations(range(n),2) if rng.random()<0.34})


if __name__ == '__main__':
    if len(sys.argv) > 1 and not sys.argv[1].startswith('-'):
        EXE = Path(sys.argv.pop(1)).resolve()
    unittest.main()
