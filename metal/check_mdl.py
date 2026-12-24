#!/usr/bin/env python3
"""One learned Metal step vs an independent FP64 model with nonuniform lifts."""
from pathlib import Path
import csv
import subprocess
import tempfile
import numpy as np
from check import compile_driver


def check(path, dim):
    rng = np.random.default_rng(921)
    n = 220
    x = rng.normal(0, 0.43, (n, 3)).astype('f').astype(float)
    code = np.arange(n) % 2
    i, j = np.triu_indices(n, 1)
    shared = (code[i] == code[j]).astype(int)
    linked = rng.random(len(i)) < np.where(shared, 0.83, 0.02)
    # Force both small and large rows in one solve.
    linked[i == 0] = False
    linked[0:7] = True
    degree = np.bincount(np.r_[i[linked], j[linked]], minlength=n)
    low, high = np.sort(np.floor(np.log2(degree[[i, j]])).astype(int), axis=0)
    g = high*(high+1)//2+low
    bucket = g+120*shared

    def rate(group):
        return (np.bincount(group[linked], minlength=240)+0.5)/(np.bincount(group, minlength=240)+1)

    lift = rate(bucket)[bucket]/rate(g)[g]
    weights = linked * lift / lift[linked].mean()
    d = np.bincount(np.r_[i, j], weights=np.tile(weights, 2), minlength=n)
    lines = [f'{n} 1 0 1 0.125 64 1 2']
    for u in range(n):
        v = np.sort(np.r_[j[linked & (i == u)], i[linked & (j == u)]])
        lines.append(' '.join(map(str, [*x[u], code[u], len(v), *v])))
    subprocess.run([path/'check', path, str(dim)], input='\n'.join(lines)+'\n', text=True, check=True)
    with (path/'mdl-affinity-L1.csv').open() as f:
        data = list(csv.DictReader(f))
    assert {r['bucket'] for r in data} == {'0','1'}
    for row in data:
        sel = bucket == 120*int(row['bucket'])+int(row['group'])
        assert sel.sum() == int(row['candidates'])
        np.testing.assert_allclose(float(row['lift']), lift[sel], rtol=1e-9)
    x[:,dim:] = 0
    r = x[i]-x[j]
    q = 1+(r*r).sum(axis=1)
    predicted = d[i]*d[j]/d.sum()/np.sqrt(q)
    rhs = np.zeros_like(x)
    force = ((predicted-weights)/q)[:,None]*r
    np.add.at(rhs, i, force)
    np.add.at(rhs, j, -force)
    # Dense independent pullback tensor using the observed rates.
    metric = np.diag(np.repeat(d, 3)).reshape(n,3,n,3)
    block = np.einsum('bi,bj,b->bij', r, r, weights/q**2)
    for a,b,sign in [(i,i,1),(j,j,1),(i,j,-1),(j,i,-1)]:
        np.add.at(metric, (a,slice(None),b,slice(None)), sign*block)
    reference = np.linalg.solve(metric.reshape(n*3,n*3),rhs.ravel()).reshape(n,3)
    with (path/'pullback-L1.csv').open() as f:
        initial,step = csv.DictReader(f)
    ideal = np.dot(weights, np.log(q))/2+predicted.sum()
    np.testing.assert_allclose(float(initial['free_energy']),ideal,rtol=2e-6)
    end = np.loadtxt(path/'out.txt')
    assert np.all(end[:,dim:] == 0)
    velocity = (end-x)/float(step['dt'])
    error = np.linalg.norm(velocity-reference)/np.linalg.norm(reference)
    print(f'MDL axes={dim} velocity relative error {error:.7g}', flush=True)
    assert error < 4.e-4


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        compile_driver(work)
        for axes in (1,2,3):
            check(work, axes)
