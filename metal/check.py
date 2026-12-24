#!/usr/bin/env python3
"""One Metal step vs independent dense FP64 and central differences. Needs NumPy and SciPy."""
from pathlib import Path
import csv
import subprocess
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
DRIVER = r"""
#include "pullback.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
int main(int argc,char** argv) {
    pullback::Options opt;
    opt.output = argv[1];
    opt.length = 1;
    unsigned n;
    int depth;
    std::cin >> n >> depth >> opt.theta >> opt.field >> opt.meshStep >> opt.meshSide >> opt.strengthMass >> opt.metricPower;
    std::vector<float> x(n),y(n),z(n);
    std::vector<uint64_t> code(n), offsets(n+1,0);
    std::vector<uint32_t> adj;
    for(unsigned i=0;i<n;i++){
        unsigned count;
        std::cin >> x[i] >> y[i] >> z[i] >> code[i] >> count;
        while(count--){ unsigned neighbor; std::cin >> neighbor; adj.push_back(neighbor); }
        offsets[i+1]=adj.size();
    }
    if(!std::cin) return 2;
    if(argc>2){ opt.affinity="mdl"; opt.axes=std::stoul(argv[2]); }
    pullback::evolve(opt,argc>2?1:0,1,depth,offsets,adj,code,x,y,z);
    std::ofstream out(opt.output+"/out.txt");
    for(unsigned i=0;i<n;i++)
        out << std::setprecision(10) << x[i] << ' ' << y[i] << ' ' << z[i] << '\n';
}
"""


def compile_driver(work):
    sdk = Path(subprocess.check_output(['xcode-select', '-p'], text=True).strip()) / 'SDKs/MacOSX.sdk'
    if not sdk.exists():
        sdk = subprocess.check_output(['xcrun', '--sdk', 'macosx', '--show-sdk-path'], text=True).strip()
    (work/'check.cpp').write_text(DRIVER)
    (work/'source.inc').write_text('static const char shaderSource[] = R"AF_METAL(\n' +
                                   (HERE/'pullback.metal').read_text() + (HERE/'field.metal').read_text() + ')AF_METAL";\n')
    subprocess.run(['clang++', '-isysroot', sdk, '-std=c++17', '-O3', '-fobjc-arc',
                    '-I', HERE, '-I', work, work/'check.cpp', HERE/'pullback.mm',
                    '-framework', 'Metal', '-framework', 'Foundation', '-o', work/'check'], check=True)


def single_cell_reference(x, charge, mesh):
    """Independent discrete check for one crowded cell, including diagonal removal."""
    from scipy.interpolate import BSpline
    t = x/mesh + 0.5
    assert np.all((0 <= t) & (t < 1))
    spline = BSpline.basis_element(np.arange(7))
    arg = t[:, :, None] + 5 - np.arange(6)
    w = spline(arg)
    dw = spline(arg, 1)/mesh
    def products(basis):
        return np.einsum('ia,ib,ic->iabc', *basis).reshape(len(x), -1)
    W = products(w.transpose(1, 0, 2))
    r = np.fft.fftfreq(128) * 128
    r2 = r[:,None,None]**2 + r[None,:,None]**2 + r[None,None,:]**2
    kernel = 1/np.sqrt(1 + mesh**2*r2)
    filt = np.fft.fft(np.roll(np.pad(spline(np.arange(7)), (0, 121)), -3)).real
    spectrum = np.fft.fftn(kernel)/(filt[:,None,None]*filt[None,:,None]*filt[None,None,:])**2
    kernel = np.fft.ifftn(spectrum).real
    xyz = np.indices((6,6,6)).reshape(3,-1)
    K = kernel[tuple(xyz[:,:,None]-xyz[:,None,:])]
    potentials = np.einsum('ab,ib,i->ia', K, W, charge)
    others = potentials.sum(axis=0)-potentials
    phi = others*charge[:,None]/charge.sum()
    energy = 0.5*np.sum(phi*W)
    grad = np.empty_like(x)
    for k in range(3):
        basis = w.copy()
        basis[:,k] = dw[:,k]
        grad[:,k] = (phi*products(basis.transpose(1,0,2))).sum(axis=1)
    return energy, grad


def check(work, x, edges, codes, depth, theta, field=False, mesh=0.25, single_cell=False, side=64,
          strength_mass=False, power=1):
    n = len(x)
    x = x.astype(np.float32).astype(float)
    i, j = np.array(sorted(edges)).T
    affinity = np.array([2 ** (2 * next((b for b in range(depth)
                            if ((int(codes[u]) ^ int(codes[v])) >> b) & 1), depth) / depth)
                         for u, v in zip(i, j)])
    B = np.eye(n)[i]-np.eye(n)[j]

    strength = np.einsum('en,e->n', abs(B), affinity)
    a, b = np.triu_indices(n, 1)
    expected = strength[a]*strength[b]/strength.sum()
    mass = np.where(strength > 0, strength, 1) if strength_mass else np.ones(n)

    def reference(positions, full=False):
        r = positions[i]-positions[j]
        q = 1+(r*r).sum(axis=1)
        w = affinity/q**power
        D = mass[:,None,None]*np.eye(3)+np.einsum('en,ei,ej,e->nij', abs(B), r, r, w)
        C = np.linalg.inv(D)
        p = lambda a: w*np.einsum('ei,eij,ej->e', r, C[a], r)
        L = np.linalg.slogdet(D)[1].sum()+np.log1p(-p(i)*p(j)).sum()
        energy = (np.sum(affinity * np.log(q))-theta*L)/2
        if field:
            q_all = 1 + ((positions[a]-positions[b])**2).sum(axis=1)
            energy += np.sum(expected/np.sqrt(q_all))
        if full:
            J = np.einsum('en,ed,e->end', B, r, np.sqrt(w)).reshape(len(i), -1)
            return energy, np.diag(np.repeat(mass,3))+np.einsum('ei,ej->ij', J, J)
        return energy

    lines = [f'{n} {depth} {theta} {int(field)} {mesh} {side} {int(strength_mass)} {power}']
    for u in range(n):
        adj = np.sort(np.r_[j[i == u], i[j == u]])
        lines.append(' '.join(map(str, [*x[u], codes[u], len(adj), *adj])))
    subprocess.run([work/'check', work], input='\n'.join(lines)+'\n', text=True, check=True)
    end = np.loadtxt(work/'out.txt')
    with (work/'pullback-L0.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert all((float(row['field_energy']) > 0) == field for row in rows)
    initial, G = reference(x, full=True)
    rtol = 1.e-4 if single_cell else 1.e-5
    np.testing.assert_allclose(float(rows[0]['free_energy']), initial, rtol=rtol, atol=2e-6)
    assert max(float(row['residual']) for row in rows) <= 1.e-4
    if np.all(x==0):
        assert len(rows)==1 and np.all(end==0)
        return
    h = 1.e-5
    grad = np.array([(reference(x+d)-reference(x-d))/(2*h)
                     for d in h*np.eye(3*n).reshape(-1,n,3)])
    u = np.linalg.solve(G,-grad)
    assert len(rows)==2 and reference(end)<initial
    np.testing.assert_allclose(float(rows[1]['free_energy']), reference(end), rtol=rtol, atol=2e-6)
    vel = ((end-x)/float(rows[1]['dt'])).ravel()
    rel = np.linalg.norm(vel-u)/np.linalg.norm(u)
    residual = np.linalg.norm(np.einsum('ij,j->i', G, vel)+grad)/np.linalg.norm(grad)
    print(f'n={n} strength_mass={strength_mass} p={power} theta={theta:g} field={field} h={mesh} side={side} velocity_rel_l2={rel:.4g} dense_residual={residual:.4g}', flush=True)
    if strength_mass and theta == 0:
        # Translation invariance in the direct model, up to mesh and solve errors on GPU.
        drift = np.linalg.norm(mass @ vel.reshape(n,3)) / (mass @ np.linalg.norm(vel.reshape(n,3),axis=1))
        print(f'mass center relative drift={drift:.4g}', flush=True)
        assert drift < 1.e-3
    if single_cell:
        mesh_energy, mesh_grad = single_cell_reference(x, strength, mesh)
        np.testing.assert_allclose(float(rows[0]['field_energy']), mesh_energy, rtol=1.e-6)
        r = x[a]-x[b]
        contributions = -r * (expected / (1+(r*r).sum(axis=1))**1.5)[:, None]
        np.add.at(mesh_grad, a, -contributions)
        np.add.at(mesh_grad, b, contributions)
        mesh_velocity = np.linalg.solve(G, -grad-mesh_grad.ravel())
        error = np.linalg.norm(mesh_velocity-vel)/np.linalg.norm(mesh_velocity)
        print(f'FP64 discrete mesh velocity_rel_l2={error:.4g}', flush=True)
        assert error < 4.e-4
    bound = 2.e-3 if single_cell else 4.e-4
    assert max(rel, residual) < bound
    return end


def main():
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        compile_driver(work)
        # Both scalar and SIMD-group rows, nonmultiple of 32, one isolated vertex.
        n = 40
        edges = {(u, v) for u in range(n-1) for v in range(u+1, n-1)
                 if u == 0 or rng.random() < 0.16}
        x = rng.normal(size=(n,3)) * 0.3
        codes = rng.permutation(n)
        y = check(work, x, edges, codes, 6, 0.75)
        shift = np.array([0.25, 0.5, -0.25])
        rot = np.array([[0,1,0],[-1,0,0],[0,0,1]])
        yr = check(work, np.einsum('ij,jk->ik', x, rot)+shift, edges, codes, 6, 0.75)
        np.testing.assert_allclose(yr, np.einsum('ij,jk->ik', y, rot)+shift, atol=3.e-6)
        check(work, np.zeros_like(x), edges, codes, 6, 0.75)
        check(work, x, edges, codes, 6, 0)
        for theta in (0, 0.75):
            y = check(work, x, edges, codes, 6, theta, True)
            assert np.allclose(y[-1], x[-1], atol=1.e-7)  # zero strength
            check(work, x, edges, codes, 6, theta, True, 0.125)
            check(work, x, edges, codes, 6, theta, True, side=128)
        # The new metric and the diagonal must agree with independent FP64 solves.
        for strength_mass, power in [(False, 2), (True, 1), (True, 2)]:
            for theta in (0, 0.75):
                y = check(work, x, edges, codes, 6, theta, True, side=128,
                          strength_mass=strength_mass, power=power)
                np.testing.assert_allclose(y[-1], x[-1], atol=1.e-7)
            check(work, np.zeros_like(x), edges, codes, 6, 0, True,
                  strength_mass=strength_mass, power=power)
        # On this three-vertex graph shifting every address left doubles all
        # strengths (H=2). d_i mass makes the solution invariant under rescaling.
        for power in (1, 2):
            args = dict(field=True, strength_mass=True, power=power)
            chain = {(0,1), (1,2)}
            y = check(work, x[:3], chain, [0,1,0], 2, 0, **args)
            scaled = check(work, x[:3], chain, [0,2,0], 2, 0, **args)
            np.testing.assert_allclose(y, scaled, atol=3.e-6)
        # Opposite physical faces, fractional offset and disconnected components.
        wide = x.copy()
        wide[:19,0] = -6.8+0.3*x[:19,0]
        wide[19:,0] = 6.8+0.3*x[19:,0]
        split = {(a,b) for a,b in edges if (a<19)==(b<19)}
        check(work, wide, split, codes, 6, 0.75, True)
        wide[0,0] = -8.0
        wide[22,0] = 8.0
        check(work, wide, split, codes, 6, 0.75, True)
        check(work, wide, split, codes, 6, 0.75, True, 0.125)
        # Exercise two partial reductions in a single cell.
        m = 137
        dense = rng.uniform(-0.10, 0.10, size=(m, 3))
        ring = {(i,i+1) for i in range(m-1)} | {(0,m-1)}
        addresses = rng.permutation(m)
        for h in (0.25, 0.125):
            check(work, dense, ring, addresses, 8, 0.75, True, h, single_cell=(h == 0.25))
        pair = np.array([[-0.01,0,0],[0.01,0,0]])
        for theta in (0.40,0.75):
            y = check(work, pair, {(0,1)}, [0, 1], 1, theta)
            assert (np.linalg.norm(y)>np.linalg.norm(pair)) == (theta>0.5)
        print('Metal verification passed.')


if __name__ == '__main__':
    main()
