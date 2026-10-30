"""Replay S06 with one exported Abaqus stiffness and two measured/reference W.

Run with the project environment: py replay.py RESEARCH_EXPERIMENT CASE_OUTPUT.
Only rectangular C3D8R, linear isotropic elasticity and original S06 BC supported.
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np


def read_u(path, ids):
    with path.open() as stream:
        rows = {int(r['node_label']): [float(r[c]) for c in ('u1','u2','u3')]
                for r in csv.DictReader(stream)}
    return np.array([rows[n] for n in ids])


def stress(mesh, ids, u):
    index = {n:i for i,n in enumerate(ids)}
    E, nu = 21000000., .3
    mu, lam = E/(2*(1+nu)), E*nu/((1+nu)*(1-2*nu))
    C = np.diag([2*mu]*3+[mu]*3)
    C[:3,:3] += lam
    sign = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                     [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    result = {}
    for eid, conn in mesh['elements'].items():
        x = np.array([mesh['nodes'][str(n)] for n in conn])
        grad = (sign/8) @ np.linalg.inv(x.T@(sign/8))
        h = u[[index[n] for n in conn]].T@grad
        strain = np.r_[np.diag(h),h[0,1]+h[1,0],h[0,2]+h[2,0],h[1,2]+h[2,1]]
        result[int(eid)] = C@strain
    return result


def stress_compare(actual, path):
    names = ['S11','S22','S33','S12','S13','S23']
    errors, failures = [], {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row['variable'] != 'S':
                continue
            c = row['component']
            a = actual[int(row['element_label'])][names.index(c)]
            b = float(row['value']); delta = abs(a-b)
            errors.append(delta)
            if delta > max(.01,.02*max(abs(a),abs(b))):
                failures[c] = failures.get(c,0)+1
    return dict(max_abs_error=float(max(errors)), above_tolerance=sum(failures.values()),
                failures_by_component=failures)


def main(experiment, source):
    mesh = json.loads((experiment/'mesh.json').read_text())
    ids = sorted(map(int,mesh['nodes'])); index = {n:i for i,n in enumerate(ids)}
    K = np.zeros((3*len(ids),3*len(ids)))
    with (experiment/'stiffness_STIF1.mtx').open() as stream:
        for line in stream:
            a, da, b, db, v = line.split(',')
            i,j = 3*index[int(a)]+int(da)-1,3*index[int(b)]+int(db)-1
            K[i,j] = float(v); K[j,i] = float(v)
    prefix = next(source.glob('*_abaqus_disp.csv')).name.removesuffix('_abaqus_disp.csv')
    mids,sids = mesh['master_ids'],mesh['slave_ids']
    independent = [n for n in ids if n not in sids]
    reduced = {n:i for i,n in enumerate(independent)}
    uref = {name:read_u(source/(prefix+suffix+'_disp.csv'),ids)
            for name,suffix in [('novafea',''),('abaqus','_abaqus')]}
    weights = np.load(experiment/'weights.npz')
    report = {'replay':{},'constraint_residual':{},'stress_from_output_displacement':{}}
    for algorithm in ('puso','abaqus','candidate_quad49'):
        W = weights[algorithm]
        T = np.zeros((len(ids)*3,len(independent)*3))
        for n in independent:
            T[3*index[n]:3*index[n]+3,3*reduced[n]:3*reduced[n]+3] = np.eye(3)
        for a,n in enumerate(sids):
            for b,m in enumerate(mids):
                T[3*index[n]:3*index[n]+3,3*reduced[m]:3*reduced[m]+3] = W[a,b]*np.eye(3)
        Kr = T.T@K@T
        q = np.zeros(len(independent)*3); fixed = []
        for n in independent:
            z=mesh['nodes'][str(n)][2]
            if z == 0:
                fixed.extend([3*reduced[n]+d for d in range(3)])
            if z == 2:
                fixed.append(3*reduced[n]+2); q[3*reduced[n]+2]=.001
        free = sorted(set(range(len(q)))-set(fixed))
        q[free] = np.linalg.solve(Kr[np.ix_(free,free)],-Kr[np.ix_(free,fixed)]@q[fixed])
        u=(T@q).reshape(-1,3); s=stress(mesh,ids,u)
        report['replay'][algorithm] = {}
        if (experiment/'original_u.json').exists():
            raw = json.loads((experiment/'original_u.json').read_text())['Step-1']
            full_u = np.array([raw[str(n)] for n in ids])
            raw_s = json.loads((experiment/'original_s.json').read_text())
            report['replay'][algorithm]['abaqus_full_precision'] = dict(
                max_displacement_error=float(np.max(abs(u-full_u))),
                max_stress_error=float(max(np.max(abs(s[int(e)]-v)) for e,v in raw_s.items())))
        report['constraint_residual'][algorithm] = {}
        for name,suffix in [('novafea',''),('abaqus','_abaqus')]:
            report['replay'][algorithm][name] = dict(max_displacement_error=float(np.max(abs(u-uref[name]))),
                stress=stress_compare(s,source/(prefix+suffix+'_elements.csv')))
            target = uref[name]
            report['constraint_residual'][algorithm][name] = float(np.max(abs(target[[index[n] for n in sids]]-W@target[[index[n] for n in mids]])))
    for name,suffix in [('novafea',''),('abaqus','_abaqus')]:
        report['stress_from_output_displacement'][name] = stress_compare(stress(mesh,ids,uref[name]),source/(prefix+suffix+'_elements.csv'))
    report['direct_displacement_difference'] = float(np.max(abs(uref['abaqus']-uref['novafea'])))
    (Path(__file__).parent/'replay.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:3]))
