"""Replay S41 using a measured vector constraint and the same raw stiffness."""
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(experiment, source):
    root = Path(__file__).resolve().parents[3]
    helpers = load(root/'docs/diagnostics/s06_20261030/replay.py', 's06_replay')
    quad = load(root.parent/'abaqus-research/investigations/surface-tie-weights/analyze_quad.py', 'analyze_quad')
    mesh = json.loads((experiment/'mesh.json').read_text())
    observed = json.loads((experiment/'basis_u.json').read_text())
    ids = sorted(map(int,mesh['nodes'])); idx = {n:i for i,n in enumerate(ids)}
    mids,sids = mesh['master_ids'],mesh['slave_ids']
    # C[slave node, slave component, main node, main component].
    C = np.array([[[[observed['b%d_%d'%(m,d)][str(s)][c]/mesh['scale']
                     for d in range(3)] for m in mids] for c in range(3)] for s in sids])
    W = quad.sampled_weights(mesh)
    scalar = np.einsum('ab,ij->aibj',W,np.eye(3))
    K = np.zeros((len(ids)*3,len(ids)*3))
    for line in (experiment/'stiffness_STIF1.mtx').read_text().splitlines():
        a,da,b,db,v=line.split(',')
        i,j=3*idx[int(a)]+int(da)-1,3*idx[int(b)]+int(db)-1
        K[i,j]=K[j,i]=float(v)
    independent=[n for n in ids if n not in sids]; ri={n:i for i,n in enumerate(independent)}
    prefix=next(source.glob('*_abaqus_disp.csv')).name.removesuffix('_abaqus_disp.csv')
    refs={name:helpers.read_u(source/(prefix+suffix+'_disp.csv'),ids)
          for name,suffix in [('novafea',''),('abaqus','_abaqus')]}
    report={'block_maxima':np.max(abs(C),axis=(0,2)).tolist(),
            'diagonal_vs_quad49':[float(np.max(abs(C[:,d,:,d]-W))) for d in range(3)],
            'replay':{},'constraint_residual':{}}
    gap = load(root.parent/'abaqus-research/investigations/surface-tie-weights/analyze_gap.py', 'gap')
    candidates={'quad49_scalar':scalar,'measured_vector':C,'normal_offset_candidate':gap.candidate(mesh)}
    for name,A in candidates.items():
        T=np.zeros((len(ids)*3,len(independent)*3))
        for n in independent:
            T[3*idx[n]:3*idx[n]+3,3*ri[n]:3*ri[n]+3]=np.eye(3)
        for a,s in enumerate(sids):
            for b,m in enumerate(mids):
                T[3*idx[s]:3*idx[s]+3,3*ri[m]:3*ri[m]+3]=A[a,:,b,:]
        Kr=T.T@K@T; q=np.zeros(len(independent)*3); fixed=[]
        for n in independent:
            z=mesh['nodes'][str(n)][2]
            if z==0:
                fixed.extend([3*ri[n]+d for d in range(3)])
            if abs(z-2.05)<1e-12:
                fixed.append(3*ri[n]+2); q[3*ri[n]+2]=.001
        free=sorted(set(range(len(q)))-set(fixed))
        q[free]=np.linalg.solve(Kr[np.ix_(free,free)],-Kr[np.ix_(free,fixed)]@q[fixed])
        u=(T@q).reshape(-1,3); stress=helpers.stress(mesh,ids,u)
        report['replay'][name]={}
        report['constraint_residual'][name]={}
        for target,suffix in [('novafea',''),('abaqus','_abaqus')]:
            report['replay'][name][target]=dict(max_u_error=float(np.max(abs(u-refs[target]))),
                stress=helpers.stress_compare(stress,source/(prefix+suffix+'_elements.csv')))
            r=refs[target][[idx[n] for n in sids]]-np.einsum('aibj,bj->ai',A,refs[target][[idx[n] for n in mids]])
            report['constraint_residual'][name][target]=float(np.max(abs(r)))
        if (experiment/'original_u.json').exists():
            full=json.loads((experiment/'original_u.json').read_text())['Step-1']
            fulls=json.loads((experiment/'original_s.json').read_text())
            report['replay'][name]['abaqus_full_precision']=dict(
                max_u_error=float(np.max(abs(u-np.array([full[str(n)] for n in ids])))),
                max_stress_error=float(max(np.max(abs(stress[int(e)]-v)) for e,v in fulls.items())))
    report['stress_recovery']={name:helpers.stress_compare(helpers.stress(mesh,ids,refs[name]),
        source/(prefix+suffix+'_elements.csv')) for name,suffix in [('novafea',''),('abaqus','_abaqus')]}
    report['direct_max_u_difference']=float(np.max(abs(refs['abaqus']-refs['novafea'])))
    (Path(__file__).parent/'replay.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))
