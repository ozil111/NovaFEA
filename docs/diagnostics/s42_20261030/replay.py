"""Fixed-stiffness S42 replay, using measured Abaqus/NovaFea constraint maps."""
import importlib.util
import csv
import json
from pathlib import Path
import sys

import numpy as np


def stress(mesh, ids, u, average=True):
    """Small-strain C3D8R stress using a volume-average or centre gradient."""
    index={n:i for i,n in enumerate(ids)}
    E,nu=21000000.,.3
    mu,lam=E/(2*(1+nu)),E*nu/((1+nu)*(1-2*nu))
    C=np.diag([2*mu]*3+[mu]*3); C[:3,:3]+=lam
    signs=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                    [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    result={}
    for eid,conn in mesh['elements'].items():
        x=np.array([mesh['nodes'][str(n)] for n in conn])
        if average:
            g=1/np.sqrt(3); volume=0.; integral=np.zeros((8,3))
            for a in (-g,g):
                for b in (-g,g):
                    for c in (-g,g):
                        q=np.array([a,b,c]); dN=np.empty((8,3))
                        for d in range(3):
                            others=[k for k in range(3) if k!=d]
                            dN[:,d]=signs[:,d]*np.prod(1+signs[:,others]*q[others],axis=1)/8
                        J=x.T@dN; det=np.linalg.det(J)
                        assert det>0
                        integral+=(dN@np.linalg.inv(J))*det; volume+=det
            grad=integral/volume
        else:
            grad=(signs/8)@np.linalg.inv(x.T@(signs/8))
        h=u[[index[n] for n in conn]].T@grad
        strain=np.r_[np.diag(h),h[0,1]+h[1,0],h[0,2]+h[2,0],h[1,2]+h[2,1]]
        result[int(eid)]=C@strain
    return result


def main(experiment):
    out=Path(__file__).resolve().parent
    spec=importlib.util.spec_from_file_location('helpers',out.parent/'s06_20261030/replay.py')
    helpers=importlib.util.module_from_spec(spec); spec.loader.exec_module(helpers)
    mesh=json.loads((experiment/'mesh.json').read_text())
    observed=json.loads((experiment/'basis_u.json').read_text())
    ids=sorted(map(int,mesh['nodes'])); idx={n:i for i,n in enumerate(ids)}
    mids,sids=mesh['master_ids'],mesh['slave_ids']
    A=np.array([[[[observed['b%d_%d'%(m,d)][str(s)][c]/mesh['scale'] for d in range(3)]
                  for m in mids] for c in range(3)] for s in sids])
    Wn=np.load(out/'overlap_weights.npz')['W']; Wa=A[:,2,:,2]
    scalar=np.einsum('ab,ij->aibj',Wa,np.eye(3))
    np.savez(out/'measured_weights.npz',abaqus_vector=A,abaqus_scalar=Wa,novafea_overlap=Wn,
             master_ids=mids,slave_ids=sids)
    full=json.loads((experiment/'original_u.json').read_text())['Step-1']
    fulls=json.loads((experiment/'original_s.json').read_text())
    references={'novafea_overlap':helpers.read_u(out/'overlap_disp.csv',ids),
                'abaqus_csv':helpers.read_u(out/'s42_perturb_tension_abaqus_disp.csv',ids),
                'abaqus_full':np.array([full[str(n)] for n in ids])}
    report=dict(weight_max_difference=float(np.max(abs(Wa-Wn))),
                vector_minus_scalar_max=float(np.max(abs(A-scalar))),
                support_difference_count=int(np.sum((abs(Wa)>1e-10)!=(abs(Wn)>1e-10))),
                row_sum_errors={'abaqus':float(np.max(abs(Wa.sum(1)-1))),
                                'novafea_overlap':float(np.max(abs(Wn.sum(1)-1)))},
                affine_errors={},stress_recovery={},replay={},constraint_residual={})
    for test in mesh['tests']:
        if 'axis' not in test: continue
        expected=np.zeros((len(sids),3))
        expected[:,test['dof']]=[mesh['nodes'][str(n)][test['axis']] for n in sids]
        measured=np.array([observed[test['name']][str(n)] for n in sids])/mesh['scale']
        report['affine_errors'][test['name']]=float(np.max(abs(measured-expected)))
    for name,u in references.items():
        report['stress_recovery'][name]={}
        for method in ('centre','average'):
            s=stress(mesh,ids,u,method=='average')
            if name=='abaqus_full':
                report['stress_recovery'][name][method]=float(max(np.max(abs(s[int(e)]-v)) for e,v in fulls.items()))
            else:
                csvpath=out/('overlap_elements.csv' if name=='novafea_overlap' else 's42_perturb_tension_abaqus_elements.csv')
                report['stress_recovery'][name][method]=helpers.stress_compare(s,csvpath)
    K=np.zeros((len(ids)*3,len(ids)*3))
    for line in (experiment/'stiffness_STIF1.mtx').read_text().splitlines():
        a,da,b,db,v=line.split(','); i=3*idx[int(a)]+int(da)-1; j=3*idx[int(b)]+int(db)-1
        K[i,j]=K[j,i]=float(v)
    independent=[n for n in ids if n not in sids]; ri={n:i for i,n in enumerate(independent)}
    Kn=np.fromfile(out/'novafea_stiffness.bin',dtype=np.float64).reshape(K.shape)
    report['stiffness_difference']=dict(max_abs=float(np.max(abs(Kn-K))),
                                       relative_frobenius=float(np.linalg.norm(Kn-K)/np.linalg.norm(K)))
    maps={'novafea_overlap_W':np.einsum('ab,ij->aibj',Wn,np.eye(3)),
          'abaqus_scalar_W':scalar,'abaqus_vector':A}
    candidates={name:(K,B) for name,B in maps.items()}
    candidates.update({'novafea_K__'+name:(Kn,B) for name,B in maps.items() if name!='abaqus_vector'})
    solutions={}
    for name,(stiffness,B) in candidates.items():
        T=np.zeros((len(ids)*3,len(independent)*3))
        for n in independent:
            T[3*idx[n]:3*idx[n]+3,3*ri[n]:3*ri[n]+3]=np.eye(3)
        for a,s in enumerate(sids):
            for b,m in enumerate(mids):
                T[3*idx[s]:3*idx[s]+3,3*ri[m]:3*ri[m]+3]=B[a,:,b,:]
        Kr=T.T@stiffness@T; q=np.zeros(len(independent)*3); fixed=[]
        for n in independent:
            z=mesh['nodes'][str(n)][2]
            if z==0: fixed.extend([3*ri[n]+d for d in range(3)])
            if z==2: fixed.append(3*ri[n]+2); q[3*ri[n]+2]=.001
        free=sorted(set(range(len(q)))-set(fixed))
        q[free]=np.linalg.solve(Kr[np.ix_(free,free)],-Kr[np.ix_(free,fixed)]@q[fixed])
        u=(T@q).reshape(-1,3); solutions[name]=u; s=stress(mesh,ids,u)
        report['replay'][name]={}; report['constraint_residual'][name]={}
        for target,v in references.items():
            metric=dict(max_u_error=float(np.max(abs(u-v))))
            atol=1e-8; tol=np.maximum(atol,.02*np.maximum(abs(u),abs(v)))
            metric['failed_displacement_components']=int(np.sum(abs(u-v)>tol))
            if target=='abaqus_full':
                metric['max_stress_error']=float(max(np.max(abs(s[int(e)]-v)) for e,v in fulls.items()))
            else:
                path=out/('overlap_elements.csv' if target=='novafea_overlap' else 's42_perturb_tension_abaqus_elements.csv')
                metric['stress']=helpers.stress_compare(s,path)
            report['replay'][name][target]=metric
            residual=v[[idx[n] for n in sids]]-np.einsum('aibj,bj->ai',B,v[[idx[n] for n in mids]])
            report['constraint_residual'][name][target]=float(np.max(abs(residual)))
    np.savez(out/'replayed_displacements.npz',ids=ids,**solutions)
    s=stress(mesh,ids,solutions['novafea_K__abaqus_scalar_W'])
    names=['S11','S22','S33','S12','S13','S23']; failures=[]
    with (out/'s42_perturb_tension_abaqus_elements.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['variable']!='S': continue
            a=s[int(r['element_label'])][names.index(r['component'])]; b=float(r['value'])
            delta=abs(a-b); tol=max(.01,.02*max(abs(a),abs(b)))
            if delta>tol:
                failures.append(dict(element=int(r['element_label']),component=r['component'],
                                     actual=float(a),abaqus=b,delta=float(delta),tolerance=tol))
    (out/'remaining_stress_failures.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
    (out/'replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
