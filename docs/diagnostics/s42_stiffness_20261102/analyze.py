"""Independent S42 stiffness decomposition; never modifies solver or baselines."""
import json, re, importlib.util, hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OLD=ROOT/'docs/diagnostics/s42_20261030'
EXP=ROOT.parent/'abaqus-research/local/experiments/s42-controlled-20261030'
mesh=json.loads((EXP/'mesh.json').read_text())
ids=sorted(map(int,mesh['nodes'])); idx={n:i for i,n in enumerate(ids)}
size=3*len(ids)
Ka=np.zeros((size,size))
for line in (EXP/'stiffness_STIF1.mtx').read_text().splitlines():
    a,da,b,db,v=line.split(','); i=3*idx[int(a)]+int(da)-1; j=3*idx[int(b)]+int(db)-1
    Ka[i,j]=Ka[j,i]=float(v)
Kn=np.fromfile(OLD/'novafea_stiffness.bin').reshape(size,size)
sign=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
H=np.array([[1,1,1,-1],[-1,-1,1,1],[1,-1,-1,-1],[-1,1,-1,1],[1,-1,-1,1],[-1,1,-1,-1],[1,1,1,1],[-1,-1,1,-1]])
E,nu=21000000.,.3; mu=E/(2*(1+nu)); lam=E*nu/((1+nu)*(1-2*nu))
D=np.diag([2*mu]*3+[mu]*3); D[:3,:3]+=lam
# Extract only explicit scalar assignments of the existing EAS modal kernel.
src=(ROOT/'system/element/c3d8r/C3D8RStiffnessMatrix.cpp').read_text(encoding='utf-8')
block=src[src.index('// ========== 对角项'):src.index('// ===================================================================\n// **第四阶段')]
assign=[]
for statement in re.findall(r'(?:K_uu\[.*?|K_au\[.*?|K_aa\(.*?|double H\w*\s*=.*?)\s*;',block,re.S):
    s=re.sub(r'//[^\n]*','',statement).strip().removeprefix('double ')
    s=re.sub(r'K_uu\[(\d)\]\[(\d)\]\((\d),\s*(\d)\)',r'Kuu[\1,\2,\3,\4]',s)
    s=re.sub(r'K_au\[(\d)\]\((\d),\s*(\d)\)',r'Kau[\1,\2,\3]',s)
    s=re.sub(r'(K_aa|C)\((\d),\s*(\d)\)',lambda m: ('Kaa' if m[1]=='K_aa' else 'C')+'['+m[2]+','+m[3]+']',s)
    assign.append(' '.join(s.split()))
code='\n'.join(assign)
def kernel(C):
    env=dict(C=C,Kuu=np.zeros((4,4,3,3)),Kau=np.zeros((4,6,3)),Kaa=np.zeros((6,6)),factor_K123=8/3,factor_K4=8/9,factor_Kau=8/3)
    exec(code,{},env)
    return env['Kuu']-np.einsum('iak,ab,jbl->ijkl',env['Kau'],np.linalg.inv(env['Kaa']),env['Kau'])
def material_transform(A):
    # Same engineering-shear convention as rot_dmtx, order xx yy zz xy yz xz.
    pairs=[(0,0),(1,1),(2,2),(0,1),(1,2),(0,2)]
    T=np.empty((6,6))
    for r,(i,j) in enumerate(pairs):
        for c,(k,l) in enumerate(pairs):
            T[r,c]=A[i,k]*A[j,l] if k==l else A[i,k]*A[j,l]+A[i,l]*A[j,k]
    return T.T@D@T
variants={s:np.zeros_like(Ka) for s in ['current','centre','inverse','volume']}
volume_errors=[]
for eid,conn in mesh['elements'].items():
    x=np.array([mesh['nodes'][str(n)] for n in conn]); J0=x.T@(sign/8)
    js=[]; ds=[]; integral=np.zeros((8,3))
    for q in np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*3)).T.reshape(-1,3):
        dn=np.array([sign[:,d]*np.prod(1+sign[:,[k for k in range(3) if k!=d]]*q[[k for k in range(3) if k!=d]],axis=1)/8 for d in range(3)]).T
        J=x.T@dn; det=np.linalg.det(J); js.append(J); ds.append(det); integral+=dn@np.linalg.inv(J)*det
    V=sum(ds); grad=integral/V; B=np.zeros((6,24))
    for a in range(8):
        gx,gy,gz=grad[a]; B[:,3*a:3*a+3]=[[gx,0,0],[0,gy,0],[0,0,gz],[gy,gx,0],[0,gz,gy],[gz,0,gx]]
    gamma=(H-grad@(x.T@H))/8
    volume_errors.append(abs(V-8*np.linalg.det(J0)))
    for name,K in variants.items():
        A=np.linalg.inv(J0) if name=='inverse' else np.diag(1/np.linalg.norm(J0,axis=0))
        kc=kernel(material_transform(A))
        if name=='centre': modal=np.einsum('ak,ijkl,bl->ijab',J0,kc,J0)*np.linalg.det(J0)
        else: modal=sum(det*np.einsum('ak,ijkl,bl->ijab',J,kc,J)/8 for J,det in zip(js,ds))
        hg=np.einsum('pi,qj,ijab->paqb',gamma,gamma,modal).reshape(24,24)
        ke=B.T@D@B*(V if name=='volume' else 8*np.linalg.det(J0))+hg
        dofs=np.array([[3*idx[n]+d for d in range(3)] for n in conn]).ravel()
        K[np.ix_(dofs,dofs)]+=ke
result={'max_volume_vs_centre':max(volume_errors),'variants':{}}
for name,K in variants.items():
    result['variants'][name]={'max_vs_abaqus':float(abs(K-Ka).max()),'relative_vs_abaqus':float(np.linalg.norm(K-Ka)/np.linalg.norm(Ka)),'max_vs_export':float(abs(K-Kn).max())}
spec=importlib.util.spec_from_file_location('replay',OLD/'replay.py')
replay=importlib.util.module_from_spec(spec); spec.loader.exec_module(replay)
weights=np.load(OLD/'measured_weights.npz')['abaqus_scalar']
independent=[n for n in ids if n not in mesh['slave_ids']]; ri={n:i for i,n in enumerate(independent)}
T=np.zeros((size,3*len(independent)))
for n in independent: T[3*idx[n]:3*idx[n]+3,3*ri[n]:3*ri[n]+3]=np.eye(3)
for a,n in enumerate(mesh['slave_ids']):
    for b,m in enumerate(mesh['master_ids']): T[3*idx[n]:3*idx[n]+3,3*ri[m]:3*ri[m]+3]=weights[a,b]*np.eye(3)
fixed=[]; q0=np.zeros(T.shape[1])
for n in independent:
    z=mesh['nodes'][str(n)][2]
    if z==0: fixed.extend([3*ri[n]+d for d in range(3)])
    if z==2: fixed.append(3*ri[n]+2); q0[3*ri[n]+2]=.001
free=sorted(set(range(len(q0)))-set(fixed))
ref=json.loads((EXP/'original_u.json').read_text())['Step-1']
refs=json.loads((EXP/'original_s.json').read_text())
for name,K in variants.items():
    kr=T.T@K@T; q=q0.copy()
    q[free]=np.linalg.solve(kr[np.ix_(free,free)],-kr[np.ix_(free,fixed)]@q[fixed])
    u=(T@q).reshape(-1,3); stresses=replay.stress(mesh,ids,u)
    failures=[]
    for e,component in [(16,3),(83,3),(87,3)]:
        a=float(stresses[e][component]); b=refs[str(e)][component]
        failures.append(dict(element=e,S12=a,abaqus=b,delta=abs(a-b)))
    result['variants'][name].update(max_u_error=float(np.max(abs(u-np.array([ref[str(n)] for n in ids])))),max_stress_error=float(max(np.max(abs(stresses[int(e)]-v)) for e,v in refs.items())),remaining_three=failures)
assert result['variants']['current']['max_vs_export']<1e-6
assert result['variants']['centre']['relative_vs_abaqus']<1e-13
assert result['variants']['centre']['max_stress_error']<1e-7
result['inputs']={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [EXP/'mesh.json',EXP/'stiffness_STIF1.mtx',EXP/'original_u.json',EXP/'original_s.json',OLD/'novafea_stiffness.bin',OLD/'measured_weights.npz',ROOT/'system/element/c3d8r/C3D8RStiffnessMatrix.cpp']}
print(json.dumps(result,indent=2))
Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2))

