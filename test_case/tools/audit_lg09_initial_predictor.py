"""LG09-only diagnostic of first-trial geometry and an elastic lifting predictor.
No production solver changes. Uses the deck's nodes/elements, E=210000, nu=.3,
root x=0 fixed and four end corners y-displaced. Requires numpy/scipy.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def run(path, tip, include_displacements=False):
    nodes, elements, section = {}, {}, ""
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("**"): continue
        if line.startswith("*"): section = line.split(",")[0].upper(); continue
        a = [x.strip() for x in line.split(",") if x.strip()]
        if section == "*NODE": nodes[int(a[0])] = list(map(float,a[1:4]))
        if section == "*ELEMENT": elements[int(a[0])] = list(map(int,a[1:9]))
    labels = sorted(nodes); index = {n:i for i,n in enumerate(labels)}
    X = np.array([nodes[n] for n in labels]); eids = sorted(elements)
    conn = np.array([[index[n] for n in elements[e]] for e in eids])
    signs = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    gps = np.array([[x,y,z] for z in [-1,1] for y in [-1,1] for x in [-1,1]])/np.sqrt(3)
    dn = np.zeros((8,8,3))
    for p,gp in enumerate(gps):
        for j in range(3):
            other=[k for k in range(3) if k!=j]
            dn[p,:,j]=signs[:,j]*np.prod(1+signs[:,other]*gp[other],axis=1)/8
    def jacobians(x):return np.einsum('eai,paj->epij',x[conn],dn)
    J0=jacobians(X);w=np.linalg.det(J0)
    g=np.einsum('paj,epji->epai',dn,np.linalg.inv(J0))
    avg=np.sum(w[:,:,None,None]*g,axis=1)/np.sum(w,axis=1)[:,None,None]
    mu=210000/2.6;lam=210000*.3/(1.3*.4)
    D=np.zeros((6,6));D[:3,:3]=lam;D[np.arange(3),np.arange(3)]+=2*mu;D[3:,3:]=mu*np.eye(3)
    rows=[];cols=[];values=[]
    for e,c in enumerate(conn):
        ke=np.zeros((24,24))
        for ip in range(8):
            B=np.zeros((6,24))
            for a in range(8):
                for j in range(3):
                    B[j,3*a+j]=g[e,ip,a,j]
                    B[:3,3*a+j]+=(avg[e,a,j]-g[e,ip,a,j])/3
                for r,(i,j) in enumerate([(0,1),(1,2),(0,2)],3):
                    B[r,3*a+i]=g[e,ip,a,j];B[r,3*a+j]=g[e,ip,a,i]
            ke+=w[e,ip]*(B.T@D@B)
        dofs=(3*c[:,None]+np.arange(3)).ravel()
        rows.extend(np.repeat(dofs,24));cols.extend(np.tile(dofs,24));values.extend(ke.ravel())
    K=coo_matrix((values,(rows,cols)),shape=(3*len(X),3*len(X))).tocsr()
    fixed=np.zeros((len(X),3),dtype=bool);fixed[X[:,0]==0,:]=True
    corners=(X[:,0]==200)&np.isin(X[:,1],[0,2])&np.isin(X[:,2],[0,2])
    assert corners.sum()==4 and (X[:,0]==0).sum()==9, 'Scope is LG09 mesh50'
    fixed[corners,1]=True;fixed=fixed.ravel();free=~fixed
    zero=np.zeros((len(X),3));zero[corners,1]=tip
    pred=zero.ravel().copy();pred[free]=spsolve(K[free][:,free],-(K@pred)[free]);pred=pred.reshape((-1,3))
    def geometry(u):
        out={}
        for stage,fraction in [('midpoint',.5),('endpoint',1.)]:
            det=np.linalg.det(jacobians(X+fraction*u));bad=np.argwhere(det<=0)
            where=np.unravel_index(np.argmin(det),det.shape)
            out[stage]=dict(min_detJ=float(det.min()),min_detJ_ratio=float((det/w).min()),minimum_at=[eids[where[0]],int(where[1]+1)],invalid_ip_count=len(bad),invalid_elements=sorted({eids[e] for e,p in bad}))
        return out
    result = dict(input=str(path.resolve()),tip_increment=tip,original_trial=geometry(zero),elastic_predictor=geometry(pred),predictor_max_free_linear_residual=float(abs((K@pred.ravel())[free]).max()),tip_free_center_u=pred[(X[:,0]==200)&(X[:,1]==1)&(X[:,2]==1)].tolist(),note='Valid geometry of predictor does not prove nonlinear convergence')
    if include_displacements: result['predictor_displacements'] = pred.tolist(); result['node_labels'] = labels
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inp',type=Path);p.add_argument('--tip',type=float,default=4.);p.add_argument('--output',type=Path,required=True);p.add_argument('--include-displacements',action='store_true');a=p.parse_args()
    r=run(a.inp,a.tip,a.include_displacements);a.output.write_text(json.dumps(r,indent=2),encoding='utf-8');print(json.dumps(r,indent=2))
