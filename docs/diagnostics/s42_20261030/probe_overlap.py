"""Measure NovaFea overlap W without modifying or instrumenting its solver."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def main(experiment):
    out = Path(__file__).resolve().parent
    root = out.parents[2]
    scratch = root/'test_case/.work/diagnostics/s42_overlap'
    scratch.mkdir(parents=True, exist_ok=True)
    mesh = json.loads((experiment/'mesh.json').read_text())
    model = json.loads((out/'overlap.jsonc').read_text())
    mids, sids, body = (mesh[k] for k in ('master_ids','slave_ids','body_ids'))
    model['nodeset'] = [dict(nsid=10000+n,nids=[n]) for n in body]
    W = np.zeros((len(sids),len(mids)))
    logs = []
    observations = []
    for j, m in enumerate(mids):
        model['boundary'] = [dict(bid=3*i+d+1,dof='xyz'[d],nsid=10000+n,typeid=1,
                                   value=.001 if n==m and d==2 else 0.)
                             for i,n in enumerate(body) for d in range(3)]
        source = scratch/'basis.jsonc'
        source.write_text(json.dumps(model),encoding='utf-8')
        prefix = scratch/'basis'
        run = subprocess.run([str(root/'bin/Release/NovaFEA_app.exe'),'-i',str(source),'--output-csv',str(prefix)],
                             cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace')
        logs.append('master node %d\n%s\n%s' % (m,run.stdout,run.stderr))
        if run.returncode:
            (out/'overlap_basis.log').write_text('\n'.join(logs),encoding='utf-8')
            raise RuntimeError('NovaFea basis solve failed for '+str(m))
        with (scratch/'basis_disp.csv').open() as stream:
            u={int(r['node_label']):[float(r[c]) for c in ('u1','u2','u3')] for r in csv.DictReader(stream)}
        assert abs(u[m][2]-.001)<1e-12, 'Prescribed main motion was not applied'
        W[:,j]=[u[s][2]/.001 for s in sids]
        observations.append([u[s] for s in sids])
    np.savez(out/'overlap_weights.npz',W=W,slave_u=np.array(observations),master_ids=mids,slave_ids=sids)
    (out/'overlap_basis.log').write_text('\n'.join(logs),encoding='utf-8')
    error=np.max(abs(W.sum(1)-1))
    assert error<1e-5, 'Unexpectedly large constant field error'
    print('Measured overlap W:',W.shape,'row sum error',error)


if __name__=='__main__':
    main(Path(sys.argv[1]))
