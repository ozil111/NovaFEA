"""Reproduce S42's current geometry rejection and an overlap-only control.

Run from NovaFea with its Python environment, after the formal S42 validation.
The generated input is a diagnostic copy; tracked case inputs stay unchanged.
"""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
CASE = ROOT / 'test_case/.work/validation/release/contact_implicit/seg2seg/suite/s42_perturb_tension'
PREFIX = 's42_perturb_tension'


def compare(actual, baseline, keys, values, atol):
    def read(path):
        with path.open(encoding='utf-8-sig') as stream:
            return {tuple(r[k] for k in keys): np.array([float(r[v]) for v in values])
                    for r in csv.DictReader(stream)}
    a, b = read(actual), read(baseline)
    assert a.keys() == b.keys(), 'CSV row identity mismatch'
    errors = [(key, a[key]-b[key]) for key in b]
    flat = np.concatenate([e for _, e in errors])
    key, delta = max(errors, key=lambda row: np.max(np.abs(row[1])))
    failures = []
    for k, difference in errors:
        tol = np.maximum(atol, .02*np.maximum(np.abs(a[k]),np.abs(b[k])))
        for i in np.flatnonzero(np.abs(difference)>tol):
            failures.append(dict(key=k, column=values[i], actual=float(a[k][i]), baseline=float(b[k][i]),
                                 delta=float(abs(difference[i])), tolerance=float(tol[i])))
    return dict(max_abs=float(np.max(np.abs(flat))), rms=float(np.sqrt(np.mean(flat**2))),
                worst_key=key, worst_actual=a[key].tolist(), worst_baseline=b[key].tolist(),
                failed_components=len(failures), failure_examples=failures[:5])


def main():
    original = CASE / (PREFIX+'.jsonc')
    raw = original.read_bytes()
    model = json.loads(raw)
    nodes = {n['nid']: np.array([n[c] for c in ('x','y','z')]) for n in model['mesh']['nodes']}
    elements = {e['eid']: e['nids'] for e in model['mesh']['elements']}
    tie = model['contact'][0]
    report = dict(input_sha256=hashlib.sha256(raw).hexdigest(),
                  consumer_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  original_integration=tie['integration'], adjust=tie['adjust'], geometry={})
    for side in ('master','slave'):
        stats = []
        for eid, face in tie[side+'_faces']:
            assert face in (1,2)
            ids = elements[eid][0:4] if face == 1 else elements[eid][4:8]
            x = np.array([nodes[n] for n in ids])
            defect = np.linalg.norm(x[0]+x[2]-x[1]-x[3])
            limit = 1e-9*(np.linalg.norm(x[2]-x[0])+np.linalg.norm(x[3]-x[1]))
            stats.append(dict(element=eid, nodes=ids, defect=float(defect), limit=float(limit),
                              z_range=[float(x[:,2].min()),float(x[:,2].max())]))
        report['geometry'][side] = dict(faces=len(stats), rejected=sum(s['defect']>s['limit'] for s in stats),
                                        max_defect=max(s['defect'] for s in stats), example=stats[0],
                                        z_range=[min(s['z_range'][0] for s in stats),max(s['z_range'][1] for s in stats)])
    # Preserve fresh formal failure evidence before any later validation run.
    (OUT/'validation_report.txt').write_bytes((ROOT/'test_case/reports/validation/release/test_report.txt').read_bytes())
    tie['integration'] = 'overlap'
    control = OUT/'overlap.jsonc'
    control.write_text(json.dumps(model,indent=2),encoding='utf-8')
    command = [str(ROOT/'bin/Release/NovaFEA_app.exe'),'-i',str(control),'--output-csv',str(OUT/'overlap')]
    run = subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (OUT/'overlap.log').write_text(run.stdout+run.stderr,encoding='utf-8')
    report['overlap_returncode'] = run.returncode
    if run.returncode == 0:
        for suffix in ('_abaqus_disp.csv','_abaqus_elements.csv'):
            (OUT/(PREFIX+suffix)).write_bytes((CASE/(PREFIX+suffix)).read_bytes())
        report['displacement'] = compare(OUT/'overlap_disp.csv',OUT/(PREFIX+'_abaqus_disp.csv'),['node_label'],['u1','u2','u3'],1e-8)
        report['elements'] = compare(OUT/'overlap_elements.csv',OUT/(PREFIX+'_abaqus_elements.csv'),
                                     ['element_label','integration_point','variable','component'],['value'],.01)
    (OUT/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
