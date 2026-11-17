"""Read-only LG09 timestep/precision diagnostic; no reference or tolerance updates."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from audit_c3d8_lg_residuals import fields, stats


def compare(a, b, atol):
    assert a.keys() == b.keys(), "Field identities differ"
    result = stats(a, b)
    # Same symmetric math.isclose rule as SymTest's numeric core.
    bad = [k for k in b if not math.isclose(a[k], b[k], rel_tol=.02, abs_tol=atol)]
    result.update(total=len(b), mismatched=len(bad), mismatched_sample=bad[:10])
    return result


def node_u(path, long_form):
    rows = csv.DictReader(path.open(encoding="utf-8-sig"))
    if long_form:
        return {(int(r["node_label"]), r["component"]):float(r["value"]) for r in rows if r["variable"] == "U"}
    return {(int(r["node_label"]), c.upper()):float(r[c]) for r in rows for c in ("u1","u2","u3")}


def audit(retained, native):
    name = "lg09_mesh50"
    actual_path = retained/name/(name+"_elements.csv")
    actual = fields(actual_path)
    actual_u = node_u(retained/name/(name+"_disp.csv"), False)
    result = {"references":{}, "inputs":{}}
    references = []
    for n,case in [(20,name),(40,"lg10_lg09_inc40"),(80,"lg10_lg09_inc80")]:
        references.append((str(n)+"_single", retained/case/(case+"_abaqus_elements.csv"), retained/case/(case+"_abaqus_nodes.csv")))
    for folder in ["inc20full","inc320","inc1280","matched","matched_strict"]:
        if (native/folder/"probe_abaqus_elements.csv").exists():
            references.append((folder, native/folder/"probe_abaqus_elements.csv", native/folder/"probe_abaqus_nodes.csv"))
    for label,ep,np in references:
        ref = fields(ep)
        result["references"][label] = {v:compare({k:actual[k] for k in ref if k[0]==v}, {k:ref[k] for k in ref if k[0]==v},atol) for v,atol in [("S",.01),("LE",1e-8)]}
        result["references"][label]["U"] = compare(actual_u,node_u(np,True),1e-8)
        result["inputs"][label] = {str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ep,np]}
    result["inputs"]["actual"] = {str(actual_path.resolve()):hashlib.sha256(actual_path.read_bytes()).hexdigest()}
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retained", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a=p.parse_args();r=audit(a.retained,a.native)
    a.output.write_text(json.dumps(r,indent=2),encoding="utf-8")
    for name,channels in r["references"].items():
        print(name, {v:{k:s[k] for k in ["max_abs","rms","mismatched"]} for v,s in channels.items()})
