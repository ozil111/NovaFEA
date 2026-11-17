"""Read-only LG09 diagnostic: rebuild F-bar/LE from each solver's own U.
Run with the project Python and --workspace pointing at retained validation data.
No solver, tolerance or reference changes.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def model(path):
    nodes, elements, section = {}, {}, ""
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            section = line.split(",")[0].upper()
            continue
        a = [x.strip() for x in line.split(",") if x.strip()]
        if section == "*NODE":
            nodes[int(a[0])] = np.array(list(map(float, a[1:4])))
        elif section == "*ELEMENT":
            elements[int(a[0])] = list(map(int, a[1:9]))
    return nodes, elements


def fields(path):
    result = {}
    for r in csv.DictReader(path.open()):
        if r["variable"] in ("S", "LE"):
            result[(r["variable"], int(r["element_label"]), int(r["integration_point"]), r["component"])] = float(r["value"])
    return result


def stats(actual, reference):
    keys = list(reference)
    delta = np.array([actual[k] - reference[k] for k in keys])
    i = int(np.argmax(abs(delta)))
    return dict(max_abs=float(abs(delta[i])), rms=float(np.sqrt(np.mean(delta**2))), worst=keys[i], signed=float(delta[i]))


def audit(folder, case):
    p = folder / case
    nodes, elements = model(p / (case + ".inp"))
    signs = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    gauss = np.array([[x,y,z] for z in [-1,1] for y in [-1,1] for x in [-1,1]]) / np.sqrt(3)
    results, raw = {}, {}
    for solver, suffix in [("novafea", ""), ("abaqus", "_abaqus")]:
        u = {int(r["node_label"]): np.array([float(r[c]) for c in ("u1","u2","u3")]) for r in csv.DictReader((p/(case+suffix+"_disp.csv")).open())}
        output = fields(p/(case+suffix+"_elements.csv"))
        rebuilt, stress_log, blocks = {}, {}, {}
        force = {n:np.zeros(3) for n in nodes}
        force_bar = {n:np.zeros(3) for n in nodes}
        for eid, conn in elements.items():
            X = np.array([nodes[n] for n in conn]); x = X + np.array([u[n] for n in conn])
            Fs, w0, w1 = [], [], []
            for gp in gauss:
                dn = np.empty((8,3))
                for j in range(3):
                    other = [k for k in range(3) if k != j]
                    dn[:,j] = signs[:,j] * np.prod(1 + signs[:,other]*gp[other], axis=1)/8
                j0 = X.T @ dn; j1 = x.T @ dn
                Fs.append(j1 @ np.linalg.inv(j0)); w0.append(np.linalg.det(j0)); w1.append(np.linalg.det(j1))
            jbar = sum(w1)/sum(w0)
            all_g=[]
            for gp in gauss:
                dn = np.empty((8,3))
                for j in range(3):
                    other=[k for k in range(3) if k!=j]
                    dn[:,j]=signs[:,j]*np.prod(1+signs[:,other]*gp[other],axis=1)/8
                all_g.append(dn@np.linalg.inv(x.T@dn))
            avg_g = sum(w*g for w,g in zip(w1,all_g))/sum(w1)
            for ip,gp in enumerate(gauss,1):
                dn = np.empty((8,3))
                for j in range(3):
                    other = [k for k in range(3) if k != j]
                    dn[:,j] = signs[:,j] * np.prod(1 + signs[:,other]*gp[other], axis=1)/8
                g = dn @ np.linalg.inv(x.T @ dn)
                sig = np.zeros((3,3))
                for comp,i,j in [("11",0,0),("22",1,1),("33",2,2),("12",0,1),("13",0,2),("23",1,2)]:
                    sig[i,j] = sig[j,i] = output[("S",eid,ip,"S"+comp)]
                for n,f in zip(conn,w1[ip-1]*(g @ sig)):
                    force[n] += f
                for n,f in zip(conn,jbar*w0[ip-1]*(g @ sig + np.trace(sig)/3*(avg_g-g))):
                    force_bar[n] += f
            # tr(S) is constant per element in these outputs; integrated B-bar
            # force correction then cancels, so standard current gradients suffice.
            for ip,F in enumerate(Fs,1):
                Fbar = F*(jbar/np.linalg.det(F))**(1/3)
                ev,Q = np.linalg.eigh(Fbar@Fbar.T)
                L = (Q*(np.log(ev)/2))@Q.T
                S = 2*(210000/2.6)*L + (210000*.3/(1.3*.4))*np.trace(L)*np.eye(3)
                # CSV LE uses engineering shear; stress uses tensor shear.
                for comp,i,j in [("11",0,0),("22",1,1),("33",2,2),("12",0,1),("13",0,2),("23",1,2)]:
                    rebuilt[("LE",eid,ip,"LE"+comp)] = float(L[i,j]*(1 if i==j else 2))
                    stress_log[("S",eid,ip,"S"+comp)] = float(S[i,j])
                blocks[eid] = float(X[:,0].mean())
        observed_le = {k:v for k,v in output.items() if k[0]=="LE"}
        observed_s = {k:v for k,v in output.items() if k[0]=="S"}
        results[solver] = {"LE_own_geometry":stats(rebuilt,observed_le),"S_vs_DlogFbar_diagnostic_only":stats(stress_log,observed_s)}
        free = []
        reaction = []
        for n,f in force.items():
            X = nodes[n]
            for j in range(3):
                prescribed = X[0] == 0 or (j == 1 and X[0] == 200 and X[1] in (0,2) and X[2] in (0,2))
                (reaction if prescribed else free).append(abs(f[j]))
        free_bar=[]
        for n,f in force_bar.items():
            X=nodes[n]
            for j in range(3):
                if not (X[0]==0 or (j==1 and X[0]==200 and X[1] in (0,2) and X[2] in (0,2))):free_bar.append(abs(f[j]))
        results[solver]["modified_volume_force_diagnostic"] = float(max(free_bar))
        results[solver]["reconstructed_equilibrium"] = dict(max_free_force=max(free),max_reaction=max(reaction),ratio=max(free)/max(reaction),note="Abaqus uses float32 U/S output; reconstruction includes roundoff")
        raw[solver] = (output, rebuilt, blocks)
    a, ar, blocks = raw["novafea"]; b, br, _ = raw["abaqus"]
    results["comparison"] = {v:stats({k:a[k] for k in b if k[0]==v},{k:b[k] for k in b if k[0]==v}) for v in ("S","LE")}
    results["LE_geometry_difference"] = stats(ar,br)
    results["by_region"] = {}
    for region,lo,hi in [("root",0,4.01),("interior",4.01,195.99),("tip",195.99,201)]:
        results["by_region"][region] = {v: stats({k:a[k] for k in b if k[0]==v and lo<=blocks[k[1]]<hi},{k:b[k] for k in b if k[0]==v and lo<=blocks[k[1]]<hi}) for v in ("S","LE")}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({c:audit(args.workspace,c) for c in ("lg09_mesh50","lg10_lg09_inc40","lg10_lg09_inc80")},indent=2))
