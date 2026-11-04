"""Read-only audit of existing C3D8 validation CSVs (no Abaqus rerun)."""
import csv
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'test_case/.work/validation/release'


def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def main():
    cases = []
    for config in ['element/c3d8/validation_cases.json', 'element/c3d8/official/validation_cases.json']:
        cases += json.loads((ROOT / 'test_case' / config).read_text(encoding='utf-8'))['test_cases']
    results = []
    for case in cases:
        for comp in case.get('expected', {}).get('compare_files', []):
            if comp['type'] != 'csv':
                continue
            bp, ap = WORK / comp['baseline'], WORK / comp['actual']
            if not bp.exists() or not ap.exists():
                raise FileNotFoundError((bp, ap))
            b = list(csv.DictReader(bp.open(encoding='utf-8-sig')))
            a = list(csv.DictReader(ap.open(encoding='utf-8-sig')))
            assert len(b) == len(a)
            groups = {}
            for i, (br, ar) in enumerate(zip(b, a), 2):
                cols = ['value'] if 'value' in br else ['u1', 'u2', 'u3', 'mag']
                assert all(br[k] == ar[k] for k in br if k not in cols), (case['name'], i)
                for col in cols:
                    x, y = float(br[col]), float(ar[col])
                    group = br.get('variable', 'U')
                    groups.setdefault(group, []).append((x, y, i, br.get('component', col)))
            for group, data in groups.items():
                scale = max(abs(x) for x, *_ in data)
                significant = [p for p in data if abs(p[0]) > scale * 1e-6]
                maxrel = max(data, key=lambda p: abs(p[1]-p[0])/abs(p[0]) if p[0] else (float('inf') if p[1] else 0))
                results.append(dict(case=case['name'], field=group, n=len(data), scale=scale,
                    max_abs=max(abs(y-x) for x,y,*_ in data),
                    max_rel_significant=max((abs(y-x)/abs(x) for x,y,*_ in significant), default=0),
                    max_rel_location=maxrel,
                    normalized_max=max(abs(y-x) for x,y,*_ in data)/scale if scale else None,
                    f32_exact=sum(f32(y)==x for x,y,*_ in significant), significant_n=len(significant),
                    all_reference_f32=all(f32(x)==x for x,*_ in data),
                    zero_mutation_pass=all(abs(x)<=max(comp['atol'], comp['rtol']*abs(x)) for x,*_ in data),
                    strict_fail=sum(abs(y-x)>max(1e-6*max(abs(x),abs(y)), {'U':1e-12,'S':1e-7,'E':1e-12,'EVOL':1e-12}.get(group,1e-12)) for x,y,*_ in data)))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
