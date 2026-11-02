"""Generate tests/contact/s41_gap_fixture.h from the frozen S41 evidence.

Measured mapping C[a][c][b][d] (slave a, slave component c, master b, master
component d) comes from candidate_weights.npz ('measured', already divided by
mesh['scale']); geometry comes from mesh.json.

Run:  py docs/diagnostics/s41_20261030/gen_fixture.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT.parent / 'abaqus-research/evidence/2026-10-30-s41-gap'
OUT = ROOT / 'tests/contact/s41_gap_fixture.h'


def main():
    mesh = json.loads((EVIDENCE / 'mesh.json').read_text())
    measured = np.load(EVIDENCE / 'candidate_weights.npz')['measured']
    sids, mids = mesh['slave_ids'], mesh['master_ids']
    assert measured.shape == (len(sids), 3, len(mids), 3), measured.shape

    nodes = {int(k): v for k, v in mesh['nodes'].items()}
    lines = [
        '// S41 geometry and independently measured Abaqus constraint',
        '// coefficients. Fine 4x4 quad slave tied to the coarse 2x2 quad',
        '// master with a retained normal gap g=0.05 (ADJUST=NO), complete',
        '// flat coverage. The 75x27 vector mapping was measured with per',
        '// master-node three-component basis displacements (candidate max',
        f'// coefficient error 1.55e-15). Source: abaqus-research/evidence/',
        '// 2026-10-30-s41-gap (mesh.json, candidate_weights.npz "measured").',
        '#pragma once',
        '#include <array>',
        '#include <map>',
        '#include <vector>',
        '#include "contact/MortarGeometry.h"',
        'namespace s41fixture {',
    ]
    lines.append('inline std::map<int, mortar::Vec3> nodes() { return {')
    for nid in sorted(nodes):
        x, y, z = nodes[nid]
        lines.append(f'{{{nid}, mortar::Vec3({x!r},{y!r},{z!r})}},')
    lines.append('}; }')

    for name, key in [('master_faces', 'master_faces'),
                      ('slave_faces', 'slave_faces')]:
        lines.append(f'inline std::vector<std::array<int,4>> {name}() {{ return {{')
        for face in mesh[key]:
            lines.append('{' + ','.join(str(n) for n in face) + '},')
        lines.append('}; }')

    lines.append('inline const std::vector<int> master_ids = {' +
                 ','.join(str(n) for n in mids) + '};')
    lines.append('inline const std::vector<int> slave_ids = {' +
                 ','.join(str(n) for n in sids) + '};')

    lines.append(
        f'inline const double coeffs[{len(sids)}][3][{len(mids)}][3] = {{')
    for a in range(len(sids)):
        rows = []
        for c in range(3):
            terms = []
            for b in range(len(mids)):
                terms.append('{' + ','.join(
                    repr(float(measured[a, c, b, d])) for d in range(3)) + '}')
            rows.append('  {' + ','.join(terms) + '}')
        lines.append(' {' + ',\n'.join(rows) + '},')
    lines.append('};')
    lines.append('}  // namespace s41fixture')
    lines.append('')

    OUT.write_text('\n'.join(lines))
    print(f'wrote {OUT} ({OUT.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
