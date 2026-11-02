"""Generate tests/contact/s42_general_quad_fixture.h from the frozen S42 evidence.

Measured 25x49 scalar mapping W (slave node x master node) comes from
measured_vector.npz; geometry (interface nodes only) comes from mesh.json.
The interface quads are perturbed off parallelogram but stay coplanar with
zero gap and complete coverage.

Run:  py docs/diagnostics/s42_20261030/gen_fixture.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT.parent / 'abaqus-research/evidence/2026-10-30-s42-tie'
OUT = ROOT / 'tests/contact/s42_general_quad_fixture.h'


def main():
    mesh = json.loads((EVIDENCE / 'mesh.json').read_text())
    data = np.load(EVIDENCE / 'measured_vector.npz')
    w = data['W']
    sids, mids = mesh['slave_ids'], mesh['master_ids']
    assert list(data['slave_ids']) == sids
    assert list(data['master_ids']) == mids
    assert w.shape == (len(sids), len(mids)), w.shape

    keep = set(sids) | set(mids)
    nodes = {int(k): v for k, v in mesh['nodes'].items() if int(k) in keep}
    lines = [
        '// S42 geometry and independently measured Abaqus constraint',
        '// coefficients. General (non-parallelogram) planar Q4 interface:',
        '// master (36 faces) and slave (16 faces) quads perturbed off',
        '// parallelogram, coplanar zero gap, complete coverage, ADJUST=NO.',
        '// The 25x49 mapping was measured with per-master-node',
        '// three-component basis displacements (row-sum error 4.44e-16).',
        '// Source: abaqus-research/evidence/2026-10-30-s42-tie (mesh.json,',
        '// measured_vector.npz "W").',
        '#pragma once',
        '#include <array>',
        '#include <map>',
        '#include <vector>',
        '#include "contact/MortarGeometry.h"',
        'namespace s42fixture {',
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
        f'inline const double weights[{len(sids)}][{len(mids)}] = {{')
    for a in range(len(sids)):
        lines.append('{' + ','.join(repr(float(x)) for x in w[a]) + '},')
    lines.append('};')
    lines.append('}  // namespace s42fixture')
    lines.append('')

    OUT.write_text('\n'.join(lines))
    print(f'wrote {OUT} ({OUT.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
