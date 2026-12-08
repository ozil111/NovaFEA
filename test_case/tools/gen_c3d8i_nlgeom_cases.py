#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the C3D8I linear-elastic large-deformation (NLGEOM) TDD inputs.

Design source: Obsidian/novafea2026120402_开发c3d8i线弹性大变形单元.md
("C3D8I 线弹性大变形 TDD 设计").

TDD red phase: the cases are registered in
``implicit/element/c3d8i/validation_cases.json`` with fixed acceptance
tolerances.  The current C3D8I kernel has no NLGEOM ``residual|tangent``, so
the solve step of every NLGEOM=YES case is expected to fail.  Do not loosen
tolerances to turn cases green.

This script only writes the model inputs and the preprocessing scripts:

    implicit/element/c3d8i/<case>/<case>.inp
    implicit/element/c3d8i/<case>/import_export.nova

Registration lives in the hand-maintained ``validation_cases.json`` of the
same directory and is not rewritten here.

Conventions (design doc):
  - mm-N-MPa; cantilever meshes/materials are copied from the existing
    small-strain C3D8I cases (E=1000 MPa, nu=0.3; bulk case nu=0.49).
  - The rotation path of the warped patch is encoded as per-node-per-DOF
    tabular *AMPLITUDE curves with breakpoints exactly at the increment
    boundaries (no single linear ramp to the rotated end configuration);
    *STATIC, DIRECT keeps the accepted times on those breakpoints.
  - BC magnitude 1.0 with raw-value amplitude tables.
  - Cantilever tip *CLOAD carries an explicit linear ramp amplitude
    (BEND_RAMP) so NovaFEA and Abaqus/Standard share the loading history;
    Abaqus ramps an amplitude-less *CLOAD linearly over a static step,
    NovaFEA applies the full value from the first increment.
  - Element output always carries EVOL next to S/LE (YES) or S/E (NO),
    because the NovaFEA CSV exporter writes EVOL rows for every solid
    element and the element_fields comparator requires identical rows.
"""

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent          # test_case/tools
TEST_CASE_DIR = HERE.parent                     # test_case/
SUITE_DIR = TEST_CASE_DIR / 'implicit' / 'element' / 'c3d8i'

ZERO_TOL = 1e-14

# ---------------------------------------------------------------------------
# Geometry / material (copied from the existing small-strain C3D8I cases)
# ---------------------------------------------------------------------------

E_MODULUS = 1000.0
NU = 0.3
NU_BULK = 0.49

# c3d8i_bend_rect: 8 x 1 x 1 mm beam, 4 C3D8I elements, nodes 1-4 at x=0.
BEND_NODES = {
    1: (0.0, -0.5, -0.5), 2: (0.0, -0.5, 0.5), 3: (0.0, 0.5, -0.5), 4: (0.0, 0.5, 0.5),
    5: (2.0, -0.5, -0.5), 6: (2.0, -0.5, 0.5), 7: (2.0, 0.5, -0.5), 8: (2.0, 0.5, 0.5),
    9: (4.0, -0.5, -0.5), 10: (4.0, -0.5, 0.5), 11: (4.0, 0.5, -0.5), 12: (4.0, 0.5, 0.5),
    13: (6.0, -0.5, -0.5), 14: (6.0, -0.5, 0.5), 15: (6.0, 0.5, -0.5), 16: (6.0, 0.5, 0.5),
    17: (8.0, -0.5, -0.5), 18: (8.0, -0.5, 0.5), 19: (8.0, 0.5, -0.5), 20: (8.0, 0.5, 0.5),
}
BEND_ELEMS = {
    1: (1, 5, 7, 3, 2, 6, 8, 4),
    2: (5, 9, 11, 7, 6, 10, 12, 8),
    3: (9, 13, 15, 11, 10, 14, 16, 12),
    4: (13, 17, 19, 15, 14, 18, 20, 16),
}
ROOT_NODES = (1, 2, 3, 4)
TIP_NODES = (17, 18, 19, 20)

# c3d8i_bend_taper: same beam with x' = x + 0.5*y*sin(pi*x/8) (non-affine).
TAPER_NODES = dict(BEND_NODES)
TAPER_NODES.update({
    5: (1.823223304703363, -0.5, -0.5), 6: (1.823223304703363, -0.5, 0.5),
    7: (2.176776695296637, 0.5, -0.5), 8: (2.176776695296637, 0.5, 0.5),
    9: (3.75, -0.5, -0.5), 10: (3.75, -0.5, 0.5),
    11: (4.25, 0.5, -0.5), 12: (4.25, 0.5, 0.5),
    13: (5.823223304703363, -0.5, -0.5), 14: (5.823223304703363, -0.5, 0.5),
    15: (6.176776695296637, 0.5, -0.5), 16: (6.176776695296637, 0.5, 0.5),
})

# c3d8i_patch_warped: [0,2]^3 split into 2x2x2 C3D8I, center node 14 warped.
PATCH_NODES = {
    1: (0.0, 0.0, 0.0), 2: (0.0, 0.0, 1.0), 3: (0.0, 0.0, 2.0),
    4: (0.0, 1.0, 0.0), 5: (0.0, 1.0, 1.0), 6: (0.0, 1.0, 2.0),
    7: (0.0, 2.0, 0.0), 8: (0.0, 2.0, 1.0), 9: (0.0, 2.0, 2.0),
    10: (1.0, 0.0, 0.0), 11: (1.0, 0.0, 1.0), 12: (1.0, 0.0, 2.0),
    13: (1.0, 1.0, 0.0), 14: (1.22, 0.83, 1.13), 15: (1.0, 1.0, 2.0),
    16: (1.0, 2.0, 0.0), 17: (1.0, 2.0, 1.0), 18: (1.0, 2.0, 2.0),
    19: (2.0, 0.0, 0.0), 20: (2.0, 0.0, 1.0), 21: (2.0, 0.0, 2.0),
    22: (2.0, 1.0, 0.0), 23: (2.0, 1.0, 1.0), 24: (2.0, 1.0, 2.0),
    25: (2.0, 2.0, 0.0), 26: (2.0, 2.0, 1.0), 27: (2.0, 2.0, 2.0),
}
PATCH_ELEMS = {
    1: (1, 10, 13, 4, 2, 11, 14, 5),
    2: (2, 11, 14, 5, 3, 12, 15, 6),
    3: (4, 13, 16, 7, 5, 14, 17, 8),
    4: (5, 14, 17, 8, 6, 15, 18, 9),
    5: (10, 19, 22, 13, 11, 20, 23, 14),
    6: (11, 20, 23, 14, 12, 21, 24, 15),
    7: (13, 22, 25, 16, 14, 23, 26, 17),
    8: (14, 23, 26, 17, 15, 24, 27, 18),
}
PATCH_FREE_NODE = 14
PATCH_CENTER = (1.0, 1.0, 1.0)

# c3d8i_bulk_mixed: single brick [-1,1]x[-0.5,0.5]x[-0.75,0.75].
BULK_NODES = {
    1: (-1.0, -0.5, -0.75), 2: (-1.0, -0.5, 0.75),
    3: (-1.0, 0.5, -0.75), 4: (-1.0, 0.5, 0.75),
    5: (1.0, -0.5, -0.75), 6: (1.0, -0.5, 0.75),
    7: (1.0, 0.5, -0.75), 8: (1.0, 0.5, 0.75),
}
BULK_ELEMS = {1: (1, 5, 7, 3, 2, 6, 8, 4)}

# Design values (Obsidian 2026-12-08, first batch + follow-up element checks).
BEND_LOAD = -0.225        # N per tip node, total -0.9 N
SMALL_LOAD = -2.25e-05    # N per tip node, total -9e-5 N
BULK_U1 = 0.01            # u1 = BULK_U1 * x * y * z (small-strain case uses 0.002)
PATCH_N_SEG = 40          # equal increments of the 90 degree rotation
PATCH_TOTAL_DEG = 90.0
BULK_N_SEG = 10


def num(v):
    """Shortest round-trip decimal text for a float."""
    return repr(float(v))


# ---------------------------------------------------------------------------
# INP emission
# ---------------------------------------------------------------------------

def emit_model_head(lines, name, desc, nodes, elements, *, element_type='C3D8I',
                    nu=NU):
    lines.append('*Heading')
    lines.append(name)
    lines.append('** %s' % desc)
    lines.append('*Node')
    for nid in sorted(nodes):
        x, y, z = nodes[nid]
        lines.append('%d, %s, %s, %s' % (nid, num(x), num(y), num(z)))
    lines.append('*Element, type=%s' % element_type)
    for eid in sorted(elements):
        lines.append('%d, %s' % (eid, ', '.join(str(c) for c in elements[eid])))
    lines.append('*ELSET, ELSET=SOLID')
    lines.append(', '.join(str(eid) for eid in sorted(elements)))
    lines.append('*Solid Section, elset=SOLID, material=MAT')
    lines.append(',')
    lines.append('*Material, name=MAT')
    lines.append('*Elastic')
    lines.append('%s, %s' % (num(E_MODULUS), num(nu)))


def emit_amplitude(lines, name, points):
    lines.append('*AMPLITUDE, NAME=%s' % name)
    for i in range(0, len(points), 4):
        chunk = points[i:i + 4]
        lines.append(', '.join('%s, %s' % (num(t), num(v)) for t, v in chunk))


def emit_output(lines, strain_var):
    # Abaqus/Standard needs the *ELEMENT OUTPUT / *NODE OUTPUT sub-options;
    # EVOL is requested without a position so it stays element-level, which is
    # what the NovaFEA CSV exporter writes.
    lines.append('*Output, field, frequency=1')
    lines.append('*Node Output')
    lines.append('U, RF')
    lines.append('*Element Output, position=INTEGRATION POINTS')
    lines.append('S, %s' % strain_var)
    lines.append('*Output, field, frequency=1')
    lines.append('*Element Output')
    lines.append('EVOL')
    lines.append('*End Step')


def emit_cantilever_step(lines, *, nlgeom, load, strain_var, step_name='BEND'):
    # Explicit linear ramp for the tip loads: Abaqus/Standard ramps a
    # *CLOAD without AMPLITUDE linearly over a static step, while NovaFEA
    # applies the full value from the first increment.  Declaring the ramp
    # makes both solvers follow the same loading history.
    emit_amplitude(lines, 'BEND_RAMP', [(0.0, 0.0), (1.0, 1.0)])
    lines.append('*Step, name=%s, nlgeom=%s, inc=200'
                 % (step_name, 'YES' if nlgeom else 'NO'))
    lines.append('*Static')
    lines.append('0.025, 1., 1.e-8, 0.025')
    lines.append('*Boundary')
    for nid in ROOT_NODES:
        lines.append('%d, 1, 3' % nid)
    lines.append('*Cload, amplitude=BEND_RAMP')
    for nid in TIP_NODES:
        lines.append('%d, 2, %s' % (nid, num(load)))
    emit_output(lines, strain_var)


def rot_z(deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def rot_z_motion(X, deg, center=PATCH_CENTER):
    """u = c + Rz(deg) (X - c) - X."""
    R = rot_z(deg)
    d = (X[0] - center[0], X[1] - center[1], X[2] - center[2])
    r = tuple(sum(R[i][j] * d[j] for j in range(3)) for i in range(3))
    return (center[0] + r[0] - X[0],
            center[1] + r[1] - X[1],
            center[2] + r[2] - X[2])


def emit_patch_rotation(lines, nodes, *, free_node, n_seg, total_deg):
    """Per-node-per-DOF amplitude tables (model level) + step boundaries."""
    times = [k / n_seg for k in range(n_seg + 1)]
    boundary_lines = []
    zero_lines = []
    for nid in sorted(nodes):
        if nid == free_node:
            continue
        X = nodes[nid]
        for dof in (1, 2, 3):
            vals = [rot_z_motion(X, total_deg * t)[dof - 1] for t in times]
            if max(abs(v) for v in vals) <= ZERO_TOL:
                zero_lines.append('%d, %d, %d, 0.0' % (nid, dof, dof))
                continue
            amp_name = 'AMP-rot-n%dd%d' % (nid, dof)
            emit_amplitude(lines, amp_name, list(zip(times, vals)))
            boundary_lines.append('*BOUNDARY, AMPLITUDE=%s' % amp_name)
            boundary_lines.append('%d, %d, %d, 1.0' % (nid, dof, dof))
    lines.append('*Step, name=ROT, nlgeom=YES, inc=%d' % n_seg)
    lines.append('*Static, DIRECT')
    lines.append('%s, 1.0' % num(1.0 / n_seg))
    lines.extend(boundary_lines)
    if zero_lines:
        lines.append('*BOUNDARY')
        lines.extend(zero_lines)
    emit_output(lines, 'LE')


def emit_bulk_step(lines, nodes, *, u1_scale, n_seg):
    lines.append('*Step, name=BULK, nlgeom=YES, inc=%d' % n_seg)
    lines.append('*Static, DIRECT')
    lines.append('%s, 1.0' % num(1.0 / n_seg))
    lines.append('*Boundary')
    for nid in sorted(nodes):
        x, y, z = nodes[nid]
        lines.append('%d, 1, 1, %s' % (nid, num(u1_scale * x * y * z)))
        lines.append('%d, 2, 2, 0' % nid)
        lines.append('%d, 3, 3, 0' % nid)
    emit_output(lines, 'LE')


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

CASES = []  # (case_id, description, inp_text)


def add_cantilever(case_id, desc, nodes, *, nlgeom, load, element_type='C3D8I'):
    lines = []
    emit_model_head(lines, case_id, desc, nodes, BEND_ELEMS,
                    element_type=element_type)
    emit_cantilever_step(lines, nlgeom=nlgeom, load=load,
                         strain_var='LE' if nlgeom else 'E')
    CASES.append((case_id, '\n'.join(lines) + '\n'))


def add_patch_rotation(case_id, desc):
    lines = []
    emit_model_head(lines, case_id, desc, PATCH_NODES, PATCH_ELEMS)
    emit_patch_rotation(lines, PATCH_NODES, free_node=PATCH_FREE_NODE,
                        n_seg=PATCH_N_SEG, total_deg=PATCH_TOTAL_DEG)
    CASES.append((case_id, '\n'.join(lines) + '\n'))


def add_bulk(case_id, desc):
    lines = []
    emit_model_head(lines, case_id, desc, BULK_NODES, BULK_ELEMS, nu=NU_BULK)
    emit_bulk_step(lines, BULK_NODES, u1_scale=BULK_U1, n_seg=BULK_N_SEG)
    CASES.append((case_id, '\n'.join(lines) + '\n'))


def build_cases():
    add_cantilever(
        'c3d8i_nlgeom_bend',
        'C3D8I NLGEOM cantilever, tip load %g N per node' % BEND_LOAD,
        BEND_NODES, nlgeom=True, load=BEND_LOAD)
    add_cantilever(
        'c3d8i_nlgeom_bend_linear',
        'C3D8I NLGEOM=NO control of the large-displacement cantilever',
        BEND_NODES, nlgeom=False, load=BEND_LOAD)
    add_cantilever(
        'c3d8i_nlgeom_bend_c3d8',
        'C3D8 NLGEOM=YES control of the large-displacement cantilever',
        BEND_NODES, nlgeom=True, load=BEND_LOAD, element_type='C3D8')
    add_cantilever(
        'c3d8i_nlgeom_small_load',
        'C3D8I NLGEOM cantilever, tip load %g N per node' % SMALL_LOAD,
        BEND_NODES, nlgeom=True, load=SMALL_LOAD)
    add_cantilever(
        'c3d8i_nlgeom_small_load_linear',
        'C3D8I NLGEOM=NO small-load limit of the same cantilever',
        BEND_NODES, nlgeom=False, load=SMALL_LOAD)
    add_patch_rotation(
        'c3d8i_nlgeom_patch_rot',
        'C3D8I warped patch, 90 deg rigid rotation about z through (1,1,1), '
        '%d increments' % PATCH_N_SEG)
    add_bulk(
        'c3d8i_nlgeom_bulk',
        'C3D8I bulk-enhanced brick, u1=%g*x*y*z, NLGEOM=YES' % BULK_U1)
    add_cantilever(
        'c3d8i_nlgeom_bend_taper',
        'C3D8I NLGEOM cantilever on the non-affine taper mesh',
        TAPER_NODES, nlgeom=True, load=BEND_LOAD)


def write_case(case_id, inp_text):
    case_dir = SUITE_DIR / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / ('%s.inp' % case_id)).write_text(inp_text, encoding='utf-8',
                                                 newline='\n')
    rel = 'implicit/element/c3d8i/%s' % case_id
    nova = ('# NovaFEA preprocessing pipeline: Abaqus inp -> NovaFEA jsonc\n'
            'import %s/%s.inp\n'
            'info\n'
            'save %s/%s.jsonc\n') % (rel, case_id, rel, case_id)
    (case_dir / 'import_export.nova').write_text(nova, encoding='utf-8',
                                                 newline='\n')


def main():
    build_cases()
    for case_id, inp_text in CASES:
        write_case(case_id, inp_text)
        print('wrote %s' % (SUITE_DIR / case_id))


if __name__ == '__main__':
    main()
