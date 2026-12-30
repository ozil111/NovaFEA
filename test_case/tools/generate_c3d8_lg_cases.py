#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the C3D8 large-deformation (NLGEOM) validation suite LG00-LG12.

Design source: Obsidian/novafea20261103_开发c3d8单元.md (线弹性材料大变形).
TDD red phase: cases are registered with fixed acceptance tolerances; the
current single-integration-point NLGEOM kernel is expected to fail them
(row-count mismatch: 13 vs 97 rows for one C3D8, plus numerical errors).
Do not loosen tolerances to turn cases green.

Conventions (design doc "范围与统一约定"):
  - mm-N-MPa, E=210000, nu=0.3; unit cube [0,1]^3, rotation center (0.5,0.5,0.5).
  - Rotation paths are encoded as per-node-per-DOF tabular *AMPLITUDE curves
    with breakpoints exactly at increment boundaries (design rule 1: no single
    linear ramp to the rotated end configuration).  Both solvers share the same
    table; *STATIC, DIRECT gives identical fixed increments.
  - Multi-phase histories (LG02/LG06/LG07/LG11) use a single *STEP with a
    piecewise path table, because NovaFEA supports one analysis step per deck.
  - BC magnitude 1.0 with raw-value amplitude tables (avoids zero-division for
    the 360-degree case whose endpoint displacements vanish).
  - Primary reference: Abaqus/Standard C3D8, same mesh/material/loading.

Outputs (all under test_case/):
  implicit/element/c3d8_lg/<case>/<case>.inp
  implicit/element/c3d8_lg/<case>/import_export.nova
  implicit/element/c3d8_lg/validation_cases.json
"""

import json
import math
from pathlib import Path

E_MODULUS = 210000.0
NU = 0.3
CASES = []  # (case_id, description, tags, dict(meta)) in registration order

HERE = Path(__file__).resolve().parent          # test_case/tools
TEST_CASE_DIR = HERE.parent                     # test_case/
SUITE_DIR = TEST_CASE_DIR / 'implicit' / 'element' / 'c3d8_lg'


# ----------------------------------------------------------------------------
# Math helpers
# ----------------------------------------------------------------------------

def rot(axis, deg):
    """Rodrigues rotation matrix for axis (3-tuple) and angle in degrees."""
    n = math.sqrt(sum(c * c for c in axis))
    x, y, z = (c / n for c in axis)
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    C = 1.0 - c
    return (
        (c + x * x * C, x * y * C - z * s, x * z * C + y * s),
        (y * x * C + z * s, c + y * y * C, y * z * C - x * s),
        (z * x * C - y * s, z * y * C + x * s, c + z * z * C),
    )


def mat_vec(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) for i in range(3))


def rot_motion(axis, theta_fn, center=(0.5, 0.5, 0.5)):
    """motion(t, X) -> (ux,uy,uz) for x(t) = center + R(theta(t)) (X - center)."""
    def motion(t, X):
        R = rot(axis, theta_fn(t))
        d = (X[0] - center[0], X[1] - center[1], X[2] - center[2])
        r = mat_vec(R, d)
        return (center[0] + r[0] - X[0],
                center[1] + r[1] - X[1],
                center[2] + r[2] - X[2])
    return motion


def pre_rot_motion(axis, theta_fn, stretch_axis, stretch, split, center=(0.5, 0.5, 0.5)):
    """Stretch F(t)=diag(..,1+stretch*a(t),..) up to t=split, then rotate the
    frozen stretched configuration: x(t) = c + R(theta(t)) (F0 X - c)."""
    def motion(t, X):
        if t <= split + 1e-12:
            lam = 1.0 + stretch * (t / split)
            Y = [X[0], X[1], X[2]]
            Y[stretch_axis] *= lam
            return (Y[0] - X[0], Y[1] - X[1], Y[2] - X[2])
        Y = [X[0], X[1], X[2]]
        Y[stretch_axis] *= (1.0 + stretch)
        R = rot(axis, theta_fn(t))
        d = (Y[0] - center[0], Y[1] - center[1], Y[2] - center[2])
        r = mat_vec(R, d)
        return (center[0] + r[0] - X[0],
                center[1] + r[1] - X[1],
                center[2] + r[2] - X[2])
    return motion


def fmt(v):
    return '%.17g' % v


# ----------------------------------------------------------------------------
# INP emission
# ----------------------------------------------------------------------------

CUBE_NODES = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (1.0, 1.0, 0.0), 4: (0.0, 1.0, 0.0),
              5: (0.0, 0.0, 1.0), 6: (1.0, 0.0, 1.0), 7: (1.0, 1.0, 1.0), 8: (0.0, 1.0, 1.0)}
CUBE_ELEM = {1: (1, 2, 3, 4, 5, 6, 7, 8)}


def skewed_cube():
    nodes = {n: (x + 0.3 * y, y, z) for n, (x, y, z) in CUBE_NODES.items()}
    return nodes, dict(CUBE_ELEM)


def warped_cube():
    nodes = dict(CUBE_NODES)
    nodes[8] = (0.25, 0.75, 0.9)
    return nodes, dict(CUBE_ELEM)


def emit_model_head(lines, name, desc, nodes, elements, nsets=None):
    lines.append('*HEADING')
    lines.append('element c3d8_lg suite: %s' % name)
    lines.append('** %s' % desc)
    lines.append('*NODE')
    for nid in sorted(nodes):
        x, y, z = nodes[nid]
        lines.append('%d,%s,%s,%s' % (nid, fmt(x), fmt(y), fmt(z)))
    lines.append('*ELEMENT, TYPE=C3D8')
    for eid in sorted(elements):
        conn = elements[eid]
        lines.append('%d,%s' % (eid, ','.join(str(c) for c in conn)))
    lines.append('*ELSET, ELSET=EALL')
    for eid in sorted(elements):
        lines.append(str(eid))
    if nsets:
        for set_name, members in nsets.items():
            lines.append('*NSET, NSET=%s' % set_name)
            for i in range(0, len(members), 16):
                lines.append(','.join(str(m) for m in members[i:i + 16]))
    lines.append('*MATERIAL, NAME=MAT-1')
    lines.append('*ELASTIC, TYPE = ISOTROPIC')
    lines.append('%s,%s' % (fmt(E_MODULUS), fmt(NU)))
    lines.append('*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1')
    lines.append(',')


def emit_amplitude(lines, name, points):
    lines.append('*AMPLITUDE, NAME=%s' % name)
    for i in range(0, len(points), 4):
        chunk = points[i:i + 4]
        lines.append(','.join('%s,%s' % (fmt(t), fmt(v)) for t, v in chunk))


ZERO_TOL = 1e-14


def emit_table_boundaries(lines, nodes, motion, n_seg, label):
    """Per-node-per-DOF amplitude tables (raw displacement values, BC
    magnitude 1.0) plus one plain zero block for identically-zero DOFs."""
    times = [k / n_seg for k in range(n_seg + 1)]
    zero_lines = []
    for nid in sorted(nodes):
        X = nodes[nid]
        for dof in (1, 2, 3):
            vals = [motion(t, X)[dof - 1] for t in times]
            if max(abs(v) for v in vals) <= ZERO_TOL:
                zero_lines.append('%d,%d,%d,0.0' % (nid, dof, dof))
                continue
            amp_name = 'AMP-%s-n%dd%d' % (label, nid, dof)
            emit_amplitude(lines, amp_name, list(zip(times, vals)))
            lines.append('*BOUNDARY, AMPLITUDE=%s' % amp_name)
            lines.append('%d,%d,%d,1.0' % (nid, dof, dof))
    if zero_lines:
        lines.append('*BOUNDARY')
        lines.extend(zero_lines)


def emit_const_boundaries(lines, entries):
    """entries: list of (target, dof, value); one *BOUNDARY block."""
    if not entries:
        return
    lines.append('*BOUNDARY')
    for target, dof, value in entries:
        lines.append('%s,%d,%d,%s' % (target, dof, dof, fmt(value)))


def emit_step(lines, name, nlgeom, static_direct, dt, boundary_emitter,
              dsload_face=None, output_vars='S,LE,EVOL'):
    step_params = 'NAME = Step-1, NLGEOM = %s' % ('YES' if nlgeom else 'NO')
    if static_direct:
        # Abaqus *STEP defaults to at most 100 increments; DIRECT paths with
        # more fixed increments are silently truncated at increment 100
        # (observed with R2019x: lg01_rotz360 stopped at theta~=100 deg).
        n_inc = int(round(1.0 / dt))
        step_params += ', INC = %d' % max(n_inc, 1)
    lines.append('*STEP, %s' % step_params)
    if static_direct:
        lines.append('*STATIC, DIRECT')
        lines.append('%s,1.0' % fmt(dt))
    else:
        lines.append('*STATIC')
        lines.append('1.0,1.0')
    boundary_emitter(lines)
    if dsload_face:
        lines.append('*DSLOAD')
        lines.append('LOADSURF,P,10')
    # Abaqus/Standard output requests go through *ELEMENT OUTPUT / *NODE
    # OUTPUT sub-options; a bare variable list after *OUTPUT, FIELD is
    # ignored ("DATACARDS ON THIS OPTION WILL BE IGNORED") and no frames
    # reach the ODB (observed with R2019x).
    lines.append('*OUTPUT, FIELD')
    lines.append('*ELEMENT OUTPUT')
    lines.append(output_vars)
    lines.append('*NODE OUTPUT')
    lines.append('U,RF')
    lines.append('*RESTART, WRITE, FREQUENCY = 0')
    lines.append('*END STEP')


def build_inp(name, desc, nodes, elements, nsets, boundary_emitter, *,
              nlgeom=True, static_direct=True, dt=0.1, dsload_face=None,
              output_vars='S,LE,EVOL'):
    lines = []
    emit_model_head(lines, name, desc, nodes, elements, nsets)
    if dsload_face:
        lines.append('*ELSET, ELSET=LOAD_E')
        for eid in sorted(elements):
            lines.append(str(eid))
        lines.append('*SURFACE, NAME=LOADSURF, TYPE=ELEMENT')
        lines.append('LOAD_E,%s' % dsload_face)
    emit_step(lines, name, nlgeom, static_direct, dt, boundary_emitter,
              dsload_face=dsload_face, output_vars=output_vars)
    return '\n'.join(lines) + '\n'


# ----------------------------------------------------------------------------
# Case registration
# ----------------------------------------------------------------------------

YES_FIELDS = 'S,LE,EVOL'
NO_FIELDS = 'S,E,EVOL'
YES_OUTVARS = 'S,LE,EVOL'
NO_OUTVARS = 'S,E'
YES_CHANNELS = {"S": {"atol": 0.01}, "LE": {"atol": 1e-08}, "EVOL": {"atol": 1e-08}}
# NO 对照同样带 EVOL: CsvExporter 自 efac5cb 起对所有实体单元无条件输出
# EVOL 行 (NovaFEA 97 行), 提取侧不带 EVOL 时基线只有 96 行, 行数比较
# 必红 (2026-11-13 实测, 属用例侧行数不对称, 非求解器问题)
NO_CHANNELS = {"S": {"atol": 0.01}, "E": {"atol": 1e-10}, "EVOL": {"atol": 1e-08}}

BASE_TAGS = ['c3d8', 'element', 'implicit', 'nonlinear-static', 'nlgeom',
             'c3d8_lg', 'validation']


def register(case_id, desc, extra_tags, inp_text, *, nlgeom=True,
             element_fields=YES_FIELDS, output_vars=YES_OUTVARS,
             channels=YES_CHANNELS, solve_rc=0, with_abaqus=True,
             big_model=False):
    rel = 'implicit/element/c3d8_lg/%s' % case_id
    tags = BASE_TAGS + extra_tags
    if not nlgeom:
        tags = [t for t in tags if t != 'nlgeom' and t != 'nonlinear-static']
        tags = tags + ['linear-static']
    steps = []
    outputs = ['%s/%s.jsonc' % (rel, case_id)]
    if with_abaqus:
        steps.append({
            "command": "{python}",
            "args": ["tools/run_abaqus_benchmark.py", "%s/%s.inp" % (rel, case_id),
                     "--extractor-dir", "{extractor_dir}",
                     "--element-fields", "{element_fields}"],
            "timeout": 1800 if big_model else 900,
            "expected": {"return_code": 0, "output_contains": ["运行完成"]},
        })
    steps.append({
        "command": "{solver}",
        "args": ["-s", "%s/import_export.nova" % rel],
        "timeout": 300,
        "expected": {"return_code": 0, "output_contains": ["Application finished successfully"]},
    })
    solve_step = {
        "command": "{solver}",
        "args": ["-i", "%s/%s.jsonc" % (rel, case_id),
                 "--output", "%s/%s.vtk" % (rel, case_id)],
        "timeout": 3600 if big_model else 900,
        "expected": {"return_code": solve_rc},
    }
    if solve_rc == 0:
        solve_step["args"] += ["--output-csv", rel + '/' + case_id]
        outputs += ['%s/%s.vtk' % (rel, case_id),
                    '%s/%s_disp.csv' % (rel, case_id),
                    '%s/%s_elements.csv' % (rel, case_id)]
    steps.append(solve_step)

    compare_files = []
    if solve_rc == 0:
        compare_files.append({
            "baseline": "./%s/%s_abaqus_disp.csv" % (rel, case_id),
            "actual": "./%s/%s_disp.csv" % (rel, case_id),
            "type": "csv", "rtol": 0.02, "atol": 1e-08,
        })
        compare_files.append({
            "baseline": "./%s/%s_abaqus_elements.csv" % (rel, case_id),
            "actual": "./%s/%s_elements.csv" % (rel, case_id),
            "type": "element_fields", "rtol": 0.02, "atol": 0.01,
            "channels": channels,
        })

    CASES.append({
        "name": "element_c3d8_lg_%s" % case_id,
        "description": desc,
        "tags": tags,
        "variables": {
            "python": "python",
            "solver": "../bin/Release/NovaFEA_app",
            "element_fields": element_fields,
        },
        "execution": {"outputs": outputs, "steps": steps},
        "expected": {"compare_files": compare_files},
        "_inp_text": inp_text,
    })


def write_case(case_id, inp_text):
    case_dir = SUITE_DIR / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / ('%s.inp' % case_id)).write_text(inp_text, encoding='utf-8', newline='\n')
    nova = ('# NovaFEA preprocessing pipeline: Abaqus inp -> NovaFEA jsonc\n'
            'import implicit/element/c3d8_lg/%s/%s.inp\n'
            'info\n'
            'save implicit/element/c3d8_lg/%s/%s.jsonc\n') % (case_id, case_id, case_id, case_id)
    (case_dir / 'import_export.nova').write_text(nova, encoding='utf-8', newline='\n')


# ----------------------------------------------------------------------------
# Geometry / BC helpers for the unit cube
# ----------------------------------------------------------------------------

CUBE_NSETS = {
    'NALL': [1, 2, 3, 4, 5, 6, 7, 8],
    'NX0': [1, 4, 5, 8], 'NX1': [2, 3, 6, 7],
    'NY0': [1, 2, 5, 6], 'NY1': [3, 4, 7, 8],
    'NZ0': [1, 2, 3, 4], 'NZ1': [5, 6, 7, 8],
}


def const_emitter(entries):
    def emit(lines):
        emit_const_boundaries(lines, entries)
    return emit


def table_emitter(nodes, motion, n_seg, label):
    def emit(lines):
        emit_table_boundaries(lines, nodes, motion, n_seg, label)
    return emit


def cube_uniform_bc(delta):
    """F = diag(1+delta,1,1): prescribed u1 = delta*X1, u2 = u3 = 0."""
    return const_emitter([
        ('NX0', 1, 0.0), ('NX1', 1, delta),
        ('NALL', 2, 0.0), ('NALL', 3, 0.0),
    ])


# ----------------------------------------------------------------------------
# LG00 - nonlinear dispatch and small-deformation limit
# ----------------------------------------------------------------------------

def add_lg00():
    for delta, dname in ((1e-3, 'd1e3'), (1e-4, 'd1e4'), (1e-5, 'd1e5')):
        cid = 'lg00_yes_%s' % dname
        register(
            cid,
            'LG00 非线性分派 %s：单位立方体 TYPE=C3D8 全节点规定 F=diag(1+δ,1,1)，NLGEOM=YES。'
            '验收 8 积分点 S/LE（LE11=ln(1+δ)）与 EVOL=1+δ，对照 Abaqus C3D8 同模型。' % dname,
            ['lg00', 'single-element', 'displacement-controlled'],
            build_inp(cid, 'LG00 YES delta=%s' % dname, CUBE_NODES, CUBE_ELEM,
                      CUBE_NSETS, cube_uniform_bc(delta), nlgeom=True, dt=0.1),
            element_fields=YES_FIELDS, output_vars=YES_OUTVARS, channels=YES_CHANNELS)
        cid = 'lg00_no_%s' % dname
        register(
            cid,
            'LG00 线性极限对照 %s：同一模型 NLGEOM=NO；S/E 与 Abaqus 对齐，作为 δ 序列的线性参考，'
            '与 YES 版本共同检验归一化非线性/线性应力差随 δ 缩小（预期绿灯对照，隔离 YES 分派差异）。' % dname,
            ['lg00', 'single-element', 'displacement-controlled'],
            build_inp(cid, 'LG00 NO delta=%s' % dname, CUBE_NODES, CUBE_ELEM,
                      CUBE_NSETS, cube_uniform_bc(delta), nlgeom=False, static_direct=False),
            element_fields=NO_FIELDS, output_vars=NO_OUTVARS, channels=NO_CHANNELS)


# ----------------------------------------------------------------------------
# LG01 - finite rigid-body motion
# ----------------------------------------------------------------------------

def add_lg01():
    cid = 'lg01_trans'
    register(
        cid,
        'LG01 有限刚体运动 平移：全节点规定 u=(2,-3,4)（线性 ramp，NLGEOM=YES）。'
        '验收末帧 LE≈0、S≈0、EVOL=1，对照 Abaqus；中间帧 f_int≈0 断言依赖诊断输出，首轮保留缺口记录。',
        ['lg01', 'single-element', 'displacement-controlled', 'large-rotation'],
        build_inp(cid, 'LG01 rigid translation', CUBE_NODES, CUBE_ELEM,
                  CUBE_NSETS, const_emitter([('NALL', 1, 2.0), ('NALL', 2, -3.0), ('NALL', 3, 4.0)]),
                  dt=0.1))
    for axis, tag, n_seg, total_deg in (
            ((1.0, 0.0, 0.0), 'rotx90', 90, 90.0),
            ((0.0, 1.0, 0.0), 'roty90', 90, 90.0),
            ((0.0, 0.0, 1.0), 'rotz90', 90, 90.0),
            ((1.0, 2.0, 3.0), 'skew120', 120, 120.0),
            ((0.0, 0.0, 1.0), 'rotz360', 360, 360.0)):
        cid = 'lg01_%s' % tag
        motion = rot_motion(axis, lambda t, td=total_deg: td * t)
        register(
            cid,
            'LG01 有限刚体运动 %s：8 节点按 u(t)=c+R(θ(t))(X-c)-X 规定，θ=%g°，转角步长 1°，'
            '表格断点即增量边界（*STATIC, DIRECT）；两套求解器共用同一幅值表。'
            '验收各关键帧 LE≈0、S≈0、EVOL=1；360° 案例中间帧必须非零且通过，防"终点回零"假通过。'
            '中间帧断言依赖多帧提取，首轮保留缺口记录。' % (tag, total_deg),
            ['lg01', 'single-element', 'displacement-controlled', 'large-rotation'],
            build_inp(cid, 'LG01 finite rotation %s' % tag, CUBE_NODES, CUBE_ELEM,
                      CUBE_NSETS, table_emitter(CUBE_NODES, motion, n_seg, tag),
                      dt=1.0 / n_seg))


# ----------------------------------------------------------------------------
# LG02 - finite rotation of a pre-stressed element
# ----------------------------------------------------------------------------

def add_lg02():
    for tag, axis, theta_fn in (
            ('pre_rotz90', (0.0, 0.0, 1.0), lambda t: 180.0 * (t - 0.5)),
            ('pre_skew120', (1.0, 2.0, 3.0), lambda t: 240.0 * (t - 0.5))):
        cid = 'lg02_%s' % tag
        motion = pre_rot_motion(axis, theta_fn, 0, 0.005, 0.5)
        register(
            cid,
            'LG02 带应力有限转动 %s：单步分段路径——t∈[0,0.5] 拉伸 F(t)=diag(1+0.005·2t,1,1)，'
            't∈[0.5,1] 保持伸长旋转 x=c+R(θ(t))(F0X-c)（90°绕z / 120°绕(1,2,3)），增量边界落在'
            '旋转构形上。验收每个 IP 满足 S≈R S0 Rᵀ、LE≈R LE0 Rᵀ（Abaqus 末帧对照；'
            'S0/LE0 中间帧断言依赖多帧提取，首轮保留缺口记录）。' % tag,
            ['lg02', 'single-element', 'displacement-controlled', 'large-rotation',
             'pre-stressed-rotation'],
            build_inp(cid, 'LG02 pre-stressed rotation %s' % tag, CUBE_NODES, CUBE_ELEM,
                      CUBE_NSETS, table_emitter(CUBE_NODES, motion, 180, tag),
                      dt=1.0 / 180))


# ----------------------------------------------------------------------------
# LG03 - uniform finite stretch / volumetric deformation
# ----------------------------------------------------------------------------

def add_lg03():
    specs = (
        ('ex', [('NX0', 1, 0.0), ('NX1', 1, 0.01), ('NALL', 2, 0.0), ('NALL', 3, 0.0)],
         'F=diag(1.01,1,1)'),
        ('ey', [('NALL', 1, 0.0), ('NY0', 2, 0.0), ('NY1', 2, 0.01), ('NALL', 3, 0.0)],
         'F=diag(1,1.01,1)'),
        ('ez', [('NALL', 1, 0.0), ('NALL', 2, 0.0), ('NZ0', 3, 0.0), ('NZ1', 3, 0.01)],
         'F=diag(1,1,1.01)'),
        ('volp', [('NX0', 1, 0.0), ('NX1', 1, 0.003), ('NY0', 2, 0.0), ('NY1', 2, 0.003),
                  ('NZ0', 3, 0.0), ('NZ1', 3, 0.003)], 'F=1.003I'),
        ('volm', [('NX0', 1, 0.0), ('NX1', 1, -0.003), ('NY0', 2, 0.0), ('NY1', 2, -0.003),
                  ('NZ0', 3, 0.0), ('NZ1', 3, -0.003)], 'F=0.997I'),
    )
    for tag, entries, formula in specs:
        cid = 'lg03_%s' % tag
        register(
            cid,
            'LG03 均匀有限变形 %s：全节点规定 %s（线性 ramp）。验收各 IP 场相同、解析 LE 与 '
            'J=detF、EVOL 正确，S 与 Abaqus 对照。' % (tag, formula),
            ['lg03', 'single-element', 'displacement-controlled'],
            build_inp(cid, 'LG03 uniform %s' % tag, CUBE_NODES, CUBE_ELEM,
                      CUBE_NSETS, const_emitter(entries), dt=0.1))


# ----------------------------------------------------------------------------
# LG04 - uniaxial tension/compression with free lateral faces
# ----------------------------------------------------------------------------

def add_lg04(ux=0.01, inc=10, case_id=None, desc_extra='', extra_tags=()):
    tag = case_id or ('lg04_tension' if ux > 0 else 'lg04_compression')
    entries = [('NX0', 1, 0.0), ('NX1', 1, ux), ('NY0', 2, 0.0), ('NZ0', 3, 0.0)]
    group = 'lg04' if case_id is None else 'lg10'
    desc = ('LG04 横向自由单轴%s：x=0 面 ux=0，x=1 面规定 ux=%g，y=0 面 uy=0、z=0 面 uz=0，'
            '其余自由；横向位移由 Newton 求出。验收侧向应力近零、轴向应力/反力/泊松收缩与 Abaqus 一致'
            '（反力与当前截面校核依赖 RF 诊断，首轮保留缺口记录）。%s'
            % ('拉伸' if ux > 0 else '压缩', ux, desc_extra))
    return register(
        tag, desc, [group, 'single-element', 'displacement-controlled'] + list(extra_tags),
        build_inp(tag, 'LG04 uniaxial ux=%g' % ux, CUBE_NODES, CUBE_ELEM,
                  CUBE_NSETS, const_emitter(entries), dt=1.0 / inc))


# ----------------------------------------------------------------------------
# LG05 - simple shear in three planes
# ----------------------------------------------------------------------------

def add_lg05():
    # F = I + gamma e_i (x) e_j ; prescribe u_i = gamma * X_j on all nodes
    specs = (
        ('xy', 1, 'NY', 0.02), ('xz', 1, 'NZ', 0.02), ('yz', 2, 'NZ', 0.02),
        ('xy_alg', 1, 'NY', 0.2),
    )
    for tag, dof, plane, gamma in specs:
        cid = 'lg05_%s' % tag
        zero_set, load_set = plane + '0', plane + '1'
        entries = [(zero_set, dof, 0.0), (load_set, dof, gamma)]
        for d in (1, 2, 3):
            if d != dof:
                entries.append(('NALL', d, 0.0))
        extra = ['algorithm-only'] if tag.endswith('_alg') else []
        register(
            cid,
            'LG05 简单剪切 %s：F=I+γe_i⊗e_j，γ=%g，全节点规定（线性 ramp）。验收解析 J=1、'
            'LE=½log(FFᵀ) 各 IP 相同、全部 S 分量（含有限剪切法向分量）与 Abaqus 对照，'
            '不能只验 S12=Gγ。%s'
            % (tag, gamma, 'γ=0.2 超出小弹性应变范围，仅作算法对照。' if extra else ''),
            ['lg05', 'single-element', 'displacement-controlled'] + extra,
            build_inp(cid, 'LG05 shear %s gamma=%g' % (tag, gamma), CUBE_NODES, CUBE_ELEM,
                      CUBE_NSETS, const_emitter(entries), dt=0.1))


# ----------------------------------------------------------------------------
# LG06 - nonuniform deformation with independent IP history
# ----------------------------------------------------------------------------

def add_lg06():
    alpha = 0.02
    cid = 'lg06_alphayz'
    per_node = []
    for nid in sorted(CUBE_NODES):
        u1 = alpha * CUBE_NODES[nid][1] * CUBE_NODES[nid][2]
        per_node.append((str(nid), 1, u1))
    register(
        cid,
        'LG06 非均匀变形：全节点规定 u1=α·Y·Z（α=%g）、u2=u3=0（线性 ramp）。验收八积分点'
        '剪应变随位置变化、总体积守恒，排除"中心单点计算后复制八份"。' % alpha,
        ['lg06', 'single-element', 'displacement-controlled'],
        build_inp(cid, 'LG06 nonuniform u1=aYZ', CUBE_NODES, CUBE_ELEM,
                  CUBE_NSETS, const_emitter(per_node + [('NALL', 2, 0.0), ('NALL', 3, 0.0)]),
                  dt=0.1))

    cid = 'lg06_alphayz_rot'

    def motion(t, X):
        if t <= 0.5 + 1e-12:
            a = alpha * (t / 0.5)
            return (a * X[1] * X[2], 0.0, 0.0)
        pre = (X[0] + alpha * X[1] * X[2], X[1], X[2])
        R = rot((0.0, 0.0, 1.0), 180.0 * (t - 0.5))
        d = (pre[0] - 0.5, pre[1] - 0.5, pre[2] - 0.5)
        r = mat_vec(R, d)
        return (0.5 + r[0] - X[0], 0.5 + r[1] - X[1], 0.5 + r[2] - X[2])

    register(
        cid,
        'LG06 非均匀变形叠加有限转动：t∈[0,0.5] 施加 u1=α·YZ（α→%g），t∈[0.5,1] 保持变形绕 z '
        '旋转 90°（单步分段幅值表，增量边界落在旋转构形上）。验收逐 IP 重建 F、旋转阶段逐点满足'
        '张量变换，排除八点共用一个状态。' % alpha,
        ['lg06', 'single-element', 'displacement-controlled', 'large-rotation'],
        build_inp(cid, 'LG06 nonuniform + rotation', CUBE_NODES, CUBE_ELEM,
                  CUBE_NSETS, table_emitter(CUBE_NODES, motion, 180, 'aYZrot'),
                  dt=1.0 / 180))


# ----------------------------------------------------------------------------
# LG07 - distorted elements and finite patch
# ----------------------------------------------------------------------------

def lg02_motion_on(nodes):
    motion = pre_rot_motion((0.0, 0.0, 1.0), lambda t: 180.0 * (t - 0.5), 0, 0.005, 0.5)
    return table_emitter(nodes, motion, 180, 'lg07')


def add_lg07():
    cid = 'lg07_skew'
    nodes, elems = skewed_cube()
    register(
        cid,
        'LG07 畸变单元 仿射斜切：斜切立方体（x+=0.3y，detJ≡1）施加 LG02 路径（0.005 伸长后绕 z 转 90°，'
        '分段幅值表）。验收畸变 Jacobian 下应力旋转与 8 IP 独立状态（Abaqus 末帧对照）。',
        ['lg07', 'single-element', 'displacement-controlled', 'large-rotation', 'distorted'],
        build_inp(cid, 'LG07 skewed cube LG02 path', nodes, elems,
                  {'NALL': list(sorted(nodes))}, lg02_motion_on(nodes), dt=1.0 / 180))

    cid = 'lg07_warp'
    nodes, elems = warped_cube()
    register(
        cid,
        'LG07 畸变单元 单节点翘曲：节点 8 内移至 (0.25,0.75,0.9) 的立方体施加 LG02 路径。'
        '验收非常量 Jacobian 下积分点场与应力旋转（Abaqus 末帧对照，各 IP detJ>0）。',
        ['lg07', 'single-element', 'displacement-controlled', 'large-rotation', 'distorted'],
        build_inp(cid, 'LG07 warped cube LG02 path', nodes, elems,
                  {'NALL': list(sorted(nodes))}, lg02_motion_on(nodes), dt=1.0 / 180))

    cid = 'lg07_patch'
    nodes, elems, nsets = patch_geometry()
    boundary_nodes = [n for n in nodes if n != 14]

    def motion(t, X):
        if t <= 0.5 + 1e-12:
            s = t / 0.5
            return (0.005 * s * X[0], -0.002 * s * X[1], 0.0)
        Y = (1.005 * X[0], 0.998 * X[1], X[2])
        R = rot((0.0, 0.0, 1.0), 120.0 * (t - 0.5))
        d = (Y[0] - 0.5, Y[1] - 0.5, Y[2] - 0.5)
        r = mat_vec(R, d)
        return (0.5 + r[0] - X[0], 0.5 + r[1] - X[1], 0.5 + r[2] - X[2])

    def emit(lines):
        emit_table_boundaries(lines, {n: nodes[n] for n in boundary_nodes},
                              motion, 180, 'patch')

    register(
        cid,
        'LG07 有限变形 patch：2×2×2 网格（8 个 C3D8），中心节点扰动 (0.1,-0.08,0.06) 且始终自由；'
        '仅外边界施加 F(t) 历史（t∈[0,0.5] diag(1.005,0.998,1) ramp，t∈[0.5,1] 绕 z 转 60°），'
        '分段幅值表、增量边界落在旋转构形上。验收自由中心节点恢复仿射位移、所有单元 S/LE 一致、'
        '自由残差合格（平衡断言依赖诊断输出，首轮保留缺口记录）。',
        ['lg07', 'multi-element', 'displacement-controlled', 'large-rotation', 'patch'],
        build_inp(cid, 'LG07 finite patch', nodes, elems, nsets, emit, dt=1.0 / 180))


def patch_geometry():
    """2x2x2 grid over [0,1]^3, center node 14 perturbed by (0.1,-0.08,0.06)."""
    def nid(i, j, k):
        return 1 + i + 3 * j + 9 * k
    nodes = {}
    for k in range(3):
        for j in range(3):
            for i in range(3):
                nodes[nid(i, j, k)] = (0.5 * i, 0.5 * j, 0.5 * k)
    x, y, z = nodes[14]
    nodes[14] = (x + 0.1, y - 0.08, z + 0.06)
    elems = {}
    eid = 1
    for k in range(2):
        for j in range(2):
            for i in range(2):
                elems[eid] = (nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k),
                              nid(i, j + 1, k), nid(i, j, k + 1), nid(i + 1, j, k + 1),
                              nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1))
                eid += 1
    nsets = {'NALL': sorted(nodes)}
    return nodes, elems, nsets


# ----------------------------------------------------------------------------
# LG08 - follower surface pressure
# ----------------------------------------------------------------------------

def add_lg08():
    for face in (1, 2, 3, 4, 5, 6):
        cid = 'lg08_s%d' % face
        register(
            cid,
            'LG08 随动面压力 S%d：单位立方体全位移规定 LG02 路径（0.005 伸长后绕 z 转 90°），'
            'S%d 面经 *DSLOAD 施加 p=10 MPa（NLGEOM 跟随载荷，随当前面积/法向旋转）。'
            '与无压力的 lg02_pre_rotz90 构成反力差对照；压力积分力/力矩与 ΔRF 断言依赖 RF 诊断输出，'
            '首轮保留缺口记录。' % (face, face),
            ['lg08', 'single-element', 'displacement-controlled', 'large-rotation', 'pressure'],
            build_inp(cid, 'LG08 follower pressure S%d' % face, CUBE_NODES, CUBE_ELEM,
                      CUBE_NSETS, lg02_motion_on(CUBE_NODES), dt=1.0 / 180,
                      dsload_face='S%d' % face))
    cid = 'lg08_warp'
    nodes, elems = warped_cube()
    register(
        cid,
        'LG08 翘曲受载面：节点 8 内移至 (0.25,0.75,0.9) 的立方体施加 LG02 路径，S2 面经 *DSLOAD '
        '施加 p=10 MPa（翘曲面上随动压力，直接积分 -p(x_,ξ×x_,η) 为力/力矩参考；Abaqus 对照）。',
        ['lg08', 'single-element', 'displacement-controlled', 'large-rotation',
         'pressure', 'distorted'],
        build_inp(cid, 'LG08 follower pressure warped face', nodes, elems,
                  {'NALL': list(sorted(nodes))}, lg02_motion_on(nodes), dt=1.0 / 180,
                  dsload_face='S2'))


# ----------------------------------------------------------------------------
# LG09 - large-deflection cantilever
# ----------------------------------------------------------------------------

def cantilever_geometry(nx, ny, nz, length=200.0, width=2.0, height=2.0):
    def nid(i, j, k):
        return 1 + i + (nx + 1) * (j + (ny + 1) * k)
    dx, dy, dz = length / nx, width / ny, height / nz
    nodes = {}
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                nodes[nid(i, j, k)] = (dx * i, dy * j, dz * k)
    elems = {}
    eid = 1
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                elems[eid] = (nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k),
                              nid(i, j + 1, k), nid(i, j, k + 1), nid(i + 1, j, k + 1),
                              nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1))
                eid += 1
    fixroot = [nid(0, j, k) for k in range(nz + 1) for j in range(ny + 1)]
    tipc = [nid(nx, j, k) for k in (0, nz) for j in (0, ny)]
    nsets = {'FIXROOT': fixroot, 'TIPC': tipc, 'NALL': sorted(nodes)}
    return nodes, elems, nsets


def add_lg09(nx, ny, nz, case_id, inc=20, group='lg09', desc_extra='', big=True):
    nodes, elems, nsets = cantilever_geometry(nx, ny, nz)
    desc = ('LG09 大挠度悬臂梁 %dx%dx%d（L=200，截面 2×2）：根部全固定，右端四角规定 uy=80、'
            '其余自由（uy/L=0.4），%d 个 DIRECT 固定增量。同网格对照 Abaqus C3D8 的自由 ux、'
            'S/LE 与加载曲线（多帧加载曲线依赖诊断输出，首轮保留缺口记录）；全积分弯曲锁死与'
            '网格收敛性在套件级分析（lg09_mesh50/100/200 与 lg10 增量序列）。%s'
            % (nx, ny, nz, inc, desc_extra))
    emitter = const_emitter([('FIXROOT', 1, 0.0), ('FIXROOT', 2, 0.0), ('FIXROOT', 3, 0.0),
                             ('TIPC', 2, 80.0)])
    register(
        case_id, desc,
        [group, 'multi-element', 'displacement-controlled', 'cantilever'],
        build_inp(case_id, 'LG09 cantilever %dx%dx%d' % (nx, ny, nz), nodes, elems,
                  nsets, emitter, dt=1.0 / inc),
        big_model=big)


# ----------------------------------------------------------------------------
# LG10 - tangent and increment convergence
# ----------------------------------------------------------------------------

def add_lg10():
    for inc in (20, 40, 80):
        cid = 'lg10_lg04_inc%d' % inc
        add_lg04(inc=inc, case_id=cid,
                 desc_extra='LG10 增量收敛序列成员（%d 个固定增量）。' % inc,
                 extra_tags=('increment-refinement',))
        # fix group tag: register() was called inside add_lg04 with group lg10
    for inc in (40, 80):
        add_lg09(50, 2, 2, 'lg10_lg09_inc%d' % inc, inc=inc, group='lg10',
                 desc_extra='LG10 增量收敛序列成员（%d 个固定增量，lg09_mesh50 的细化版本）。' % inc)


# ----------------------------------------------------------------------------
# LG11 - commit/rollback and reverse path
# ----------------------------------------------------------------------------

def add_lg11():
    cid = 'lg11_reverse'

    def motion(t, X):
        if t <= 0.25 + 1e-12:
            lam = 1.0 + 0.005 * (t / 0.25)
            return ((lam - 1.0) * X[0], 0.0, 0.0)
        if t > 0.75 + 1e-12:
            lam = 1.005 - 0.005 * ((t - 0.75) / 0.25)
            return ((lam - 1.0) * X[0], 0.0, 0.0)
        if t <= 0.5 + 1e-12:
            theta = 360.0 * (t - 0.25)      # 0 -> 90 deg
        else:
            theta = 360.0 * (0.75 - t)      # 90 -> 0 deg
        Y = (1.005 * X[0], X[1], X[2])
        R = rot((0.0, 0.0, 1.0), theta)
        d = (Y[0] - 0.5, Y[1] - 0.5, Y[2] - 0.5)
        r = mat_vec(R, d)
        return (0.5 + r[0] - X[0], 0.5 + r[1] - X[1], 0.5 + r[2] - X[2])

    register(
        cid,
        'LG11 反向路径：单步四段——[0,0.25] 预伸长 F0=diag(1.005,1,1)，[0.25,0.5] 绕 z 转 90°，'
        '[0.5,0.75] 反转回 θ=0，[0.75,1] 卸载回 F=I（分段幅值表，增量边界落在各段端点）。'
        '验收严格反向加载的应力/应变残余随增量细化下降、路径闭合性；trial 污染 committed state 与'
        'cutback 一致性断言依赖诊断输出，首轮保留缺口记录。',
        ['lg11', 'single-element', 'displacement-controlled', 'large-rotation',
         'reverse-path'],
        build_inp(cid, 'LG11 reverse path', CUBE_NODES, CUBE_ELEM,
                  CUBE_NSETS, table_emitter(CUBE_NODES, motion, 180, 'rev'),
                  dt=1.0 / 180))


# ----------------------------------------------------------------------------
# LG12 - current-config degeneration / inversion (behaviour cases, no Abaqus)
# ----------------------------------------------------------------------------

def add_lg12():
    cid = 'lg12_flip'
    register(
        cid,
        'LG12 当前构形退化：全节点规定 F=diag(λ(t),1,1)，λ(t)=1-1.1t（20 个固定增量，跨过 λ=0 '
        '走向负值）。求解器必须拒绝非法 trial、触发 cutback，无可行增量时显式失败（返回码 1）并报告'
        '单元号，不允许成功退出、输出 NaN 或提交负体积状态。',
        ['lg12', 'single-element', 'displacement-controlled', 'failure-behavior'],
        build_inp(cid, 'LG12 lambda -> 0 -> negative', CUBE_NODES, CUBE_ELEM,
                  CUBE_NSETS, cube_uniform_bc(-1.1), dt=0.05),
        solve_rc=1, with_abaqus=False)
    cid = 'lg12_warp_flip'
    entries = []
    for nid in sorted(CUBE_NODES):
        for dof in (1, 2, 3):
            value = -2.0 if (nid == 5 and dof == 3) else 0.0
            entries.append((str(nid), dof, value))
    register(
        cid,
        'LG12 当前翘曲翻转：初始合法立方体，节点 1-7 全固定，节点 5 规定 uz: 0→-2（20 个固定增量），'
        '当前构形使角点积分点 detJ≤0（中心点仍为正——检验 8 积分点几何检查）。求解器必须拒绝非法 '
        'trial 并显式失败（返回码 1），不允许成功提交翻转状态。',
        ['lg12', 'single-element', 'displacement-controlled', 'failure-behavior'],
        build_inp(cid, 'LG12 node5 uz=-2 corner inversion', CUBE_NODES, CUBE_ELEM,
                  CUBE_NSETS, const_emitter(entries), dt=0.05),
        solve_rc=1, with_abaqus=False)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    add_lg00()
    add_lg01()
    add_lg02()
    add_lg03()
    add_lg04()
    add_lg04(ux=-0.01)
    add_lg05()
    add_lg06()
    add_lg07()
    add_lg08()
    add_lg09(50, 2, 2, 'lg09_mesh50')
    add_lg09(100, 4, 4, 'lg09_mesh100')
    add_lg09(200, 8, 8, 'lg09_mesh200')
    add_lg10()
    add_lg11()
    add_lg12()

    import gen_c3d8_element_cases as linear
    import pressure_tangent_cases as pressure
    source = next(c for c in linear.CASES if c["name"] == "t07_dload_s1")
    for name in (pressure.DEFAULT, pressure.UNSYMM):
        step = "NLGEOM = YES" + (", UNSYMM=YES" if name == pressure.UNSYMM else "")
        inp = linear.render_single_inp(dict(source, name=name)).replace("NLGEOM = NO", step)
        inp = inp.replace("*OUTPUT, HISTORY", "*OUTPUT, FIELD\n*ELEMENT OUTPUT\nEVOL\n*OUTPUT, HISTORY")
        register(name, source["desc"], ["t07"], inp, element_fields="S,LE,EVOL")
        pressure.configure(CASES[-1], "C3D8", name)

    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        case_id = case['name'].replace('element_c3d8_lg_', '', 1)
        # inp text was returned by build_inp and carried on the CASES payload
        write_case(case_id, case.pop('_inp_text'))
    suite_json = {"test_cases": [{k: v for k, v in case.items() if k != '_inp_text'}
                                 for case in CASES]}
    (SUITE_DIR / 'validation_cases.json').write_text(
        json.dumps(suite_json, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8', newline='\n')
    print('Generated %d cases under %s' % (len(CASES), SUITE_DIR))
    for case in CASES:
        print('  %s  [%s]' % (case['name'], ','.join(t for t in case['tags'] if t.startswith('lg'))))


if __name__ == '__main__':
    main()
