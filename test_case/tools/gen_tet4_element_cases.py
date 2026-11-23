#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 tet4（Abaqus C3D4）单元对标 validation 套件。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_tet4_element_cases.py          生成/覆盖全部用例
    python test_case/tools/gen_tet4_element_cases.py --check  只校验，不写入

输出（路径相对 test_case/）:
    implicit/element/tet4/<case>/<case>.inp
    implicit/element/tet4/<case>/import_export.nova
    implicit/element/tet4/validation_cases.json
    implicit/element/tet4/test_cases.json

回归注册说明:
    test_cases.json 中的条目与 validation 用例同名（promote 流程按名匹配），
    指向 baselines/novafea/element_tet4_<case>/ 下由 --promote-baseline 冻结
    的 NovaFEA 输出；数值回归容差 rtol=1e-5、atol=1e-8（项目回归惯例）。

模型范围（对齐 Obsidian novafea20261026_tet4单元开发.md 的 T01–T05 计划）:
    三维小变形线弹性单材料 C3D4，与 Abaqus 全流程对标（求解+提取 -> 导入
    导出 -> NovaFEA 求解 -> disp/elements CSV 对比）。TDD 红灯阶段：目标是
    三步管线跑通到 CSV 对比，红/绿结果本身作为 tet4 单元开发的输入。

五组用例（18 个线性 + 18 个 NLGEOM 变体，共 36 个）:
    T01 单单元节点力: 单位四面体底面三节点全固定，顶点分别施加 x/y/z 节点力
    T02 单单元常应变: 四节点施加线性位移场，6 个应变分量子例（全约束）
    T03 多单元 patch: 2×2×2 Kuhn 剖分立方体（48 个 C3D4，仅中心节点自由），
                      边界节点施加线性位移场，拉伸 + 两个方向剪切
    T04 非规则几何: 斜四面体、整体旋转（载荷向量同步旋转）、合法节点偶置换
    T05 绑定网格无 Tie 对照: 复用 s47 同款 4×4×4 剖分 A 合并节点块体
                              （125 节点 384 单元），拉伸 + 两个方向剪切

NLGEOM 变体（*_lg，对应 Obsidian novafea20261105_tet4大变形.md）:
    与线性用例同模型同载荷，*STEP 改为 NLGEOM=YES（jsonc 的 nlgeom 由
    AbaqusParser 解析 INP 自动写入）；tags 含 tet4LG 可用 --tag tet4LG
    单独运行。已通过 Abaqus 验证并晋升回归，test_cases.json 同名注册。

网格构建与 INP 渲染约定复用 gen_seg2seg_tie_suite.py（Kuhn 剖分、显式
*ELSET 块——NovaFEA 解析器不注册 *ELEMENT 的 ELSET= 参数）。所有用例
确定性生成：同一用例表永远产生字节级相同的文件。
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_seg2seg_tie_suite import (  # noqa: E402
    Model, build_block, layer_nodes, _elset_block, _nset_block, fmt, D,
)

# ---------------------------------------------------------------------------
# 物理与建模常量
# ---------------------------------------------------------------------------
E0 = 2.1e7          # 弹性模量（同 s47 MAT-1）
NU = 0.3
U_LOAD = 1.0e-3     # 常规位移加载幅值
F_LOAD = 1000.0     # T01/T04 顶点节点力
EPS_N = 1.0e-3      # T02 正应变幅值
EPS_S = 5.0e-4      # T02 剪应变对称分量幅值（工程剪应变 1e-3）

SUITE_REL = "implicit/element/tet4"

# 单位四面体（T01/T02）：底面 z=0 三节点 + 顶点
UNIT_TET = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
UNIT_CONN = (1, 2, 3, 4)

# T04 斜四面体：适度畸变、体积为正
TET_OBLIQUE = ((0.0, 0.0, 0.0), (1.0, 0.15, 0.05), (0.1, 1.0, 0.05), (0.05, 0.1, 1.0))
# T04 整体旋转：先绕 z 轴 30° 再绕 x 轴 20°，节点坐标与载荷向量同步旋转
ROT_DEGS = (("z", 30.0), ("x", 20.0))


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def mat_vec(a, v):
    return tuple(sum(a[i][k] * v[k] for k in range(3)) for i in range(3))


def rotation_matrix(degs):
    """按顺序组合绕坐标轴的旋转矩阵。"""
    r = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for axis, deg in degs:
        t = math.radians(deg)
        c, s = math.cos(t), math.sin(t)
        if axis == "z":
            step = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        elif axis == "x":
            step = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
        else:
            raise ValueError(f"未知旋转轴: {axis}")
        r = mat_mul(step, r)
    return r


def signed_volume(nodes, conn):
    """按连接顺序计算有向体积（C3D4 正向为正）。"""
    pts = [nodes[g - 1] for g in conn]
    a = [pts[1][d] - pts[0][d] for d in range(3)]
    b = [pts[2][d] - pts[0][d] for d in range(3)]
    c = [pts[3][d] - pts[0][d] for d in range(3)]
    det = (a[0] * (b[1] * c[2] - b[2] * c[1])
           - a[1] * (b[0] * c[2] - b[2] * c[0])
           + a[2] * (b[0] * c[1] - b[1] * c[0]))
    return det / 6.0


def linear_field_disp(grad, nodes):
    """线性位移场 u = grad·x。grad 第 i 行为分量 i 对 (x,y,z) 的导数。
    返回 {node_label: (u, v, w)}。"""
    out = {}
    for n, (x, y, z) in enumerate(nodes, start=1):
        pos = (x, y, z)
        out[n] = tuple(sum(grad[i][k] * pos[k] for k in range(3))
                       for i in range(3))
    return out


def prescribed_bnd(disp):
    """全指定位移渲染：逐节点逐 DOF 显式写出（含零值，与全约束语义一致）。"""
    lines = []
    for n in sorted(disp):
        for dof, val in zip((1, 2, 3), disp[n]):
            lines.append(f"{n},{dof},{dof},{fmt(val)}")
    return lines


def cload_lines(node, force):
    """顶点集中力渲染：按非零分量写 *CLOAD 数据行。"""
    return [f"{node},{dof},{fmt(val)}"
            for dof, val in enumerate(force, start=1) if val != 0.0]


# T02 六个应变分量的位移梯度（工程剪应变 1e-3 对称拆分）
T02_GRADS = {
    "e11": ((EPS_N, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "e22": ((0.0, 0.0, 0.0), (0.0, EPS_N, 0.0), (0.0, 0.0, 0.0)),
    "e33": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, EPS_N)),
    "e12": ((0.0, EPS_S, 0.0), (EPS_S, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "e13": ((0.0, 0.0, EPS_S), (0.0, 0.0, 0.0), (EPS_S, 0.0, 0.0)),
    "e23": ((0.0, 0.0, 0.0), (0.0, 0.0, EPS_S), (0.0, EPS_S, 0.0)),
}


# T03 patch test 线性位移场: {载荷名: (零分量 DOF, [(活跃 DOF, 分量函数)])}
PATCH_FIELDS = {
    "patch_tension": ((1, 2), [(3, lambda x, y, z: U_LOAD * z)]),
    "patch_shear_xy": ((3,), [(1, lambda x, y, z: EPS_S * y),
                               (2, lambda x, y, z: EPS_S * x)]),
    "patch_shear_xz": ((2,), [(1, lambda x, y, z: EPS_S * z),
                               (3, lambda x, y, z: EPS_S * x)]),
}

# T05 载荷 -> *BOUNDARY 数据行（NFIX 全固定 + NLOAD 单方向位移）
T05_LOAD_BND = {
    "tension": f"NLOAD,3,3,{fmt(U_LOAD)}",
    "shear_x": f"NLOAD,1,1,{fmt(U_LOAD)}",
    "shear_y": f"NLOAD,2,2,{fmt(U_LOAD)}",
}


# ---------------------------------------------------------------------------
# 用例表（18 个）
# ---------------------------------------------------------------------------
def S(name, group, desc, nodes, conn, nsets, bnd, cload):
    return dict(kind="single", name=name, group=group, desc=desc,
                nodes=nodes, conn=conn, nsets=nsets, bnd=bnd, cload=cload)


def BK(name, group, desc, spec, z0, z1, load):
    return dict(kind="block", name=name, group=group, desc=desc,
                spec=spec, z0=z0, z1=z1, load=load)


_R_ROT = rotation_matrix(ROT_DEGS)
_TET_ROTATED = tuple(mat_vec(_R_ROT, p) for p in TET_OBLIQUE)
_F_ROT = mat_vec(_R_ROT, (0.0, 0.0, F_LOAD))

_FIX_BASE = [("NFIX", (1, 2, 3))]

CASES = [
    # ---------------- T01 单单元节点力 ----------------
    S("t01_fx", "t01",
      "T01 单单元节点力 fx：单位四面体底面三节点全固定，顶点节点 4 施加"
      "+x 向节点力 1000；检验刚度求解与自由位移。",
      UNIT_TET, UNIT_CONN, _FIX_BASE, ["NFIX,1,3,0.0"],
      cload_lines(4, (F_LOAD, 0.0, 0.0))),
    S("t01_fy", "t01",
      "T01 单单元节点力 fy：单位四面体底面三节点全固定，顶点节点 4 施加"
      "+y 向节点力 1000。",
      UNIT_TET, UNIT_CONN, _FIX_BASE, ["NFIX,1,3,0.0"],
      cload_lines(4, (0.0, F_LOAD, 0.0))),
    S("t01_fz", "t01",
      "T01 单单元节点力 fz：单位四面体底面三节点全固定，顶点节点 4 施加"
      "+z 向节点力 1000。",
      UNIT_TET, UNIT_CONN, _FIX_BASE, ["NFIX,1,3,0.0"],
      cload_lines(4, (0.0, 0.0, F_LOAD))),

    # ---------------- T02 单单元常应变（全约束） ----------------
    S(f"t02_e11", "t02",
      "T02 单单元常应变 e11：单位四面体四节点施加线性位移场 u=1e-3·x"
      "（全约束）；检验应变恢复与材料矩阵。",
      UNIT_TET, UNIT_CONN, [], prescribed_bnd(linear_field_disp(
          T02_GRADS["e11"], UNIT_TET)), []),
    S(f"t02_e22", "t02",
      "T02 单单元常应变 e22：线性位移场 v=1e-3·y（全约束）。",
      UNIT_TET, UNIT_CONN, [], prescribed_bnd(linear_field_disp(
          T02_GRADS["e22"], UNIT_TET)), []),
    S(f"t02_e33", "t02",
      "T02 单单元常应变 e33：线性位移场 w=1e-3·z（全约束）。",
      UNIT_TET, UNIT_CONN, [], prescribed_bnd(linear_field_disp(
          T02_GRADS["e33"], UNIT_TET)), []),
    S(f"t02_e12", "t02",
      "T02 单单元常应变 e12：线性位移场 u=5e-4·y、v=5e-4·x"
      "（γxy=1e-3，全约束）；检验剪应变系数与输出顺序。",
      UNIT_TET, UNIT_CONN, [], prescribed_bnd(linear_field_disp(
          T02_GRADS["e12"], UNIT_TET)), []),
    S(f"t02_e13", "t02",
      "T02 单单元常应变 e13：线性位移场 u=5e-4·z、w=5e-4·x（γxz=1e-3，全约束）。",
      UNIT_TET, UNIT_CONN, [], prescribed_bnd(linear_field_disp(
          T02_GRADS["e13"], UNIT_TET)), []),
    S(f"t02_e23", "t02",
      "T02 单单元常应变 e23：线性位移场 v=5e-4·z、w=5e-4·y（γyz=1e-3，全约束）。",
      UNIT_TET, UNIT_CONN, [], prescribed_bnd(linear_field_disp(
          T02_GRADS["e23"], UNIT_TET)), []),

    # ---------------- T03 多单元 patch test ----------------
    BK("t03_tension", "t03",
       "T03 多单元 patch test 拉伸：2×2×2 Kuhn 剖分立方体（48 个 C3D4，"
       "仅中心节点自由），边界节点施加线性位移场 w=1e-3·z；检验多单元装配、"
       "内部节点位移与常应力场。",
       D(2, 2, 2, etype="tet", split="A"), 0.0, 1.0, "patch_tension"),
    BK("t03_shear_xy", "t03",
       "T03 多单元 patch test xy 剪切：同网格边界施加 u=5e-4·y、v=5e-4·x"
       "（γxy=1e-3）。",
       D(2, 2, 2, etype="tet", split="A"), 0.0, 1.0, "patch_shear_xy"),
    BK("t03_shear_xz", "t03",
       "T03 多单元 patch test xz 剪切：同网格边界施加 u=5e-4·z、w=5e-4·x"
       "（γxz=1e-3）。",
       D(2, 2, 2, etype="tet", split="A"), 0.0, 1.0, "patch_shear_xz"),

    # ---------------- T04 非规则几何 ----------------
    S("t04_oblique", "t04",
      "T04 非规则几何 斜四面体：适度畸变四面体底面三节点全固定，顶点施加"
      "+z 向节点力 1000；检验 Jacobian 与坐标变换。",
      TET_OBLIQUE, UNIT_CONN, _FIX_BASE, ["NFIX,1,3,0.0"],
      cload_lines(4, (0.0, 0.0, F_LOAD))),
    S("t04_rotated", "t04",
      "T04 非规则几何 整体旋转：同 t04_oblique 四面体绕原点刚体旋转"
      "（先绕 z 轴 30° 再绕 x 轴 20°），载荷向量同步旋转；结果应与 t04_oblique 经坐标变换一致。",
      _TET_ROTATED, UNIT_CONN, _FIX_BASE, ["NFIX,1,3,0.0"],
      cload_lines(4, _F_ROT)),
    S("t04_permuted", "t04",
      "T04 非规则几何 节点重排：同 t04_oblique 几何与边界，单元连接顺序取"
      "循环偶置换 (2,3,1,4)；结果按节点编号应与 t04_oblique 完全一致。",
      TET_OBLIQUE, (2, 3, 1, 4), _FIX_BASE, ["NFIX,1,3,0.0"],
      cload_lines(4, (0.0, 0.0, F_LOAD))),

    # ---------------- T05 绑定网格无 Tie 对照 ----------------
    BK("t05_tension", "t05",
       "T05 绑定网格无 Tie 对照 拉伸：复用 s47 同款 4×4×4 剖分 A 合并节点"
       "块体（125 节点 384 单元），底面全固定、顶面 u3=1e-3；在后续绑定测试"
       "使用的真实网格上排除单元误差。",
       D(4, 4, 4, etype="tet", split="A"), 0.0, 2.0, "tension"),
    BK("t05_shear_x", "t05",
       "T05 绑定网格无 Tie 对照 x 向剪切：同 t05_tension 网格，顶面 u1=1e-3。",
       D(4, 4, 4, etype="tet", split="A"), 0.0, 2.0, "shear_x"),
    BK("t05_shear_y", "t05",
       "T05 绑定网格无 Tie 对照 y 向剪切：同 t05_tension 网格，顶面 u2=1e-3。",
       D(4, 4, 4, etype="tet", split="A"), 0.0, 2.0, "shear_y"),
]


# ---------------------------------------------------------------------------
# NLGEOM 变体（*_lg）
# ---------------------------------------------------------------------------
def _lg_variant(case):
    """NLGEOM 大变形变体：同原用例模型与载荷，*STEP 改为 NLGEOM=YES。"""
    out = dict(case)
    out["name"] = case["name"] + "_lg"
    out["desc"] = (f"LG(NLGEOM) 变体：同 {case['name']} 模型与载荷，"
                   "*STEP 开启 NLGEOM=YES；检验 tet4 几何非线性路径。")
    out["nlgeom"] = True
    return out


ALL_CASES = CASES + [_lg_variant(case) for case in CASES]


# ---------------------------------------------------------------------------
# INP 渲染
# ---------------------------------------------------------------------------
def _common_tail(bnd, cload, nlgeom=False):
    nlgeom_flag = "YES" if nlgeom else "NO"
    L = [f"*STEP, NAME = Step-1, NLGEOM = {nlgeom_flag}", "*STATIC", "1.0,1.0"]
    L.append("*BOUNDARY")
    L += bnd
    if cload:
        L.append("*CLOAD")
        L += cload
    L.append("*OUTPUT, FIELD, VARIABLE = PRESELECT")
    L.append("*OUTPUT, HISTORY, VARIABLE = PRESELECT")
    L.append("*RESTART, WRITE, FREQUENCY = 0")
    L.append("*END STEP")
    return L


def _material_section():
    return ["*MATERIAL, NAME=MAT-1",
            "*ELASTIC, TYPE = ISOTROPIC",
            f"{fmt(E0)},{fmt(NU)}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1",
            ","]


def render_single_inp(case):
    L = ["*HEADING",
         f"element tet4 suite: {case['name']}",
         f"** {case['desc']}",
         "*NODE"]
    for gid, p in enumerate(case["nodes"], start=1):
        L.append(f"{gid},{fmt(p[0])},{fmt(p[1])},{fmt(p[2])}")
    L.append("*ELEMENT, TYPE=C3D4")
    L.append("1," + ",".join(str(g) for g in case["conn"]))
    L += _elset_block("EALL", [1])
    for name, ids in case["nsets"]:
        L += _nset_block(name, list(ids))
    L += _material_section()
    L += _common_tail(case["bnd"], case["cload"], case.get("nlgeom", False))
    return "\n".join(L) + "\n"


def render_block_inp(case):
    model = Model()
    block = build_block(model, case["spec"], case["z0"], case["z1"], "EALL")

    L = ["*HEADING",
         f"element tet4 suite: {case['name']}",
         f"** {case['desc']}",
         "*NODE"]
    for gid in sorted(model.nodes):
        x, y, z = model.nodes[gid]
        L.append(f"{gid},{fmt(x)},{fmt(y)},{fmt(z)}")
    L.append("*ELEMENT, TYPE=C3D4")
    for eid, etype, gids, _ in model.elems:
        L.append(f"{eid}," + ",".join(str(g) for g in gids))
    L += _elset_block("EALL", [e[0] for e in model.elems])

    cload = []
    if case["load"].startswith("patch_"):
        # T03: 边界节点施加线性位移场（活跃分量逐节点写，其余 DOF 集合置零）
        nx, ny, nz = block["nx"], block["ny"], block["nz"]
        grid = block["grid"]
        boundary = [g for (i, j, k), g in sorted(grid.items())
                    if i in (0, nx) or j in (0, ny) or k in (0, nz)]
        internal = [g for (i, j, k), g in sorted(grid.items())
                    if g not in set(boundary)]
        if len(internal) != 1:
            raise AssertionError(
                f"{case['name']}: patch test 应恰含 1 个内部自由节点, "
                f"实际 {len(internal)}")
        zero_dofs, comps = PATCH_FIELDS[case["load"]]
        L += _nset_block("NBOUN", boundary)
        bnd = [f"NBOUN,{d},{d},0.0" for d in zero_dofs]
        for gid in boundary:
            x, y, z = model.nodes[gid]
            for dof, fn in comps:
                bnd.append(f"{gid},{dof},{dof},{fmt(fn(x, y, z))}")
    else:
        # T05: 底面全固定 + 顶面单方向位移（同 s47 载荷方式）
        L += _nset_block("NFIX", layer_nodes(block, 0))
        L += _nset_block("NLOAD", layer_nodes(block, block["nz"]))
        if len(model.nodes) != 125 or len(model.elems) != 384:
            raise AssertionError(
                f"{case['name']}: T05 应与 s47 同款 125 节点 384 单元网格, "
                f"实际 {len(model.nodes)} 节点 {len(model.elems)} 单元")
        bnd = ["NFIX,1,3,0.0", T05_LOAD_BND[case["load"]]]

    L += _material_section()
    L += _common_tail(bnd, cload, case.get("nlgeom", False))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# .nova 与 validation JSON
# ---------------------------------------------------------------------------
def render_nova(name):
    return ("# NovaFEA 预处理管线: Abaqus inp -> NovaFEA jsonc\n"
            f"import {SUITE_REL}/{name}/{name}.inp\n"
            "info\n"
            f"save {SUITE_REL}/{name}/{name}.jsonc\n")


def render_case_json(case):
    name = case["name"]
    stem = f"{SUITE_REL}/{name}/{name}"
    tags = ["tet4", "element", "implicit",
            "nonlinear-static" if case.get("nlgeom") else "linear-static",
            "single-element" if case["kind"] == "single" else "multi-element",
            "validation", case["group"]]
    if case.get("nlgeom"):
        tags.append("tet4LG")
    return {
        "name": f"element_tet4_{name}",
        "description": case["desc"] + " Abaqus 全流程（求解+提取）与 NovaFEA 输出对比。",
        "tags": tags,
        "variables": {"python": "python", "solver": "../bin/Release/NovaFEA_app"},
        "execution": {
            "outputs": [f"{stem}.jsonc", f"{stem}.vtk",
                        f"{stem}_disp.csv", f"{stem}_elements.csv"],
            "steps": [
                {
                    "command": "{python}",
                    "args": ["tools/run_abaqus_benchmark.py", f"{stem}.inp",
                             "--extractor-dir", "{extractor_dir}"],
                    "timeout": 900,
                    "expected": {"return_code": 0,
                                 "output_contains": ["运行完成"]},
                },
                {
                    "command": "{solver}",
                    "args": ["-s", f"{SUITE_REL}/{name}/import_export.nova"],
                    "timeout": 300,
                    "expected": {"return_code": 0,
                                 "output_contains": ["Application finished successfully"]},
                },
                {
                    "command": "{solver}",
                    "args": ["-i", f"{stem}.jsonc", "--output", f"{stem}.vtk",
                             "--output-csv", stem],
                    "timeout": 900,
                    "expected": {
                        "return_code": 0,
                        "output_contains": ["Application finished successfully"],
                    },
                },
            ],
        },
        "expected": {
            "compare_files": [
                {
                    "baseline": f"./{stem}_abaqus_disp.csv",
                    "actual": f"./{stem}_disp.csv",
                    "type": "csv",
                    "rtol": 0.02,
                    "atol": 1e-08,
                },
                {
                    "baseline": f"./{stem}_abaqus_elements.csv",
                    "actual": f"./{stem}_elements.csv",
                    "type": "csv",
                    "rtol": 0.02,
                    "atol": 0.01,
                },
            ],
        },
    }


# ---------------------------------------------------------------------------
# 回归条目（--promote-baseline 后冻结 NovaFEA 输出作数值回归）
# ---------------------------------------------------------------------------
def render_regression_case(case):
    name = case["name"]
    stem = f"{SUITE_REL}/{name}/{name}"
    nlgeom = case.get("nlgeom", False)
    tags = ["tet4", "element", "implicit",
            "nonlinear-static" if nlgeom else "linear-static",
            "single-element" if case["kind"] == "single" else "multi-element",
            "regression", case["group"]]
    if nlgeom:
        tags.append("tet4LG")
    return {
        "name": f"element_tet4_{name}",
        "description": case["desc"] + " 回归：已通过 Abaqus 验证后晋升，"
            "冻结 NovaFEA 输出（位移/单元 CSV）作数值回归；模型与验收标准同 "
            "implicit/element/tet4/validation_cases.json。",
        "tags": tags,
        "variables": {"python": "python", "solver": "../bin/Release/NovaFEA_app"},
        "execution": {
            "outputs": [f"{stem}.jsonc", f"{stem}.vtk",
                        f"{stem}_disp.csv", f"{stem}_elements.csv"],
            "steps": [
                {
                    "command": "{solver}",
                    "args": ["-s", f"{SUITE_REL}/{name}/import_export.nova"],
                    "timeout": 120,
                    "expected": {"output_contains": ["Application finished successfully"]},
                },
                {
                    "command": "{solver}",
                    "args": ["-i", f"{stem}.jsonc", "--output", f"{stem}.vtk",
                             "--output-csv", stem],
                    "timeout": 120,
                    "expected": {
                        "return_code": 0,
                        "output_contains": [
                            *(["Nonlinear static solver completed."]
                              if case.get("nlgeom", False)
                              else ["Linear static solver completed."]),
                            "Application finished successfully",
                        ],
                    },
                },
            ],
        },
        "expected": {
            "compare_files": [
                {
                    "actual": f"{stem}_disp.csv",
                    "baseline": f"baselines/novafea/element_tet4_{name}/{name}_disp.csv",
                    "type": "csv",
                    "rtol": 1e-05,
                    "atol": 1e-08,
                },
                {
                    "actual": f"{stem}_elements.csv",
                    "baseline": f"baselines/novafea/element_tet4_{name}/{name}_elements.csv",
                    "type": "csv",
                    "rtol": 1e-05,
                    "atol": 1e-08,
                },
            ],
        },
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def generate_case(case):
    # 单元方向自检：C3D4 连接顺序应有向体积为正
    if case["kind"] == "single":
        vol = signed_volume(case["nodes"], case["conn"])
        if vol <= 0.0:
            raise AssertionError(f"{case['name']}: 有向体积非正 ({vol})")
        inp = render_single_inp(case)
    else:
        inp = render_block_inp(case)
    return (inp, render_nova(case["name"]), render_case_json(case),
            render_regression_case(case))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="只校验磁盘文件与用例表再生结果一致，不写入")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                    help="test_case 目录（默认取脚本位置）")
    args = ap.parse_args(argv)

    suite_dir = args.root / SUITE_REL
    if not args.check:
        suite_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    regression_entries = []
    drift = []
    for case in ALL_CASES:
        inp, nova, entry, regression = generate_case(case)
        entries.append(entry)
        if regression is not None:
            regression_entries.append(regression)
        case_dir = suite_dir / case["name"]
        targets = {
            case_dir / f"{case['name']}.inp": inp,
            case_dir / "import_export.nova": nova,
        }
        for path, text in targets.items():
            if args.check:
                if not path.is_file() or path.read_text(encoding="utf-8") != text:
                    drift.append(path.relative_to(args.root).as_posix())
            else:
                case_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")

    configs = {
        "validation_cases.json": json.dumps(
            {"test_cases": entries}, ensure_ascii=False, indent=2) + "\n",
        "test_cases.json": json.dumps(
            {"test_cases": regression_entries}, ensure_ascii=False, indent=2) + "\n",
    }
    for fname, config_text in configs.items():
        config_path = suite_dir / fname
        if args.check:
            if not config_path.is_file() or \
                    config_path.read_text(encoding="utf-8") != config_text:
                drift.append(config_path.relative_to(args.root).as_posix())
        else:
            config_path.write_text(config_text, encoding="utf-8", newline="\n")
    if args.check:
        if drift:
            print("以下文件与用例表再生结果不一致:")
            for rel in drift:
                print(f"  {rel}")
            return 1
        print(f"check 通过: {len(ALL_CASES)} 个用例与配置一致")
        return 0
    print(f"生成 {len(ALL_CASES)} 个用例 -> {suite_dir}")
    for fname in configs:
        print(f"配置 -> {suite_dir / fname}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
