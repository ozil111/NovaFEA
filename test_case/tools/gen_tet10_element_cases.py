#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 tet10（Abaqus C3D10）单元对标 validation 套件。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_tet10_element_cases.py          生成/覆盖全部用例
    python test_case/tools/gen_tet10_element_cases.py --check  只校验，不写入

输出（路径相对 test_case/）:
    implicit/element/tet10/<case>/<case>.inp
    implicit/element/tet10/<case>/import_export.nova
    implicit/element/tet10/validation_cases.json
    implicit/element/tet10/test_cases.json

回归注册说明:
    test_cases.json 中的条目与 validation 用例同名（promote 流程按名匹配），
    指向 baselines/novafea/element_tet10_<case>/ 下由 --promote-baseline 冻结
    的 NovaFEA 输出；数值回归容差 rtol=1e-5、atol=1e-8（项目回归惯例）。

模型范围（对齐 Obsidian novafea_linearstatic_tet10单元开发.md）:
    三维小变形线弹性单材料 C3D10，与 Abaqus 全流程对标（求解+提取 ->
    导入导出 -> NovaFEA 求解 -> disp/elements CSV 对比）。TDD 红灯阶段：
    求解器尚无 tet10 单元实现，NovaFEA 求解步骤预期失败，红/绿结果本身
    作为 tet10 单元开发的输入。

五组用例（18 个线性小变形 + 18 个 NLGEOM 变体）:
    T01 单单元节点力: 单位四面体底面节点（3 角点 + 3 边中点）全固定，
                      顶点角点分别施加 x/y/z 节点力
    T02 单单元常应变: 全部 10 节点施加线性位移场（中点值=两端平均，线性场
                      在 C3D10 基下精确表示），6 个应变分量子例
    T03 多单元 patch: 2×2×2 Kuhn 剖分立方体升阶 C3D10（共享边中点合并），
                      边界节点施加线性位移场，拉伸 + 两个方向剪切
    T04 非规则几何: 斜四面体、整体旋转（载荷向量同步旋转）、合法节点偶置换
    T05 绑定网格无 Tie 对照: 复用 s47 同款 4×4×4 剖分 A 合并节点块体升阶
                              C3D10（125 角点 + 合并中边节点），底面全固定、
                              顶面（角点+边中点）单方向位移

NLGEOM 变体（*_lg，对齐 tet4 先例）:
    与线性用例同模型同载荷，*STEP 改为 NLGEOM=YES（jsonc 的 nlgeom 由
    AbaqusParser 解析 INP 自动写入）；tags 含 tet10LG，可用 --tag tet10LG
    单独运行。TDD 红灯阶段：求解器尚无 tet10 大变形路径，NovaFEA 求解步骤
    预期失败。已通过 Abaqus 验证并 --promote-baseline 冻结基准，回归
    test_cases.json 同步注册 *_lg 条目。

网格构建复用 gen_seg2seg_tie_suite.py 的块体工具与
gen_tet4_element_cases.py 的物理常量/位移场工具；新增 tet4 -> tet10 升阶：
角点 + 6 边中点，Abaqus C3D10 局部顺序 5=(1,2)、6=(2,3)、7=(3,1)、
8=(1,4)、9=(2,4)、10=(3,4)；多单元共享边中点按角点对去重合并。
所有用例确定性生成：同一用例表永远产生字节级相同的文件。
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_seg2seg_tie_suite import (  # noqa: E402
    Model, build_block, _elset_block, _nset_block, fmt, D,
)
from gen_tet4_element_cases import (  # noqa: E402
    E0, NU, F_LOAD,
    UNIT_TET, UNIT_CONN, TET_OBLIQUE, ROT_DEGS,
    rotation_matrix, mat_vec, signed_volume,
    linear_field_disp, prescribed_bnd, cload_lines,
    T02_GRADS, PATCH_FIELDS, T05_LOAD_BND,
)

SUITE_REL = "implicit/element/tet10"

# Abaqus C3D10 中边节点：全局角点标号 1..4 的边 -> 节点 5..10
MID_EDGES = ((1, 2), (2, 3), (3, 1), (1, 4), (2, 4), (3, 4))

# T01/T04 固定集：底面 3 角点 + 底面 3 条边的中点（5=(1,2), 6=(2,3), 7=(3,1)）
FIX_BASE_NODES = (1, 2, 3, 5, 6, 7)


# ---------------------------------------------------------------------------
# tet4 -> tet10 升阶
# ---------------------------------------------------------------------------
def mid_label(a, b):
    """角点对 (a, b) 对应的中边节点全局标号（5..10）。"""
    for idx, (ea, eb) in enumerate(MID_EDGES):
        if (a, b) in ((ea, eb), (eb, ea)):
            return 5 + idx
    raise AssertionError(f"非法角点边: ({a},{b})")


def raise_single_tet(nodes, conn):
    """单单元升阶：4 角点 + 6 边中点。

    nodes 为角点坐标（标号 1..4），conn 为该单元角点局部顺序。
    返回 (nodes10, conn10)：nodes10 按标号 1..10 排列（1..4 为原角点坐标，
    5..10 为 MID_EDGES 顺序的边中点）；conn10 为 10 节点连接，中点按
    C3D10 局部边顺序映射到全局标号。
    """
    vol = signed_volume(nodes, conn)
    if vol <= 0.0:
        raise AssertionError(f"有向体积非正 ({vol})")
    nodes10 = [tuple(p) for p in nodes]
    for a, b in MID_EDGES:
        pa, pb = nodes[a - 1], nodes[b - 1]
        nodes10.append(((pa[0] + pb[0]) / 2.0,
                        (pa[1] + pb[1]) / 2.0,
                        (pa[2] + pb[2]) / 2.0))
    c1, c2, c3, c4 = conn
    conn10 = list(conn) + [
        mid_label(c1, c2), mid_label(c2, c3), mid_label(c3, c1),
        mid_label(c1, c4), mid_label(c2, c4), mid_label(c3, c4),
    ]
    return nodes10, conn10


def raise_block(model, block):
    """块体网格升阶：每个 C3D4 -> C3D10，共享边中点去重合并。

    中点节点注册进 model（沿用其顺序编号）；返回 {eid: 10 节点连接}。
    """
    mid = {}

    def m(a, b):
        key = (a, b) if a < b else (b, a)
        gid = mid.get(key)
        if gid is None:
            pa, pb = model.nodes[a], model.nodes[b]
            gid = model.add_node((pa[0] + pb[0]) / 2.0,
                                 (pa[1] + pb[1]) / 2.0,
                                 (pa[2] + pb[2]) / 2.0)
            mid[key] = gid
        return gid

    conn10 = {}
    for eid in block["eids"]:
        _, etype, gids, _ = model.elem_of(eid)
        if etype != "C3D4" or len(gids) != 4:
            raise AssertionError(f"单元 {eid}: 非 C3D4 角点单元")
        c1, c2, c3, c4 = gids
        conn10[eid] = list(gids) + [
            m(c1, c2), m(c2, c3), m(c3, c1),
            m(c1, c4), m(c2, c4), m(c3, c4),
        ]
    return conn10


# ---------------------------------------------------------------------------
# 边界节点分类（几何法：节点坐标落在边界面上即属于该面）
# ---------------------------------------------------------------------------
def z_plane_nodes(model, z, eps=1e-9):
    """z = 常数 面上的全部节点（角点 + 中边）。"""
    return sorted(g for g, p in model.nodes.items() if abs(p[2] - z) <= eps)


def box_boundary_nodes(model, x0, x1, y0, y1, z0, z1, eps=1e-9):
    """长方体边界盒 6 个面上的全部节点（角点 + 中边）。"""
    out = []
    for g, (x, y, z) in model.nodes.items():
        if (abs(x - x0) <= eps or abs(x - x1) <= eps
                or abs(y - y0) <= eps or abs(y - y1) <= eps
                or abs(z - z0) <= eps or abs(z - z1) <= eps):
            out.append(g)
    return sorted(out)


# ---------------------------------------------------------------------------
# 用例表（18 个线性小变形）
# ---------------------------------------------------------------------------
def S(name, group, desc, nodes, conn, force=None, grad=None):
    return dict(kind="single", name=name, group=group, desc=desc,
                nodes=nodes, conn=conn, force=force, grad=grad)


def BK(name, group, desc, spec, z0, z1, load):
    return dict(kind="block", name=name, group=group, desc=desc,
                spec=spec, z0=z0, z1=z1, load=load)


_R_ROT = rotation_matrix(ROT_DEGS)
_TET_ROTATED = tuple(mat_vec(_R_ROT, p) for p in TET_OBLIQUE)
_F_ROT = mat_vec(_R_ROT, (0.0, 0.0, F_LOAD))

CASES = [
    # ---------------- T01 单单元节点力 ----------------
    S("t01_fx", "t01",
      "T01 单单元节点力 fx：单位四面体底面节点（3 角点 + 3 边中点）全固定，"
      "顶点角点 4 施加+x 向节点力 1000；检验二阶四面体刚度求解与自由位移。",
      UNIT_TET, UNIT_CONN, force=(F_LOAD, 0.0, 0.0)),
    S("t01_fy", "t01",
      "T01 单单元节点力 fy：单位四面体底面节点（3 角点 + 3 边中点）全固定，"
      "顶点角点 4 施加+y 向节点力 1000。",
      UNIT_TET, UNIT_CONN, force=(0.0, F_LOAD, 0.0)),
    S("t01_fz", "t01",
      "T01 单单元节点力 fz：单位四面体底面节点（3 角点 + 3 边中点）全固定，"
      "顶点角点 4 施加+z 向节点力 1000。",
      UNIT_TET, UNIT_CONN, force=(0.0, 0.0, F_LOAD)),

    # ---------------- T02 单单元常应变（全约束） ----------------
    S("t02_e11", "t02",
      "T02 单单元常应变 e11：单位四面体全部 10 节点施加线性位移场 u=1e-3·x"
      "（中点值=两端平均，全约束）；检验应变恢复与材料矩阵。",
      UNIT_TET, UNIT_CONN, grad=T02_GRADS["e11"]),
    S("t02_e22", "t02",
      "T02 单单元常应变 e22：线性位移场 v=1e-3·y（全部 10 节点，全约束）。",
      UNIT_TET, UNIT_CONN, grad=T02_GRADS["e22"]),
    S("t02_e33", "t02",
      "T02 单单元常应变 e33：线性位移场 w=1e-3·z（全部 10 节点，全约束）。",
      UNIT_TET, UNIT_CONN, grad=T02_GRADS["e33"]),
    S("t02_e12", "t02",
      "T02 单单元常应变 e12：线性位移场 u=5e-4·y、v=5e-4·x（γxy=1e-3，"
      "全部 10 节点，全约束）；检验剪应变系数与输出顺序。",
      UNIT_TET, UNIT_CONN, grad=T02_GRADS["e12"]),
    S("t02_e13", "t02",
      "T02 单单元常应变 e13：线性位移场 u=5e-4·z、w=5e-4·x（γxz=1e-3，"
      "全部 10 节点，全约束）。",
      UNIT_TET, UNIT_CONN, grad=T02_GRADS["e13"]),
    S("t02_e23", "t02",
      "T02 单单元常应变 e23：线性位移场 v=5e-4·z、w=5e-4·y（γyz=1e-3，"
      "全部 10 节点，全约束）。",
      UNIT_TET, UNIT_CONN, grad=T02_GRADS["e23"]),

    # ---------------- T03 多单元 patch test ----------------
    BK("t03_tension", "t03",
       "T03 多单元 patch test 拉伸：2×2×2 Kuhn 剖分立方体升阶 C3D10"
       "（48 个单元，共享边中点合并，仅内部节点自由），边界节点（角点+中边）"
       "施加线性位移场 w=1e-3·z；检验多单元装配、内部节点位移与常应力场。",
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
      "T04 非规则几何 斜四面体：适度畸变四面体底面节点（3 角点 + 3 边中点）"
      "全固定，顶点角点施加+z 向节点力 1000；检验 Jacobian 与坐标变换。",
      TET_OBLIQUE, UNIT_CONN, force=(0.0, 0.0, F_LOAD)),
    S("t04_rotated", "t04",
      "T04 非规则几何 整体旋转：同 t04_oblique 四面体绕原点刚体旋转"
      "（先绕 z 轴 30° 再绕 x 轴 20°），载荷向量同步旋转；结果应与 "
      "t04_oblique 经坐标变换一致。",
      _TET_ROTATED, UNIT_CONN, force=_F_ROT),
    S("t04_permuted", "t04",
      "T04 非规则几何 节点重排：同 t04_oblique 几何与边界，单元角点连接顺序"
      "取循环偶置换 (2,3,1,4)；结果按节点编号应与 t04_oblique 完全一致。",
      TET_OBLIQUE, (2, 3, 1, 4), force=(0.0, 0.0, F_LOAD)),

    # ---------------- T05 绑定网格无 Tie 对照 ----------------
    BK("t05_tension", "t05",
       "T05 绑定网格无 Tie 对照 拉伸：复用 s47 同款 4×4×4 剖分 A 合并节点"
       "块体（125 角点 + 合并中边节点）升阶 C3D10，底面全固定、顶面"
       "（角点+中边）u3=1e-3；在后续绑定测试使用的真实网格上排除单元误差。",
       D(4, 4, 4, etype="tet", split="A"), 0.0, 2.0, "tension"),
    BK("t05_shear_x", "t05",
       "T05 绑定网格无 Tie 对照 x 向剪切：同 t05_tension 网格，顶面"
       "（角点+中边）u1=1e-3。",
       D(4, 4, 4, etype="tet", split="A"), 0.0, 2.0, "shear_x"),
    BK("t05_shear_y", "t05",
       "T05 绑定网格无 Tie 对照 y 向剪切：同 t05_tension 网格，顶面"
       "（角点+中边）u2=1e-3。",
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
                   "*STEP 开启 NLGEOM=YES；检验 tet10 几何非线性路径。")
    out["nlgeom"] = True
    return out


ALL_CASES = CASES + [_lg_variant(case) for case in CASES]


# ---------------------------------------------------------------------------
# INP 渲染
# ---------------------------------------------------------------------------
def _common_tail(bnd, cload, nlgeom=False):
    """STEP 尾部（含 EVOL 单元场输出块，对齐 tet4 已通过 Abaqus 验证的
    磁盘模板；提取器默认单元场含 EVOL）。"""
    nlgeom_flag = "YES" if nlgeom else "NO"
    L = [f"*STEP, NAME = Step-1, NLGEOM = {nlgeom_flag}", "*STATIC", "1.0,1.0",
         "*BOUNDARY"]
    L += bnd
    if cload:
        L.append("*CLOAD")
        L += cload
    L.append("*OUTPUT, FIELD, VARIABLE = PRESELECT")
    L.append("*OUTPUT, FIELD")
    L.append("*ELEMENT OUTPUT")
    L.append("EVOL")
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
    nodes10, conn10 = raise_single_tet(case["nodes"], case["conn"])
    L = ["*HEADING",
         f"element tet10 suite: {case['name']}",
         f"** {case['desc']}",
         "*NODE"]
    for gid, p in enumerate(nodes10, start=1):
        L.append(f"{gid},{fmt(p[0])},{fmt(p[1])},{fmt(p[2])}")
    L.append("*ELEMENT, TYPE=C3D10")
    L.append("1," + ",".join(str(g) for g in conn10))
    L += _elset_block("EALL", [1])

    bnd, cload = [], []
    if case["force"] is not None:
        # T01/T04: 底面 3 角点 + 3 边中点全固定，顶点角点 4 加载
        L += _nset_block("NFIX", list(FIX_BASE_NODES))
        bnd = ["NFIX,1,3,0.0"]
        cload = cload_lines(4, case["force"])
    else:
        # T02: 全部 10 节点施加线性位移场（全约束）
        bnd = prescribed_bnd(linear_field_disp(case["grad"], nodes10))

    L += _material_section()
    L += _common_tail(bnd, cload, case.get("nlgeom", False))
    return "\n".join(L) + "\n"


def render_block_inp(case):
    model = Model()
    block = build_block(model, case["spec"], case["z0"], case["z1"], "EALL")
    conn10 = raise_block(model, block)

    L = ["*HEADING",
         f"element tet10 suite: {case['name']}",
         f"** {case['desc']}",
         "*NODE"]
    for gid in sorted(model.nodes):
        x, y, z = model.nodes[gid]
        L.append(f"{gid},{fmt(x)},{fmt(y)},{fmt(z)}")
    L.append("*ELEMENT, TYPE=C3D10")
    for eid, _, _, _ in model.elems:
        L.append(f"{eid}," + ",".join(str(g) for g in conn10[eid]))
    L += _elset_block("EALL", [e[0] for e in model.elems])

    cload = []
    if case["load"].startswith("patch_"):
        # T03: 边界节点（角点+中边）施加线性位移场（活跃分量逐节点写，
        # 其余 DOF 集合置零）
        spec = case["spec"]
        lx, ly = spec.get("Lx", 1.0), spec.get("Ly", 1.0)
        ox, oy = spec.get("offset", (0.0, 0.0))
        boundary = box_boundary_nodes(
            model, ox - lx / 2, ox + lx / 2, oy - ly / 2, oy + ly / 2,
            case["z0"], case["z1"])
        internal = [g for g in model.nodes if g not in set(boundary)]
        if not internal:
            raise AssertionError(f"{case['name']}: patch test 内部自由节点为空")
        zero_dofs, comps = PATCH_FIELDS[case["load"]]
        L += _nset_block("NBOUN", boundary)
        bnd = [f"NBOUN,{d},{d},0.0" for d in zero_dofs]
        for gid in boundary:
            x, y, z = model.nodes[gid]
            for dof, fn in comps:
                bnd.append(f"{gid},{dof},{dof},{fmt(fn(x, y, z))}")
    else:
        # T05: 底面全固定 + 顶面（角点+中边）单方向位移（同 s47 载荷方式）
        if len(block["grid"]) != 125 or len(model.elems) != 384:
            raise AssertionError(
                f"{case['name']}: T05 应与 s47 同款 125 角点 384 单元网格, "
                f"实际 {len(block['grid'])} 角点 {len(model.elems)} 单元")
        L += _nset_block("NFIX", z_plane_nodes(model, case["z0"]))
        L += _nset_block("NLOAD", z_plane_nodes(model, case["z1"]))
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
    nlgeom = case.get("nlgeom", False)
    tags = ["tet10", "element", "implicit",
            "nonlinear-static" if nlgeom else "linear-static",
            "single-element" if case["kind"] == "single" else "multi-element",
            "validation", case["group"]]
    if nlgeom:
        tags.append("tet10LG")
    return {
        "name": f"element_tet10_{name}",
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
                    "rtol": 1e-05 if nlgeom else 0.02,
                    "atol": 1e-08,
                },
                {
                    "baseline": f"./{stem}_abaqus_elements.csv",
                    "actual": f"./{stem}_elements.csv",
                    "type": "csv",
                    "rtol": 1e-05 if nlgeom else 0.02,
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
    tags = ["tet10", "element", "implicit",
            "nonlinear-static" if nlgeom else "linear-static",
            "single-element" if case["kind"] == "single" else "multi-element",
            "regression", case["group"]]
    if nlgeom:
        tags.append("tet10LG")
    solver_message = ("Nonlinear static solver completed." if nlgeom
                      else "Linear static solver completed.")
    return {
        "name": f"element_tet10_{name}",
        "description": case["desc"] + " 回归：已通过 Abaqus 验证后晋升，"
            "冻结 NovaFEA 输出（位移/单元 CSV）作数值回归；模型与验收标准同 "
            "implicit/element/tet10/validation_cases.json。",
        "tags": tags,
        "variables": {"python": "python", "solver": "../bin/Release/NovaFEA_app"},
        "execution": {
            "outputs": [f"{stem}.jsonc", f"{stem}.vtk",
                        f"{stem}_disp.csv", f"{stem}_elements.csv"],
            "steps": [
                {
                    "command": "{solver}",
                    "args": ["-s", f"{SUITE_REL}/{name}/import_export.nova"],
                    "timeout": 300 if nlgeom else 120,
                    "expected": {"output_contains": ["Application finished successfully"]},
                },
                {
                    "command": "{solver}",
                    "args": ["-i", f"{stem}.jsonc", "--output", f"{stem}.vtk",
                             "--output-csv", stem],
                    "timeout": 900 if nlgeom else 120,
                    "expected": {
                        "return_code": 0,
                        "output_contains": [
                            solver_message,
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
                    "baseline": f"baselines/novafea/element_tet10_{name}/{name}_disp.csv",
                    "type": "csv",
                    "rtol": 1e-05,
                    "atol": 1e-08,
                },
                {
                    "actual": f"{stem}_elements.csv",
                    "baseline": f"baselines/novafea/element_tet10_{name}/{name}_elements.csv",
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
    if case["kind"] == "single":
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
    print(f"配置 -> {config_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
