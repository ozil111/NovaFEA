#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 hex20（Abaqus C3D20）单元对标 validation 套件。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_hex20_element_cases.py          生成/覆盖全部用例
    python test_case/tools/gen_hex20_element_cases.py --check  只校验，不写入

输出（路径相对 test_case/）:
    implicit/element/hex20/<case>/<case>.inp
    implicit/element/hex20/<case>/import_export.nova
    implicit/element/hex20/validation_cases.json
    implicit/element/hex20/test_cases.json

回归注册说明:
    生成 validation 与 regression 两份配置。线性 29 例已通过 Abaqus 验证并
    晋升冻结基准；NLGEOM 变体（*_lg）在通过 Abaqus 验证后同样
    --promote-baseline 冻结基准并注册回归条目（参照
    gen_tet10_element_cases.py 的 render_regression_case）。

模型范围（对齐 Obsidian novafea20261113_开发hex20单元.md）:
    三维小变形线弹性单材料 C3D20，与 Abaqus 全流程对标（求解+提取 ->
    导入导出 -> NovaFEA 求解 -> disp/elements CSV 对比）。T00 类型识别与
    T09 非法几何待单元实现后再补。

八组用例（T01–T08，29 个线性小变形 + 29 个 NLGEOM 变体，升阶自 c3d8 套件）:
    T01 单单元单轴拉伸: 单位立方体沿 x 均匀拉伸（σ=100），受载面按二次
                        单元一致节点力分配（4 角点 -σ/12、4 边中点 σ/3），
                        内部保持均匀应力
    T02 单单元常应变 ×6: 全部 20 节点施加线性位移场（中点值=两端平均，
                        线性场在 C3D20 基下精确表示），6 个应变分量子例
    T03 刚体运动 ×6:    3 平移 + 3 无穷小转动（全体 20 节点全约束，
                        单元场用严格绝对容差）
    T04 非均匀变形:     ux=αyz（u 为 ηζ 双线性，在 C3D20 基下精确表示）
    T05 畸变单元 ×4:    仿射斜切/单节点翘曲 × 常应变/非均匀
                        （边中点取角点平均，二次映射与 c3d8 双线性映射不同，
                        以 Abaqus 同输入结果为参考）
    T06 多单元 patch test: 2×2×2 结构化网格升阶 C3D20（共享边中点合并，
                        扰动内部节点与中央列 ±10%），仅外边界节点
                        （角点+边中点）施加仿射位移场
    T07 面压力 ×7:      六个面分别加载 + 翘曲受载面（*DSLOAD；固定面
                        角点+边中点全固定）
    T08 弯曲网格序列 ×3: 悬臂梁长度方向 2/4/8 单元，根部（角点+边中点）
                        全固定，端部 4 角点节点各施加 y 向力 25（总 100）

NLGEOM 变体（*_lg，对齐 tet10 先例）:
    与线性用例同模型同载荷，*STEP 改为 NLGEOM=YES（jsonc 的 nlgeom 由
    AbaqusParser 解析 INP 自动写入）；tags 含 hex20LG，可用 --tag hex20LG
    单独运行。已通过 Abaqus 验证并 --promote-baseline 冻结基准，回归
    test_cases.json 同步注册 *_lg 条目。

hex8 -> hex20 升阶: 角点 + 12 边中点，Abaqus C3D20 局部顺序
    9-12  = 底面边 (1,2)(2,3)(3,4)(4,1)
    13-16 = 顶面边 (5,6)(6,7)(7,8)(8,5)
    17-20 = 竖向边 (1,5)(2,6)(3,7)(4,8)
多单元共享边中点按角点对去重合并。物理常量、畸变几何与位移场复用
gen_c3d8_element_cases.py；块体工具复用 gen_seg2seg_tie_suite.py。
所有用例确定性生成：同一用例表永远产生字节级相同的文件。
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pressure_tangent_cases as pressure  # noqa: E402
from gen_seg2seg_tie_suite import (  # noqa: E402
    Model, build_block, _elset_block, _nset_block, fmt, D,
)
from gen_c3d8_element_cases import (  # noqa: E402
    E0, NU, SIGMA, EPS_N, EPS_S, RBM_T, RBM_TH, ALPHA, P_LOAD, F_TIP,
    CUBE, SKEW, WARP, T07_FACES, T02_FIELDS, T03_FIELDS, NONUNIFORM,
    field_bnd, node_cload, _material_section, _common_tail, _surface_block,
    _HEX_SIGNS,
)

SUITE_REL = "implicit/element/hex20"
ELEM_TYPE = "C3D20"

# Abaqus C3D20 中边节点：局部角点标号 1..8 的边 -> 节点 9..20
HEX20_MID_EDGES = (
    (1, 2), (2, 3), (3, 4), (4, 1),    # 9-12 底面
    (5, 6), (6, 7), (7, 8), (8, 5),    # 13-16 顶面
    (1, 5), (2, 6), (3, 7), (4, 8),    # 17-20 竖向边
)

# 中边节点自然坐标（与 HEX20_MID_EDGES 一一对应；0 为边方向）
HEX20_MID_NATURAL = (
    (0, -1, -1), (1, 0, -1), (0, 1, -1), (-1, 0, -1),
    (0, -1, 1), (1, 0, 1), (0, 1, 1), (-1, 0, 1),
    (-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
)


def hex20_mid_label(a, b):
    """局部角点对 (a, b) 对应的中边节点局部标号（9..20）。"""
    for idx, (ea, eb) in enumerate(HEX20_MID_EDGES):
        if (a, b) in ((ea, eb), (eb, ea)):
            return 9 + idx
    raise AssertionError(f"非法角点边: ({a},{b})")


def raise_single_hex(nodes, conn):
    """单单元升阶：8 角点 + 12 边中点（角点平均）。

    nodes 为角点坐标（标号 1..8），conn 为该单元角点局部顺序。
    返回 (nodes20, conn20)：nodes20 标号 1..8 为原角点坐标，9..20 为
    HEX20_MID_EDGES 顺序的边中点；conn20 按 C3D20 局部顺序映射全局标号。
    """
    nodes20 = [tuple(p) for p in nodes]
    for a, b in HEX20_MID_EDGES:
        pa, pb = nodes[a - 1], nodes[b - 1]
        nodes20.append(((pa[0] + pb[0]) / 2.0,
                        (pa[1] + pb[1]) / 2.0,
                        (pa[2] + pb[2]) / 2.0))
    c1, c2, c3, c4, c5, c6, c7, c8 = conn
    conn20 = list(conn) + [
        hex20_mid_label(c1, c2), hex20_mid_label(c2, c3),
        hex20_mid_label(c3, c4), hex20_mid_label(c4, c1),
        hex20_mid_label(c5, c6), hex20_mid_label(c6, c7),
        hex20_mid_label(c7, c8), hex20_mid_label(c8, c5),
        hex20_mid_label(c1, c5), hex20_mid_label(c2, c6),
        hex20_mid_label(c3, c7), hex20_mid_label(c4, c8),
    ]
    return nodes20, conn20


def raise_block(model, block):
    """块体网格升阶：每个 C3D8 角点单元 -> C3D20，共享边中点去重合并。

    中点节点注册进 model（沿用其顺序编号）；返回 {eid: 20 节点连接}。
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

    conn20 = {}
    for eid in block["eids"]:
        _, etype, gids, _ = model.elem_of(eid)
        if etype != "C3D8R" or len(gids) != 8:
            raise AssertionError(f"单元 {eid}: 非 8 角点六面体角点单元")
        c1, c2, c3, c4, c5, c6, c7, c8 = gids
        conn20[eid] = list(gids) + [
            m(c1, c2), m(c2, c3), m(c3, c4), m(c4, c1),
            m(c5, c6), m(c6, c7), m(c7, c8), m(c8, c5),
            m(c1, c5), m(c2, c6), m(c3, c7), m(c4, c8),
        ]
    return conn20


# ---------------------------------------------------------------------------
# C3D20 二次映射自检：27 个 Gauss 点（Abaqus C3D20 全积分点数）detJ > 0
# ---------------------------------------------------------------------------
def _hex20_shape_derivs(xi, eta, zeta):
    """返回 20 个节点 (局部顺序) 的 (N, dN/dxi, dN/deta, dN/dzeta)。"""
    out = []
    for (a, b, c) in _HEX_SIGNS:
        g = (1 + a * xi) * (1 + b * eta) * (1 + c * zeta)
        f = a * xi + b * eta + c * zeta - 2.0
        N = 0.125 * g * f
        dxi = 0.125 * (a * (1 + b * eta) * (1 + c * zeta) * f + g * a)
        deta = 0.125 * (b * (1 + a * xi) * (1 + c * zeta) * f + g * b)
        dzeta = 0.125 * (c * (1 + a * xi) * (1 + b * eta) * f + g * c)
        out.append((N, dxi, deta, dzeta))
    for (a, b, c) in HEX20_MID_NATURAL:
        if a == 0:      # 沿 ξ 边
            N = 0.25 * (1 - xi * xi) * (1 + b * eta) * (1 + c * zeta)
            dxi = 0.25 * (-2 * xi) * (1 + b * eta) * (1 + c * zeta)
            deta = 0.25 * (1 - xi * xi) * b * (1 + c * zeta)
            dzeta = 0.25 * (1 - xi * xi) * (1 + b * eta) * c
        elif b == 0:    # 沿 η 边
            N = 0.25 * (1 + a * xi) * (1 - eta * eta) * (1 + c * zeta)
            dxi = 0.25 * a * (1 - eta * eta) * (1 + c * zeta)
            deta = 0.25 * (1 + a * xi) * (-2 * eta) * (1 + c * zeta)
            dzeta = 0.25 * (1 + a * xi) * (1 - eta * eta) * c
        else:           # 沿 ζ 边
            N = 0.25 * (1 + a * xi) * (1 + b * eta) * (1 - zeta * zeta)
            dxi = 0.25 * a * (1 + b * eta) * (1 - zeta * zeta)
            deta = 0.25 * (1 + a * xi) * b * (1 - zeta * zeta)
            dzeta = 0.25 * (1 + a * xi) * (1 + b * eta) * (-2 * zeta)
        out.append((N, dxi, deta, dzeta))
    return out


def hex20_detj_at(nodes20, conn20, xi, eta, zeta):
    """按 C3D20 节点顺序计算给定积分点处的 Jacobian 行列式。

    nodes20 为全局节点坐标表（标号即下标+1），conn20 为该单元 20 节点连接。
    """
    J = [[0.0] * 3 for _ in range(3)]
    for (N, dxi, deta, dzeta), gid in zip(_hex20_shape_derivs(xi, eta, zeta),
                                          conn20):
        x, y, z = nodes20[gid - 1]
        for r, dN in enumerate((dxi, deta, dzeta)):
            J[r][0] += dN * x
            J[r][1] += dN * y
            J[r][2] += dN * z
    return (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
            - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
            + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))


def assert_valid_hex20(nodes20, conn20, name):
    """自检：27 个 Gauss 点处 detJ 必须为正。"""
    g = math.sqrt(3.0 / 5.0)
    worst = min(hex20_detj_at(nodes20, conn20, xi, eta, zeta)
                for xi in (-g, 0.0, g)
                for eta in (-g, 0.0, g)
                for zeta in (-g, 0.0, g))
    if worst <= 0.0:
        raise AssertionError(f"{name}: 二次映射积分点 detJ 非正 ({worst})")


# ---------------------------------------------------------------------------
# 预升阶几何（单单元用例全部基于单位立方体的三种变体）
# ---------------------------------------------------------------------------
CUBE20, CUBE20_CONN = raise_single_hex(CUBE, (1, 2, 3, 4, 5, 6, 7, 8))
SKEW20, SKEW20_CONN = raise_single_hex(SKEW, (1, 2, 3, 4, 5, 6, 7, 8))
WARP20, WARP20_CONN = raise_single_hex(WARP, (1, 2, 3, 4, 5, 6, 7, 8))

# T01 一致节点力（单位受载面）：二次面一致分配 角点 -σ/12、边中点 σ/3
_T01_MIDS = tuple(hex20_mid_label(a, b) for a, b in ((2, 3), (6, 7), (2, 6), (3, 7)))
T01_CLOAD = node_cload(
    [(n, 1, -SIGMA / 12.0) for n in (2, 3, 6, 7)]
    + [(n, 1, SIGMA / 3.0) for n in _T01_MIDS])

# T01 分布约束：解析单轴场 u=(εx, -νεy, -νεz) 在这些约束分量上恰为零，
# 不引入扰动反力（点支撑会激发二次单元可表达的局部病态场）。
_T01_X0 = (1, 4, 5, 8) + tuple(hex20_mid_label(a, b) for a, b in ((4, 1), (8, 4), (5, 8), (1, 5)))
_T01_Y0 = (1, 2, 5, 6) + tuple(hex20_mid_label(a, b) for a, b in ((1, 2), (5, 6), (1, 5), (2, 6)))
_T01_Z0 = (1, 2, 3, 4) + tuple(hex20_mid_label(a, b) for a, b in ((1, 2), (2, 3), (3, 4), (4, 1)))
T01_BND = ([f"{n},1,1,0.0" for n in _T01_X0]
           + [f"{n},2,2,0.0" for n in _T01_Y0]
           + [f"{n},3,3,0.0" for n in _T01_Z0])

# T07 固定面（对面）的边中点：固定角点集均为面循环顺序
T07_FIX_MIDS = {
    key: tuple(hex20_mid_label(cycle[i], cycle[(i + 1) % 4])
               for i in range(4))
    for (key, _label, cycle) in T07_FACES
}


# ---------------------------------------------------------------------------
# 用例表（T01–T08，29 个线性小变形）
# ---------------------------------------------------------------------------
def S(name, group, desc, nodes20, conn20, bnd=None, cload=None,
      surface=None, dload=None, elem_atol=None):
    return dict(kind="single", name=name, group=group, desc=desc,
                nodes20=nodes20, conn20=conn20, bnd=bnd or [],
                cload=cload or [], surface=surface, dload=dload or [],
                elem_atol=elem_atol)


def BK(name, group, desc, spec, z0, z1):
    return dict(kind="block", name=name, group=group, desc=desc,
                spec=spec, z0=z0, z1=z1)


CASES = [
    # ---------------- T01 单轴拉伸 ----------------
    S("t01_uniaxial", "t01",
      "T01 单单元单轴拉伸：单位立方体 TYPE=C3D20 沿 x 均匀拉伸（σ=100，横向"
      "自由）；受载面按二次单元一致节点力分配（4 角点 -σ/12、4 边中点 σ/3）；"
      "约束取分布形式（u1=0 于 x=0 面全部节点、u2=0 于 y=0 节点、u3=0 于 "
      "z=0 节点），解析场在约束分量上为零、支反力与载荷一致等价，均匀应力"
      "场为精确解；检验泊松收缩、轴向位移与解析解一致。",
      CUBE20, CUBE20_CONN,
      bnd=T01_BND,
      cload=T01_CLOAD),

    # ---------------- T02 单单元常应变（全约束） ----------------
    S("t02_e11", "t02",
      "T02 单单元常应变 e11：单位立方体全部 20 节点施加线性位移场 u=1e-3·x"
      "（中点值=两端平均，全约束）；检验应变恢复与材料矩阵在 27 个积分点"
      "均为常量。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T02_FIELDS["e11"])),
    S("t02_e22", "t02",
      "T02 单单元常应变 e22：线性位移场 v=1e-3·y（全部 20 节点，全约束）。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T02_FIELDS["e22"])),
    S("t02_e33", "t02",
      "T02 单单元常应变 e33：线性位移场 w=1e-3·z（全部 20 节点，全约束）。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T02_FIELDS["e33"])),
    S("t02_e12", "t02",
      "T02 单单元常应变 e12：线性位移场 u=5e-4·y、v=5e-4·x（γxy=1e-3，"
      "全部 20 节点，全约束）；检验剪应变系数与输出顺序。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T02_FIELDS["e12"])),
    S("t02_e13", "t02",
      "T02 单单元常应变 e13：线性位移场 u=5e-4·z、w=5e-4·x（γxz=1e-3，"
      "全部 20 节点，全约束）。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T02_FIELDS["e13"])),
    S("t02_e23", "t02",
      "T02 单单元常应变 e23：线性位移场 v=5e-4·z、w=5e-4·y（γyz=1e-3，"
      "全部 20 节点，全约束）。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T02_FIELDS["e23"])),

    # ---------------- T03 刚体运动（近零场，严格绝对容差） ----------------
    S("t03_rbm_tx", "t03",
      "T03 刚体运动 x 平移：全体 20 节点施加 u1=1e-3（全约束）；应变、应力、"
      "内力近零，刚度矩阵满足刚体零模态。单元场用严格绝对容差（atol=1e-10）。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T03_FIELDS["rbm_tx"]),
      elem_atol=1e-10),
    S("t03_rbm_ty", "t03",
      "T03 刚体运动 y 平移：全体 20 节点施加 u2=1e-3（全约束）；单元场近零。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T03_FIELDS["rbm_ty"]),
      elem_atol=1e-10),
    S("t03_rbm_tz", "t03",
      "T03 刚体运动 z 平移：全体 20 节点施加 u3=1e-3（全约束）；单元场近零。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T03_FIELDS["rbm_tz"]),
      elem_atol=1e-10),
    S("t03_rbm_rx", "t03",
      "T03 刚体运动 绕 x 无穷小转动：u=(0,-θz,θy)，θ=1e-3（全部 20 节点，"
      "全约束）；检验小应变度量下刚体转动不产生应变。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T03_FIELDS["rbm_rx"]),
      elem_atol=1e-10),
    S("t03_rbm_ry", "t03",
      "T03 刚体运动 绕 y 无穷小转动：u=(θz,0,-θx)，θ=1e-3（全部 20 节点，"
      "全约束）。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T03_FIELDS["rbm_ry"]),
      elem_atol=1e-10),
    S("t03_rbm_rz", "t03",
      "T03 刚体运动 绕 z 无穷小转动：u=(-θy,θx,0)，θ=1e-3（全部 20 节点，"
      "全约束）。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, T03_FIELDS["rbm_rz"]),
      elem_atol=1e-10),

    # ---------------- T04 非均匀变形 ----------------
    S("t04_nonuniform", "t04",
      "T04 非均匀变形：单位立方体全部 20 节点施加 u1=1e-3·yz、u2=u3=0"
      "（全约束；ηζ 双线性场在 C3D20 基下精确表示）；27 个积分点剪应变随"
      "位置变化（γxy∝z、γxz∝y），应变能非零，排除误用中心单点积分。",
      CUBE20, CUBE20_CONN, bnd=field_bnd(CUBE20, NONUNIFORM)),

    # ---------------- T05 畸变单元 ----------------
    S("t05_e11_skew", "t05",
      "T05 畸变单元 仿射斜切+常应变：斜切立方体（x+=0.3y，detJ≡1）升阶 "
      "C3D20（直边边中点），施加 u=1e-3·x（全部 20 节点，全约束）；"
      "检验坐标变换下常应变保持。",
      SKEW20, SKEW20_CONN, bnd=field_bnd(SKEW20, T02_FIELDS["e11"])),
    S("t05_e11_warp", "t05",
      "T05 畸变单元 单节点翘曲+常应变：节点 8 内移 (0.25,0.75,0.9) 的立方体"
      "升阶 C3D20（边中点取角点平均），施加 u=1e-3·x（全部 20 节点，全约束）；"
      "二次映射 Jacobian 非常量，积分点场以 Abaqus 为参考。",
      WARP20, WARP20_CONN, bnd=field_bnd(WARP20, T02_FIELDS["e11"])),
    S("t05_nonuniform_skew", "t05",
      "T05 畸变单元 仿射斜切+非均匀：斜切立方体升阶 C3D20，施加 u1=1e-3·yz"
      "（全部 20 节点，全约束）；检验非常量场在畸变 Jacobian 下的积分点恢复。",
      SKEW20, SKEW20_CONN, bnd=field_bnd(SKEW20, NONUNIFORM)),
    S("t05_nonuniform_warp", "t05",
      "T05 畸变单元 单节点翘曲+非均匀：翘曲立方体升阶 C3D20，施加 u1=1e-3·yz"
      "（全部 20 节点，全约束）。",
      WARP20, WARP20_CONN, bnd=field_bnd(WARP20, NONUNIFORM)),

    # ---------------- T06 多单元 patch test ----------------
    BK("t06_patch", "t06",
       "T06 多单元 patch test：2×2×2 结构化网格（8 个 C3D20，共享边中点合并，"
       "扰动内部节点与中央列 ±10% 单元尺寸），仅外边界节点（角点+边中点）"
       "施加仿射位移场（ε11=1e-3+γ12=1e-3）；自由内部节点恢复解析位移，"
       "所有单元保持常应变、常应力。",
       D(2, 2, 2, jitter=0.1, seed=7), 0.0, 1.0),

    # ---------------- T07 面压力 ----------------
] + [
    S(f"t07_dload_{key}", "t07",
      f"T07 面压力 {label}：单位立方体 TYPE=C3D20 经 *DSLOAD 在 {label} 面"
      f"施加均布压力 P=100，对面（角点+边中点）全固定；检验压力方向、面编号"
      f"与一致节点力。",
      CUBE20, CUBE20_CONN,
      surface=label, dload=[f"LOADSURF,P,{fmt(P_LOAD)}"])
    for (key, label, _clamp) in T07_FACES
] + [
    S("t07_dload_warp", "t07",
      "T07 面压力 翘曲受载面：节点 8 内移的翘曲立方体升阶 C3D20，S2 顶面"
      "施加均布压力 P=100，底面（角点+边中点）全固定；检验翘曲面上一致节点力"
      "的计算（对照 Abaqus）。",
      WARP20, WARP20_CONN,
      bnd=None, cload=None,
      surface="S2", dload=[f"LOADSURF,P,{fmt(P_LOAD)}"]),

    # ---------------- T08 弯曲网格序列 ----------------
    BK("t08_bend_l2", "t08",
       "T08 弯曲网格序列 粗网格：8×1×1 悬臂梁（L=8，截面 1×1）长度方向 2 个 "
       "C3D20 单元（共享边中点合并），根部全固定，端部 4 角点节点各施加 "
       "y 向力 25（总 100）；同网格对照 Abaqus C3D20，观察位移和能量收敛"
       "（后续与 l4/l8 比较）。",
       D(2, 1, 1, Lx=8.0, Ly=1.0), 0.0, 1.0),
    BK("t08_bend_l4", "t08",
       "T08 弯曲网格序列 中网格：同悬臂梁长度方向 4 个 C3D20 单元；"
       "同网格对照 Abaqus C3D20。",
       D(4, 1, 1, Lx=8.0, Ly=1.0), 0.0, 1.0),
    BK("t08_bend_l8", "t08",
       "T08 弯曲网格序列 细网格：同悬臂梁长度方向 8 个 C3D20 单元；"
       "同网格对照 Abaqus C3D20，三级网格观察收敛趋势与剪切自锁程度。",
       D(8, 1, 1, Lx=8.0, Ly=1.0), 0.0, 1.0),
]

# T07 面压力用例补全：固定面 = 加载面对面的角点 + 边中点
for _case in CASES:
    if _case["group"] != "t07" or _case["kind"] != "single":
        continue
    if _case["name"] == "t07_dload_warp":
        _clamp, _mids = (1, 2, 3, 4), T07_FIX_MIDS["s2"]
    else:
        _key = _case["name"].replace("t07_dload_", "")
        _clamp = next(c for (k, _l, c) in T07_FACES if k == _key)
        _mids = T07_FIX_MIDS[_key]
    _case["nsets"] = [("NFIX", list(_clamp) + list(_mids))]
    _case["bnd"] = ["NFIX,1,3,0.0"]


# ---------------------------------------------------------------------------
# NLGEOM 变体（*_lg）
# ---------------------------------------------------------------------------
def _lg_variant(case):
    """NLGEOM 大变形变体：同原用例模型与载荷，*STEP 改为 NLGEOM=YES。"""
    out = dict(case)
    out["name"] = case["name"] + "_lg"
    out["desc"] = (f"LG(NLGEOM) 变体：同 {case['name']} 模型与载荷，"
                   "*STEP 开启 NLGEOM=YES；检验 hex20 几何非线性路径。")
    out["nlgeom"] = True
    return out


ALL_CASES = CASES + [_lg_variant(case) for case in CASES]


# ---------------------------------------------------------------------------
# INP 渲染
# ---------------------------------------------------------------------------
def _elem_lines(eid, conn20):
    """Abaqus 数据行每行最多 16 项：C3D20 拆为 单元号+15 节点 / 续行 5 节点。"""
    if len(conn20) != 20:
        raise AssertionError(f"单元 {eid}: C3D20 应为 20 节点, 实际 {len(conn20)}")
    first = ",".join(str(g) for g in ([eid] + list(conn20[:15])))
    second = ",".join(str(g) for g in conn20[15:])
    return [first + ",", second]


def _patch_boundary(model):
    """T06：外边界节点（角点+边中点）施加仿射位移场（逐 DOF 含零），内部自由。"""
    bnd = []
    boundary = _box_boundary(model)
    for gid in boundary:
        x, y, z = model.nodes[gid]
        for dof, val in zip((1, 2, 3), (EPS_N * x + EPS_S * y, EPS_S * x, 0.0)):
            bnd.append(f"{gid},{dof},{dof},{fmt(val)}")
    return bnd


def _box_boundary(model, eps=1e-9):
    """单位盒 [0,1]^3 边界面上的全部节点（角点+边中点），按标号排序。"""
    return sorted(g for g, (x, y, z) in model.nodes.items()
                  if abs(x) <= eps or abs(x - 1.0) <= eps
                  or abs(y) <= eps or abs(y - 1.0) <= eps
                  or abs(z) <= eps or abs(z - 1.0) <= eps)


def _beam_loads(model, spec, block):
    """T08：根部 i=0 面（x=-Lx/2）角点+边中点全固定，端部 4 角点 y 向力。"""
    lx = spec.get("Lx", 1.0)
    root = sorted(g for g, (x, _y, _z) in model.nodes.items()
                  if abs(x + lx / 2.0) <= 1e-9)
    nx, ny, nz = spec["div"]
    grid = block["grid"]
    tip = [grid[(nx, j, k)] for k in range(nz + 1) for j in range(ny + 1)]
    if not root or not tip:
        raise AssertionError("T08: 根部/端部节点集为空")
    bnd = ["NFIX,1,3,0.0"]
    cload = node_cload([(g, 2, F_TIP) for g in tip])
    return [("NFIX", root), ("NLOAD", tip)], bnd, cload


def _hex20_common_tail(bnd, cload, dload, nlgeom=False):
    """同 _common_tail，但在 PRESELECT 输出后追加显式 EVOL 请求。

    `*OUTPUT, FIELD, VARIABLE = PRESELECT` 不含 EVOL（整单元变量需显式
    请求），否则 Abaqus 提取的 elements.csv 缺 EVOL 行，与 NovaFEA 导出
    行数不一致（见 hex8 套件 efac5cb 的同类补丁）。
    """
    L = list(_common_tail(bnd, cload, dload))
    if nlgeom:
        L[0] = "*STEP, NAME = Step-1, NLGEOM = YES"
    pos = L.index("*OUTPUT, HISTORY, VARIABLE = PRESELECT")
    L[pos:pos] = ["*OUTPUT, FIELD", "*ELEMENT OUTPUT", "EVOL"]
    return L


def render_single_inp(case):
    L = ["*HEADING",
         f"element hex20 suite: {case['name']}",
         f"** {case['desc']}",
         "*NODE"]
    for gid, p in enumerate(case["nodes20"], start=1):
        L.append(f"{gid},{fmt(p[0])},{fmt(p[1])},{fmt(p[2])}")
    L.append(f"*ELEMENT, TYPE={ELEM_TYPE}")
    L += _elem_lines(1, case["conn20"])
    L += _elset_block("EALL", [1])
    if case["surface"]:
        L += _surface_block(case["surface"])
    for name, ids in case.get("nsets", []):
        L += _nset_block(name, list(ids))
    L += _material_section()
    L += _hex20_common_tail(case["bnd"], case["cload"], case["dload"],
                            case.get("nlgeom", False))
    return "\n".join(L) + "\n"


def render_block_inp(case):
    model = Model()
    block = build_block(model, case["spec"], case["z0"], case["z1"], "EALL")
    conn20 = raise_block(model, block)

    L = ["*HEADING",
         f"element hex20 suite: {case['name']}",
         f"** {case['desc']}",
         "*NODE"]
    for gid in sorted(model.nodes):
        x, y, z = model.nodes[gid]
        L.append(f"{gid},{fmt(x)},{fmt(y)},{fmt(z)}")
    L.append(f"*ELEMENT, TYPE={ELEM_TYPE}")
    for eid, _, _, _ in model.elems:
        L += _elem_lines(eid, conn20[eid])
    L += _elset_block("EALL", [e[0] for e in model.elems])

    cload = []
    if case["name"] == "t06_patch":
        boundary = set(_box_boundary(model))
        internal = [g for g in model.nodes if g not in boundary]
        if not internal:
            raise AssertionError(f"{case['name']}: patch test 内部自由节点为空")
        bnd = _patch_boundary(model)
    else:
        nsets, bnd, cload = _beam_loads(model, case["spec"], block)
        for name, ids in nsets:
            L += _nset_block(name, ids)

    L += _material_section()
    L += _hex20_common_tail(bnd, cload, [], case.get("nlgeom", False))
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
    tags = ["hex20", "element", "implicit",
            "nonlinear-static" if nlgeom else "linear-static",
            "single-element" if case["kind"] == "single" else "multi-element",
            "validation", case["group"]]
    if nlgeom:
        tags.append("hex20LG")
    return {
        "name": f"element_hex20_{name}",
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
                    "rtol": 1e-5,
                    "atol": 1e-08,
                },
                {
                    "baseline": f"./{stem}_abaqus_elements.csv",
                    "actual": f"./{stem}_elements.csv",
                    "type": "csv",
                    "rtol": 1e-5,
                    "atol": case.get("elem_atol") or 0.01,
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
    tags = ["hex20", "element", "implicit",
            "nonlinear-static" if nlgeom else "linear-static",
            "single-element" if case["kind"] == "single" else "multi-element",
            "regression", case["group"]]
    if nlgeom:
        tags.append("hex20LG")
    solver_messages = (["Nonlinear static solver completed."] if nlgeom else [])
    return {
        "name": f"element_hex20_{name}",
        "description": case["desc"] + " Abaqus 全流程（求解+提取）与 NovaFEA "
            "输出对比。 回归：已通过 Abaqus 验证后晋升，冻结 NovaFEA 输出"
            "（位移/单元 CSV）作数值回归；模型与验收标准同 "
            "implicit/element/hex20/validation_cases.json。",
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
                    "timeout": 900 if nlgeom else 300,
                    "expected": {
                        "return_code": 0,
                        "output_contains": [
                            *solver_messages,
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
                    "baseline": f"baselines/novafea/element_hex20_{name}/{name}_disp.csv",
                    "type": "csv",
                    "rtol": 1e-05,
                    "atol": 1e-08,
                },
                {
                    "actual": f"{stem}_elements.csv",
                    "baseline": f"baselines/novafea/element_hex20_{name}/{name}_elements.csv",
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
        assert_valid_hex20(case["nodes20"], case["conn20"], case["name"])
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
    source = next(c for c in ALL_CASES if c["name"] == pressure.DEFAULT)
    for case in [*ALL_CASES, dict(source, name=pressure.UNSYMM)]:
        inp, nova, entry, regression = generate_case(case)
        if case["name"] == pressure.UNSYMM:
            inp = inp.replace("NLGEOM = YES", "NLGEOM = YES, UNSYMM=YES")
        if case["name"] in (pressure.DEFAULT, pressure.UNSYMM):
            entry["execution"]["steps"][0]["args"] += ["--element-fields", "S,LE,EVOL"]
            pressure.configure(entry, "C3D20", case["name"])
            regression["tags"].append("pressure_tangent")
            regression["execution"]["steps"][-1]["expected"]["output_contains"].append(
                "Increment 1 converged in 1 iteration(s).")
            if case["name"] == pressure.UNSYMM:
                regression["description"] = entry["description"] + " 回归：已通过 Abaqus 验证后晋升，冻结 NovaFEA 输出（位移/单元 CSV）作数值回归；模型与验收标准同 implicit/element/hex20/validation_cases.json。"
        regression_entries.append(regression)
        entries.append(entry)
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
            {"test_cases": entries}, ensure_ascii=False, indent=2).replace("1e-05", "1e-5") + "\n",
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
        print(f"check 通过: {len(entries)} 个用例与配置一致")
        return 0
    print(f"生成 {len(entries)} 个用例 -> {suite_dir}")
    for fname in configs:
        print(f"配置 -> {suite_dir / fname}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
