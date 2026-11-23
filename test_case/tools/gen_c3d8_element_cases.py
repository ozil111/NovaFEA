#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 c3d8（Abaqus C3D8 全积分）单元对标 validation 套件。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_c3d8_element_cases.py    生成/覆盖全部用例
    python test_case/tools/gen_c3d8_element_cases.py --check
                                                       只校验生成物一致，不写入
    python test_case/tools/gen_c3d8_element_cases.py --derive-export-baseline <solver>
                                                       额外运行求解器导出 T00 两个模型
                                                       的 INP，固化导出类型基线
                                                       （t00_type_c3d8 期望 TYPE=C3D8，
                                                       t00_type_c3d8r 期望 TYPE=C3D8R）。

输出（路径相对 test_case/）:
    implicit/element/c3d8/<case>/<case>.inp
    implicit/element/c3d8/<case>/import_export.nova
    implicit/element/c3d8/validation_cases.json
    （--derive-export-baseline 时另写 implicit/element/c3d8/t00_*/<case>_expected_export.inp，
     该基线来自当前求解器导出结果，不参与 --check 校验）

回归注册说明:
    本轮只生成 validation 配置（TDD 红灯：C3D8 全积分刚度/内力/8 积分点输出
    尚未实现，这些用例应当失败）。实现完成、Abaqus 验证全绿并通过
    --promote-baseline 晋升之前，需要为本套件补 test_cases.json 回归条目
    （promote 按用例名匹配同名回归条目）并挂入根 test_cases.json——参照
    gen_tet4_element_cases.py 的 render_regression_case。

模型范围（对齐 Obsidian novafea20261103_开发c3d8单元.md 的 T00–T09 计划）:
    三维小变形线弹性单材料 C3D8 全积分，与 Abaqus 全流程对标（求解+提取 ->
    导入导出 -> NovaFEA 求解 -> disp/elements CSV 对比）。

    T00 类型识别（C3D8 与 C3D8R 各一，后者为对照；含导出 INP 类型文本比较）
    T01 单轴拉伸（仅消除刚体运动，无沙漏固定补丁）
    T02 单单元常应变 ×6（全约束线性位移场）
    T03 刚体运动 ×6（3 平移 + 3 无穷小转动；单元场用严格绝对容差）
    T04 非均匀变形（ux=αyz，8 积分点剪应变随位置变化）
    T05 畸变单元 ×4（常应变/非均匀 × 仿射斜切/单节点翘曲）
    T06 多单元 patch test（2×2×2 扰动内部节点，边界仿射位移）
    T07 面压力 ×7（六个面分别加载 + 翘曲受载面，*DSLOAD）
    T08 弯曲网格序列 ×3（悬臂梁长度方向 2/4/8 单元，观察收敛）
    T09 非法几何 ×2（退化单元 / 负 Jacobian；仅 NovaFEA，断言求解器显式
        失败返回码 1 并报告单元编号——不允许成功退出或输出 NaN）

网格构建与 INP 渲染约定复用 gen_seg2seg_tie_suite.py（结构化块体、显式
*ELSET 块——NovaFEA 解析器不注册 *ELEMENT 的 ELSET= 参数）。所有用例
确定性生成：同一用例表永远产生字节级相同的文件。
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_seg2seg_tie_suite import (  # noqa: E402
    Model, build_block, _elset_block, _nset_block, fmt, D,
)

# ---------------------------------------------------------------------------
# 物理与建模常量
# ---------------------------------------------------------------------------
E0 = 2.1e7          # 弹性模量（同 tet4/c3d8r 套件 MAT-1）
NU = 0.3
SIGMA = 100.0       # T00/T01 均匀拉伸面力 -> 每节点 25
EPS_N = 1.0e-3      # T02 正应变幅值
EPS_S = 5.0e-4      # T02 剪应变对称分量幅值（工程剪应变 1e-3）
RBM_T = 1.0e-3      # T03 平移幅值
RBM_TH = 1.0e-3     # T03 无穷小转动幅值
ALPHA = 1.0e-3      # T04 非均匀场系数（ux=αyz）
P_LOAD = 100.0      # T07 面压力
F_TIP = 25.0        # T08 悬臂端每个节点 y 向力（总 100）

SUITE_REL = "implicit/element/c3d8"

# 单位立方体（Abaqus C3D8 节点顺序：底面逆时针，顶面同序）
CUBE = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0))
CUBE_CONN = (1, 2, 3, 4, 5, 6, 7, 8)

# T05 仿射斜切立方体（x += 0.3y，体积不变、detJ=1 的常 Jacobian 畸变）
SKEW = tuple((x + 0.3 * y, y, z) for (x, y, z) in CUBE)

# T05/T07 单节点翘曲立方体（节点 8 内移，detJ 在 8 个积分点均为正）
WARP = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.25, 0.75, 0.9))

# T07 六个面（Abaqus 面标签与对面固定节点集）
T07_FACES = (
    ("s1", "S1", (5, 6, 7, 8)),   # 加载 z=0 底面，固定 z=1 顶面
    ("s2", "S2", (1, 2, 3, 4)),   # 加载 z=1 顶面，固定 z=0 底面
    ("s3", "S3", (3, 4, 8, 7)),   # 加载 y=0 面，固定 y=1 面
    ("s4", "S4", (4, 1, 5, 8)),   # 加载 x=1 面，固定 x=0 面
    ("s5", "S5", (1, 2, 6, 5)),   # 加载 y=1 面，固定 y=0 面
    ("s6", "S6", (2, 3, 7, 6)),   # 加载 x=0 面，固定 x=1 面
)

# T09 负 Jacobian：交换每个参数面内的 η 节点对（2↔4、6↔8）。
# 映射变为 x=(1+η)/2, y=(1+ξ)/2, z=(1+ζ)/2，J 的 ξ-η 块为
# [[0,1/2],[1/2,0]]，手性翻转，所有积分点 detJ=-1/8<0。
# 注：整体反转 (8,7,...,1) 是刚体旋转重排（detJ=+1/8），几何合法，不能用于本用例。
NEG_J_CONN = (1, 4, 3, 2, 5, 8, 7, 6)

# T09 退化单元：ξ 方向整体坍缩（节点 2 与 1、3 与 4、6 与 5、7 与 8 重合，
# 所有 x≡0），六面体退化为 y-z 平面内的四边形，零体积，所有积分点 detJ≡0。
DEGENERATE = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0),
              (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (0.0, 1.0, 1.0))


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
_HEX_SIGNS = ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
              (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))


def hex_detj_at(nodes, xi, eta, zeta):
    """按 C3D8 节点顺序计算给定积分点处的 Jacobian 行列式。"""
    J = [[0.0] * 3 for _ in range(3)]
    for (sx, sy, sz), (x, y, z) in zip(_HEX_SIGNS, nodes):
        dxi = 0.125 * sx * (1 + sy * eta) * (1 + sz * zeta)
        deta = 0.125 * sy * (1 + sx * xi) * (1 + sz * zeta)
        dzeta = 0.125 * sz * (1 + sx * xi) * (1 + sy * eta)
        J[0][0] += dxi * x
        J[0][1] += dxi * y
        J[0][2] += dxi * z
        J[1][0] += deta * x
        J[1][1] += deta * y
        J[1][2] += deta * z
        J[2][0] += dzeta * x
        J[2][1] += dzeta * y
        J[2][2] += dzeta * z
    return (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
            - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
            + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))


def assert_valid_hex(nodes, conn, name):
    """自检：8 个 Gauss 点处 detJ 必须为正（T09 非法几何用例除外）。"""
    g = 1.0 / math.sqrt(3.0)
    ordered = [nodes[c - 1] for c in conn]
    worst = min(hex_detj_at(ordered, xi, eta, zeta)
                for xi in (-g, g) for eta in (-g, g) for zeta in (-g, g))
    if worst <= 0.0:
        raise AssertionError(f"{name}: 积分点 detJ 非正 ({worst})")


def field_bnd(nodes, ufn):
    """全指定位移场渲染：逐节点逐 DOF 显式写出（含零值）。"""
    lines = []
    for n, (x, y, z) in enumerate(nodes, start=1):
        for dof, val in zip((1, 2, 3), ufn(x, y, z)):
            lines.append(f"{n},{dof},{dof},{fmt(val)}")
    return lines


def node_cload(entries):
    """[(节点, 分量, 值)] 渲染 *CLOAD 数据行。"""
    return [f"{n},{dof},{fmt(val)}" for (n, dof, val) in entries]


# T02 六个常应变模式（工程剪应变 1e-3 对称拆分）
T02_FIELDS = {
    "e11": lambda x, y, z: (EPS_N * x, 0.0, 0.0),
    "e22": lambda x, y, z: (0.0, EPS_N * y, 0.0),
    "e33": lambda x, y, z: (0.0, 0.0, EPS_N * z),
    "e12": lambda x, y, z: (EPS_S * y, EPS_S * x, 0.0),
    "e13": lambda x, y, z: (EPS_S * z, 0.0, EPS_S * x),
    "e23": lambda x, y, z: (0.0, EPS_S * z, EPS_S * y),
}

# T03 刚体运动位移场（绕过原点的轴）
T03_FIELDS = {
    "rbm_tx": lambda x, y, z: (RBM_T, 0.0, 0.0),
    "rbm_ty": lambda x, y, z: (0.0, RBM_T, 0.0),
    "rbm_tz": lambda x, y, z: (0.0, 0.0, RBM_T),
    "rbm_rx": lambda x, y, z: (0.0, -RBM_TH * z, RBM_TH * y),
    "rbm_ry": lambda x, y, z: (RBM_TH * z, 0.0, -RBM_TH * x),
    "rbm_rz": lambda x, y, z: (-RBM_TH * y, RBM_TH * x, 0.0),
}

NONUNIFORM = lambda x, y, z: (ALPHA * y * z, 0.0, 0.0)  # noqa: E731


# ---------------------------------------------------------------------------
# 用例表
# ---------------------------------------------------------------------------
def S(name, group, desc, nodes, conn=CUBE_CONN, elem_type="C3D8",
      nsets=None, bnd=None, cload=None, surface=None, dload=None,
      export=False, elem_atol=None, expect_failure=False, skip_detj=False):
    return dict(kind="single", name=name, group=group, desc=desc,
                nodes=nodes, conn=conn, elem_type=elem_type,
                nsets=nsets or [], bnd=bnd or [], cload=cload or [],
                surface=surface, dload=dload or [], export=export,
                elem_atol=elem_atol, expect_failure=expect_failure,
                skip_detj=skip_detj)


def BK(name, group, desc, spec, z0, z1):
    return dict(kind="block", name=name, group=group, desc=desc,
                spec=spec, z0=z0, z1=z1)


# T00/T01 均匀拉伸：每个受载面节点分担面力（平直双线性面 -> 恰为 1/4）
_NLOAD_QUARTER = SIGMA / 4.0

CASES = [
    # ---------------- T00 单元类型识别 ----------------
    S("t00_type_c3d8", "t00",
      "T00 单元类型识别 C3D8：单位立方体 TYPE=C3D8 沿 y 单轴拉伸（横向自由，"
      "仅消除刚体运动+沙漏模态）；检验导入分派、导出 INP 类型保持 C3D8、"
      "单元应力应变各 8 个积分点。",
      CUBE, elem_type="C3D8", export=True,
      nsets=[("NFIX", [1, 2, 5, 6]), ("NLOAD", [3, 4, 7, 8])],
      bnd=["NFIX,2,2,0.0", "5,1,1,0.0", "2,3,3,0.0", "1,1,1,0.0"],
      cload=node_cload([(n, 2, _NLOAD_QUARTER) for n in (3, 4, 7, 8)])),
    S("t00_type_c3d8r", "t00",
      "T00 单元类型识别 C3D8R 对照：同一立方体 TYPE=C3D8R（沿用 c3d8r_im_t01 "
      "已验证的约束方案，含 hgfix 沙漏固定）；C3D8R 应保持缩减积分行为"
      "（1 个积分点）且导出类型保持 C3D8R——本套件的绿灯对照。",
      CUBE, elem_type="C3D8R", export=True,
      nsets=[("NFIX", [1, 2, 5, 6]), ("NLOAD", [3, 4, 7, 8])],
      bnd=["NFIX,2,2,0.0", "5,1,1,0.0", "2,3,3,0.0", "1,1,1,0.0"],
      cload=node_cload([(n, 2, _NLOAD_QUARTER) for n in (3, 4, 7, 8)])),

    # ---------------- T01 单轴拉伸 ----------------
    S("t01_uniaxial", "t01",
      "T01 单单元单轴拉伸：单位立方体 TYPE=C3D8 沿 x 均匀拉伸（σ=100，横向"
      "自由），仅 6 个刚体运动约束（全部与解析解一致、无偏置；全积分无沙漏，"
      "不需要 C3D8R 的 hgfix 补丁）；检验泊松收缩、轴向位移与解析解一致。",
      CUBE,
      bnd=["1,1,3,0.0", "2,2,2,0.0", "2,3,3,0.0", "4,3,3,0.0"],
      cload=node_cload([(n, 1, _NLOAD_QUARTER) for n in (2, 3, 6, 7)])),

    # ---------------- T02 单单元常应变（全约束） ----------------
    S("t02_e11", "t02",
      "T02 单单元常应变 e11：单位立方体四节点施加线性位移场 u=1e-3·x（全约束）；"
      "检验应变恢复与材料矩阵在 8 个积分点均为常量。",
      CUBE, bnd=field_bnd(CUBE, T02_FIELDS["e11"])),
    S("t02_e22", "t02",
      "T02 单单元常应变 e22：线性位移场 v=1e-3·y（全约束）。",
      CUBE, bnd=field_bnd(CUBE, T02_FIELDS["e22"])),
    S("t02_e33", "t02",
      "T02 单单元常应变 e33：线性位移场 w=1e-3·z（全约束）。",
      CUBE, bnd=field_bnd(CUBE, T02_FIELDS["e33"])),
    S("t02_e12", "t02",
      "T02 单单元常应变 e12：线性位移场 u=5e-4·y、v=5e-4·x（γxy=1e-3，"
      "全约束）；检验剪应变系数与输出顺序。",
      CUBE, bnd=field_bnd(CUBE, T02_FIELDS["e12"])),
    S("t02_e13", "t02",
      "T02 单单元常应变 e13：线性位移场 u=5e-4·z、w=5e-4·x（γxz=1e-3，全约束）。",
      CUBE, bnd=field_bnd(CUBE, T02_FIELDS["e13"])),
    S("t02_e23", "t02",
      "T02 单单元常应变 e23：线性位移场 v=5e-4·z、w=5e-4·y（γyz=1e-3，全约束）。",
      CUBE, bnd=field_bnd(CUBE, T02_FIELDS["e23"])),

    # ---------------- T03 刚体运动（近零场，严格绝对容差） ----------------
    S("t03_rbm_tx", "t03",
      "T03 刚体运动 x 平移：全体节点施加 u1=1e-3（全约束）；应变、应力、内力"
      "近零，刚度矩阵满足刚体零模态。单元场用严格绝对容差（atol=1e-10）。",
      CUBE, bnd=field_bnd(CUBE, T03_FIELDS["rbm_tx"]), elem_atol=1e-10),
    S("t03_rbm_ty", "t03",
      "T03 刚体运动 y 平移：全体节点施加 u2=1e-3（全约束）；单元场近零。",
      CUBE, bnd=field_bnd(CUBE, T03_FIELDS["rbm_ty"]), elem_atol=1e-10),
    S("t03_rbm_tz", "t03",
      "T03 刚体运动 z 平移：全体节点施加 u3=1e-3（全约束）；单元场近零。",
      CUBE, bnd=field_bnd(CUBE, T03_FIELDS["rbm_tz"]), elem_atol=1e-10),
    S("t03_rbm_rx", "t03",
      "T03 刚体运动 绕 x 无穷小转动：u=(0,-θz,θy)，θ=1e-3（全约束）；"
      "检验小应变度量下刚体转动不产生应变。",
      CUBE, bnd=field_bnd(CUBE, T03_FIELDS["rbm_rx"]), elem_atol=1e-10),
    S("t03_rbm_ry", "t03",
      "T03 刚体运动 绕 y 无穷小转动：u=(θz,0,-θx)，θ=1e-3（全约束）。",
      CUBE, bnd=field_bnd(CUBE, T03_FIELDS["rbm_ry"]), elem_atol=1e-10),
    S("t03_rbm_rz", "t03",
      "T03 刚体运动 绕 z 无穷小转动：u=(-θy,θx,0)，θ=1e-3（全约束）。",
      CUBE, bnd=field_bnd(CUBE, T03_FIELDS["rbm_rz"]), elem_atol=1e-10),

    # ---------------- T04 非均匀变形 ----------------
    S("t04_nonuniform", "t04",
      "T04 非均匀变形：单位立方体施加 u1=1e-3·yz、u2=u3=0（全约束）；"
      "8 个积分点剪应变随位置变化（γxy∝z、γxz∝y），应变能非零，"
      "排除误用中心单点积分。",
      CUBE, bnd=field_bnd(CUBE, NONUNIFORM)),

    # ---------------- T05 畸变单元 ----------------
    S("t05_e11_skew", "t05",
      "T05 畸变单元 仿射斜切+常应变：斜切立方体（x+=0.3y，detJ≡1）施加"
      "u=1e-3·x（全约束）；检验坐标变换下常应变保持。",
      SKEW, bnd=field_bnd(SKEW, T02_FIELDS["e11"])),
    S("t05_e11_warp", "t05",
      "T05 畸变单元 单节点翘曲+常应变：节点 8 内移 (0.25,0.75,0.9) 的立方体"
      "施加 u=1e-3·x（全约束）；Jacobian 非常量，积分点场以 Abaqus 为参考。",
      WARP, bnd=field_bnd(WARP, T02_FIELDS["e11"])),
    S("t05_nonuniform_skew", "t05",
      "T05 畸变单元 仿射斜切+非均匀：斜切立方体施加 u1=1e-3·yz（全约束）；"
      "检验非常量场在畸变 Jacobian 下的积分点恢复。",
      SKEW, bnd=field_bnd(SKEW, NONUNIFORM)),
    S("t05_nonuniform_warp", "t05",
      "T05 畸变单元 单节点翘曲+非均匀：翘曲立方体施加 u1=1e-3·yz（全约束）。",
      WARP, bnd=field_bnd(WARP, NONUNIFORM)),

    # ---------------- T06 多单元 patch test ----------------
    BK("t06_patch", "t06",
       "T06 多单元 patch test：2×2×2 结构化网格（8 个 C3D8，扰动内部节点与"
       "中央列 ±10% 单元尺寸），仅外边界施加仿射位移场（ε11=1e-3+γ12=1e-3）；"
       "自由内部节点恢复解析位移，所有单元保持常应变、常应力。",
       D(2, 2, 2, jitter=0.1, seed=7), 0.0, 1.0),

    # ---------------- T07 面压力 ----------------
] + [
    S(f"t07_dload_{key}", "t07",
      f"T07 面压力 {label}：单位立方体 TYPE=C3D8 经 *DSLOAD 在 {label} 面"
      f"施加均布压力 P=100，对面全固定；检验压力方向、面编号与合力。",
      CUBE,
      nsets=[("NFIX", list(clamp))],
      bnd=["NFIX,1,3,0.0"],
      surface=label, dload=[f"LOADSURF,P,{fmt(P_LOAD)}"])
    for (key, label, clamp) in T07_FACES
] + [
    S("t07_dload_warp", "t07",
      "T07 面压力 翘曲受载面：节点 8 内移的翘曲立方体在 S2 顶面施加均布压力"
      "P=100，底面全固定；检验翘曲面上等效节点力的计算（对照 Abaqus）。",
      WARP,
      nsets=[("NFIX", [1, 2, 3, 4])],
      bnd=["NFIX,1,3,0.0"],
      surface="S2", dload=[f"LOADSURF,P,{fmt(P_LOAD)}"]),

    # ---------------- T08 弯曲网格序列 ----------------
    BK("t08_bend_l2", "t08",
       "T08 弯曲网格序列 粗网格：8×1×1 悬臂梁（L=8，截面 1×1）长度方向 2 个"
       "C3D8 单元，根部全固定，端部 4 节点各施加 y 向力 25（总 100）；"
       "同网格对照 Abaqus C3D8，观察位移和能量收敛（后续与 l4/l8 比较）。",
       D(2, 1, 1, Lx=8.0, Ly=1.0), 0.0, 1.0),
    BK("t08_bend_l4", "t08",
       "T08 弯曲网格序列 中网格：同悬臂梁长度方向 4 个 C3D8 单元；"
       "同网格对照 Abaqus C3D8。",
       D(4, 1, 1, Lx=8.0, Ly=1.0), 0.0, 1.0),
    BK("t08_bend_l8", "t08",
       "T08 弯曲网格序列 细网格：同悬臂梁长度方向 8 个 C3D8 单元；"
       "同网格对照 Abaqus C3D8，三级网格观察收敛趋势与剪切自锁程度。",
       D(8, 1, 1, Lx=8.0, Ly=1.0), 0.0, 1.0),

    # ---------------- T09 非法几何（预期求解器显式失败） ----------------
    S("t09_degenerate", "t09",
      "T09 非法几何 退化单元：节点 2 与 1、3 与 4、6 与 5、7 与 8 重合（ξ 方向整"
      "体坍缩，六面体退化为 y-z 平面内四边形，零体积）；求解器必须显式失败（返回"
      "码 1）并报告单元编号，不允许成功退出或输出 NaN。",
      DEGENERATE,
      nsets=[("NFIX", [1, 2, 3, 4]), ("NLOAD", [5, 6, 7, 8])],
      bnd=["NFIX,1,3,0.0"],
      cload=node_cload([(n, 3, 10.0) for n in (5, 6, 7, 8)]),
      expect_failure=True, skip_detj=True),
    S("t09_neg_jacobian", "t09",
      "T09 非法几何 负 Jacobian：规则立方体但连接顺序交换每个参数面内的 η 节点对"
      "（1,4,3,2,5,8,7,6），映射手性翻转，所有积分点 detJ<0；求解器必须显式失败"
      "（返回码 1）并报告单元编号。注：整体反转 (8,7,...,1) 为刚体旋转重排"
      "（detJ>0），几何合法，不能构造负 Jacobian。",
      CUBE, conn=NEG_J_CONN,
      nsets=[("NFIX", [1, 2, 3, 4]), ("NLOAD", [5, 6, 7, 8])],
      bnd=["NFIX,1,3,0.0"],
      cload=node_cload([(n, 3, 10.0) for n in (5, 6, 7, 8)]),
      expect_failure=True, skip_detj=True),
]


# ---------------------------------------------------------------------------
# INP 渲染
# ---------------------------------------------------------------------------
def _material_section():
    return ["*MATERIAL, NAME=MAT-1",
            "*ELASTIC, TYPE = ISOTROPIC",
            f"{fmt(E0)},{fmt(NU)}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1",
            ","]


def _common_tail(bnd, cload, dload):
    L = ["*STEP, NAME = Step-1, NLGEOM = NO", "*STATIC", "1.0,1.0"]
    L.append("*BOUNDARY")
    L += bnd
    if cload:
        L.append("*CLOAD")
        L += cload
    if dload:
        L.append("*DSLOAD")
        L += dload
    L.append("*OUTPUT, FIELD, VARIABLE = PRESELECT")
    L.append("*OUTPUT, HISTORY, VARIABLE = PRESELECT")
    L.append("*RESTART, WRITE, FREQUENCY = 0")
    L.append("*END STEP")
    return L


def _surface_block(face):
    return ["*ELSET, ELSET=LOAD_E",
            "1",
            "*SURFACE, NAME=LOADSURF, TYPE=ELEMENT",
            f"LOAD_E,{face}"]


def render_single_inp(case):
    L = ["*HEADING",
         f"element c3d8 suite: {case['name']}",
         f"** {case['desc']}",
         "*NODE"]
    for gid, p in enumerate(case["nodes"], start=1):
        L.append(f"{gid},{fmt(p[0])},{fmt(p[1])},{fmt(p[2])}")
    L.append(f"*ELEMENT, TYPE={case['elem_type']}")
    L.append("1," + ",".join(str(g) for g in case["conn"]))
    L += _elset_block("EALL", [1])
    if case["surface"]:
        L += _surface_block(case["surface"])
    for name, ids in case["nsets"]:
        L += _nset_block(name, list(ids))
    L += _material_section()
    L += _common_tail(case["bnd"], case["cload"], case["dload"])
    return "\n".join(L) + "\n"


def _patch_boundary(model, block):
    """T06：外边界节点施加仿射位移场（逐 DOF 含零），内部节点自由。"""
    nx, ny, nz = block["nx"], block["ny"], block["nz"]
    grid = block["grid"]
    boundary = [g for (i, j, k), g in sorted(grid.items())
                if i in (0, nx) or j in (0, ny) or k in (0, nz)]
    internal = [g for (i, j, k), g in sorted(grid.items())
                if g not in set(boundary)]
    if len(internal) != 1:
        raise AssertionError(
            f"t06_patch: patch test 应恰含 1 个内部自由节点, 实际 {len(internal)}")
    bnd = []
    for gid in boundary:
        x, y, z = model.nodes[gid]
        for dof, val in zip((1, 2, 3), (EPS_N * x + EPS_S * y, EPS_S * x, 0.0)):
            bnd.append(f"{gid},{dof},{dof},{fmt(val)}")
    return bnd


def _beam_loads(model, block):
    """T08：根部 i=0 面全固定，端部 i=nx 面 4 节点 y 向力。"""
    nx, ny, nz = block["nx"], block["ny"], block["nz"]
    grid = block["grid"]
    root = [grid[(0, j, k)] for k in range(nz + 1) for j in range(ny + 1)]
    tip = [grid[(nx, j, k)] for k in range(nz + 1) for j in range(ny + 1)]
    bnd = ["NFIX,1,3,0.0"]
    cload = node_cload([(g, 2, F_TIP) for g in tip])
    return [("NFIX", root), ("NLOAD", tip)], bnd, cload


def render_block_inp(case):
    model = Model()
    block = build_block(model, case["spec"], case["z0"], case["z1"], "EALL")

    L = ["*HEADING",
         f"element c3d8 suite: {case['name']}",
         f"** {case['desc']}",
         "*NODE"]
    for gid in sorted(model.nodes):
        x, y, z = model.nodes[gid]
        L.append(f"{gid},{fmt(x)},{fmt(y)},{fmt(z)}")
    L.append("*ELEMENT, TYPE=C3D8")
    for eid, _etype, gids, _elset in model.elems:
        L.append(f"{eid}," + ",".join(str(g) for g in gids))
    L += _elset_block("EALL", [e[0] for e in model.elems])

    cload = []
    if case["name"] == "t06_patch":
        bnd = _patch_boundary(model, block)
    else:
        nsets, bnd, cload = _beam_loads(model, block)
        for name, ids in nsets:
            L += _nset_block(name, ids)

    L += _material_section()
    L += _common_tail(bnd, cload, [])
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# .nova 与 validation JSON
# ---------------------------------------------------------------------------
def render_nova(case):
    L = ["# NovaFEA 预处理管线: Abaqus inp -> NovaFEA jsonc",
         f"import {SUITE_REL}/{case['name']}/{case['name']}.inp",
         "info",
         f"save {SUITE_REL}/{case['name']}/{case['name']}.jsonc"]
    if case.get("export"):
        L.append(f"export_abaqus {SUITE_REL}/{case['name']}/{case['name']}_export.inp")
    return "\n".join(L) + "\n"


def render_case_json(case):
    name = case["name"]
    stem = f"{SUITE_REL}/{name}/{name}"
    single = case["kind"] == "single"
    tags = ["c3d8"]
    if case.get("elem_type") == "C3D8R":
        tags.append("c3d8r")
    tags += ["element", "implicit", "linear-static",
             "single-element" if single else "multi-element",
             "validation", case["group"]]

    if case.get("expect_failure"):
        # T09：仅导入导出 + 求解失败断言；无 Abaqus 基准、无数值比较。
        return {
            "name": f"element_c3d8_{name}",
            "description": case["desc"],
            "tags": tags,
            "variables": {"python": "python", "solver": "../bin/Release/NovaFEA_app"},
            "execution": {
                "outputs": [f"{stem}.jsonc"],
                "steps": [
                    {
                        "command": "{solver}",
                        "args": ["-s", f"{SUITE_REL}/{name}/import_export.nova"],
                        "timeout": 300,
                        "expected": {"return_code": 0,
                                     "output_contains": ["Application finished successfully"]},
                    },
                    {
                        "command": "{solver}",
                        "args": ["-i", f"{stem}.jsonc", "--output", f"{stem}.vtk"],
                        "timeout": 300,
                        "expected": {"return_code": 1},
                    },
                ],
            },
            "expected": {"compare_files": []},
        }

    outputs = [f"{stem}.jsonc", f"{stem}.vtk",
               f"{stem}_disp.csv", f"{stem}_elements.csv"]
    if case.get("export"):
        outputs.append(f"{stem}_export.inp")

    compare = [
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
            "atol": case.get("elem_atol") or 0.01,
        },
    ]
    if case.get("export"):
        compare.append({
            "baseline": f"./{stem}_expected_export.inp",
            "actual": f"./{stem}_export.inp",
            "type": "text",
        })

    return {
        "name": f"element_c3d8_{name}",
        "description": case["desc"] + " Abaqus 全流程（求解+提取）与 NovaFEA 输出对比。",
        "tags": tags,
        "variables": {"python": "python", "solver": "../bin/Release/NovaFEA_app"},
        "execution": {
            "outputs": outputs,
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
        "expected": {"compare_files": compare},
    }


# ---------------------------------------------------------------------------
# T00 导出类型基线（依赖求解器实际导出格式，--derive-export-baseline 生成）
# ---------------------------------------------------------------------------
def derive_export_baselines(args, suite_dir):
    solver = Path(args.derive_export_baseline)
    if not solver.is_file():
        raise SystemExit(f"错误: 求解器不存在: {solver}")
    for name, fix_type in (("t00_type_c3d8", True), ("t00_type_c3d8r", False)):
        nova = suite_dir / name / "import_export.nova"
        ret = subprocess.run([str(solver), "-s", str(nova)],
                             cwd=str(args.root), capture_output=True, text=True)
        if ret.returncode != 0:
            raise SystemExit(f"错误: 求解器导出失败 ({name}): {ret.stdout}\n{ret.stderr}")
        export = suite_dir / name / f"{name}_export.inp"
        text = export.read_text(encoding="utf-8")
        marker_r = "*ELEMENT, TYPE=C3D8R"
        marker = "*ELEMENT, TYPE=C3D8"
        if fix_type:
            # 求解器按 IntegrationPoints 直接导出 C3D8；仅当仍导出
            # C3D8R 时走旧替换路径（marker 是 marker_r 的前缀，先数 R）。
            n_r = text.count(marker_r)
            if n_r == 0:
                if text.count(marker) != 1:
                    raise SystemExit(
                        f"错误: {name} 导出应恰含 1 处 {marker}, 实际 {text.count(marker)}")
            elif n_r == 1:
                text = text.replace(marker_r, marker)
            else:
                raise SystemExit(
                    f"错误: {name} 导出应恰含 1 处 {marker_r}, 实际 {n_r}")
        elif text.count(marker_r) < 1:
            raise SystemExit(f"错误: {name} 导出未包含 {marker_r}")
        target = suite_dir / name / f"{name}_expected_export.inp"
        target.write_text(text, encoding="utf-8", newline="\n")
        print(f"导出基线 -> {target}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def generate_case(case):
    if case["kind"] == "single":
        if not case.get("skip_detj"):
            assert_valid_hex(case["nodes"], case["conn"], case["name"])
        inp = render_single_inp(case)
    else:
        inp = render_block_inp(case)
    return inp, render_nova(case), render_case_json(case)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="只校验磁盘文件与用例表再生结果一致，不写入")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                    help="test_case 目录（默认取脚本位置）")
    ap.add_argument("--derive-export-baseline", metavar="SOLVER", default=None,
                    help="求解器路径：运行 T00 两个模型导出 INP 并固化类型基线")
    args = ap.parse_args(argv)

    suite_dir = args.root / SUITE_REL
    if not args.check:
        suite_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    drift = []
    for case in CASES:
        inp, nova, entry = generate_case(case)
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

    config_path = suite_dir / "validation_cases.json"
    config_text = json.dumps(
        {"test_cases": entries}, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if not config_path.is_file() or \
                config_path.read_text(encoding="utf-8") != config_text:
            drift.append(config_path.relative_to(args.root).as_posix())
    else:
        config_path.write_text(config_text, encoding="utf-8", newline="\n")

    if args.derive_export_baseline:
        derive_export_baselines(args, suite_dir)

    if args.check:
        if drift:
            print("以下文件与用例表再生结果不一致:")
            for rel in drift:
                print(f"  {rel}")
            return 1
        print(f"check 通过: {len(CASES)} 个用例与配置一致")
        return 0
    print(f"生成 {len(CASES)} 个用例 -> {suite_dir}")
    print(f"配置 -> {config_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
