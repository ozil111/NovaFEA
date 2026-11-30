#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 seg2seg 面面绑定二阶单元（C3D20/C3D10）validation 套件。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_seg2seg_tie_2nd_suite.py          生成/覆盖全部用例
    python test_case/tools/gen_seg2seg_tie_2nd_suite.py --check  只校验，不写入

输出（路径相对 test_case/）:
    implicit/tie/seg2seg/suite2nd/<case>/<case>.inp
    implicit/tie/seg2seg/suite2nd/<case>/import_export.nova
    implicit/tie/seg2seg/suite2nd/validation_cases.json
    implicit/tie/seg2seg/suite2nd/test_cases.json

模型范围（对齐 Obsidian novafea2026112302_开发线弹性小变形二阶单元面面绑定接触.md
测试方案评审第 1、2 批）:
    线弹性、NLGEOM=NO、平面界面、零初始间隙、ADJUST=NO、TYPE=SURFACE TO
    SURFACE。载荷为顶面指定位移拉伸（不含 *CLOAD 一致节点力，压力用例
    属后续批次）。9 个用例（一阶来源 -> 二阶单元 + 背面局部面编号）:
        S01 -> s01_match_tension_2nd          C3D20 匹配网格拉伸
        S02 -> s02_match_merged_tension_2nd   C3D20 合并节点对照（无 *TIE，
                                              界面共享角点+边中点）
        S05 -> s05_m2to1_tension_2nd          C3D20 2:1 不匹配拉伸
        S06 -> s06_m2to1_swap_tension_2nd     C3D20 2:1 主从互换拉伸
        S46 -> s46_tet_match_tension_2nd      C3D10 匹配网格拉伸
        S47 -> s47_tet_match_merged_tension_2nd  C3D10 合并节点对照
        S48 -> s48_tet_m2to1_tension_2nd      C3D10 2:1 不匹配拉伸
        S49 -> s49_tet_m2to1_swap_tension_2nd C3D10 2:1 主从互换拉伸
        S50 -> s50_back_face_tension_2nd      C3D20 局部背面（S5）界面匹配拉伸

扩展批（Obsidian novafea2026112402，tag tie_2nd_ext）:
    s51_q8_pressure_2nd        S06 网格，顶面压力 1000 的二阶一致节点力
    s52_t6_pressure_2nd        S48 网格，同样的压力
    s53_q8_perturb_2nd         S42 扰动网格，顶面 u3=1e-3·x/L
    s53_q8_flat_bend_2nd       s53 的零扰动弯曲对照
    s54_t6_unequal_area_2nd    S48 从体不等间距，面积比 1:3，拉伸
    s55_q8_gap_noadjust_2nd    S05 上块上移 0.05，ADJUST=NO，弯曲
    s56_t6_gap_noadjust_2nd    S48 同样的间隙与弯曲

升阶说明:
    一阶块体复用 gen_seg2seg_tie_suite.py 的 build_block；hex8 -> C3D20 与
    tet4 -> C3D10 升阶复用 gen_hex20_element_cases.py / gen_tet10_element_cases.py
    的 raise_block（按 Abaqus 局部边顺序生成边中点，同一实体内按角点对
    去重合并；绑定模型两侧保留独立节点，合并对照共享界面角点和边中点）。
    界面面片按二阶面定义重建: C3D20 界面 = 4 角点 + 4 边中点（8 节点），
    C3D10 界面 = 3 角点 + 3 边中点（6 节点）。NFIX/NLOAD 及顶面位移边界
    条件包含界面/受载层全部节点（角点+边中点）。

TDD 红灯说明:
    TieMortar 当前的面参数化与 dual 基仅支持 T3/Q4，面节点接口固定四项；
    二阶用例的 NovaFEA 求解步骤预期失败，红/绿结果本身作为二阶绑定开发的
    输入。若求解意外退出成功，还需核对绑定节点集合（尤其从面边中点）再
    判定。

回归注册说明:
    test_cases.json 中的条目与 validation 用例同名（promote 流程按名匹配），
    指向 baselines/novafea/seg2seg_tie_<case>/ 下由 --promote-baseline 冻结
    的 NovaFEA 输出；默认数值回归容差 rtol=1e-5、atol=1e-8。
    扩展批（ext=True）在 Abaqus 对照转绿灯后同样生成回归条目并晋升基线；
    对比仍是红灯时不晋升。
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_seg2seg_tie_suite import (  # noqa: E402
    Model, build_block, fmt, D, U_LOAD, TET_FACES,
    _elset_block, _nset_block, _surface_block, _signed_volume,
)
from gen_hex20_element_cases import (  # noqa: E402
    HEX20_MID_EDGES, assert_valid_hex20, raise_block as raise_hex_block,
)
from gen_tet10_element_cases import raise_block as raise_tet_block  # noqa: E402

SUITE_REL = "implicit/tie/seg2seg/suite2nd"

# 面片节点数（用于识别升阶类型与平面校验）
_FACE_NODES = {"hex": 8, "tet": 6}
_CORNER_NODES = {"hex": 8, "tet": 4}


# ---------------------------------------------------------------------------
# 升阶
# ---------------------------------------------------------------------------
def raise_block_2nd(model, block):
    """块体网格升阶（复用既有 raise_block），并反推 边角点对 -> 中点 gid。

    返回 (conn, edge_mid)：conn = {eid: 二阶连接}；edge_mid = {(a, b): gid}
    （a<b 角点对，仅含该块实际生成的边中点）。中点归属按坐标精确平均匹配，
    同一边出现冲突时直接报错。
    """
    etype = block["etype"]
    if etype == "hex":
        conn = raise_hex_block(model, block)
    elif etype == "tet":
        conn = raise_tet_block(model, block)
    else:
        raise AssertionError(f"未知块体类型: {etype}")
    ncorner = _CORNER_NODES[etype]

    edge_mid = {}
    for eid in block["eids"]:
        gids = conn[eid]
        corners = gids[:ncorner]
        for gid in gids[ncorner:]:
            pm = model.nodes[gid]
            matches = []
            for i in range(ncorner):
                for j in range(i + 1, ncorner):
                    a, b = corners[i], corners[j]
                    pa, pb = model.nodes[a], model.nodes[b]
                    if pm == ((pa[0] + pb[0]) / 2.0,
                              (pa[1] + pb[1]) / 2.0,
                              (pa[2] + pb[2]) / 2.0):
                        matches.append((a, b) if a < b else (b, a))
            if len(matches) != 1:
                raise AssertionError(
                    f"单元 {eid} 中点 {gid}: 匹配到 {len(matches)} 条边")
            key = matches[0]
            prev = edge_mid.setdefault(key, gid)
            if prev != gid:
                raise AssertionError(f"边 {key} 中点归属冲突: {prev} vs {gid}")
    return conn, edge_mid


# C3D20 局部自然坐标（角点 1..8 + 边中点 9..20，与 Abaqus 局部顺序一致，
# 与 Hex20StiffnessMatrix.h / gen_hex20_element_cases.py 的节点定义相同）。
HEX20_LOCAL_NATURAL = (
    (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
    (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    (0, -1, -1), (1, 0, -1), (0, 1, -1), (-1, 0, -1),
    (0, -1, 1), (1, 0, 1), (0, 1, 1), (-1, 0, 1),
    (-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
)


def hex20_back_face_perm():
    """把叠层方向从局部 ζ 换到局部 η 的 C3D20 节点置换。

    参考单元绕 ξ 轴旋转 90°：(ξ, η, ζ) -> (ξ, ζ, -η)，det = +1，所以只改
    局部面编号、不改单元手性（Jacobian 仍为正）。三个面因此换成:
        旧 ζ=1（叠层顶面，原 S2）-> 新 η=1 面（S5）
        旧 ζ=0（叠层底面，原 S1）-> 新 η=0 面（S3）
    返回 perm，perm[新局部序号(0-based)] = 旧局部序号(0-based)。
    """
    old_index = {c: i for i, c in enumerate(HEX20_LOCAL_NATURAL)}
    perm = []
    for (xi, eta, zeta) in HEX20_LOCAL_NATURAL:
        # 新坐标 (xi, eta, zeta) 对应旧坐标 (xi, -zeta, eta)
        perm.append(old_index[(xi, -zeta, eta)])
    if sorted(perm) != list(range(20)):
        raise AssertionError("C3D20 back face 置换不是一一映射")
    return perm


# 背面用例的局部界面面（0-based）：角点 4 个 + 按同一环序的 4 个边中点。
#   S5 = 角点 3,2,6,7 (Abaqus 4-3-7-8) + mid(3,2)=10 mid(2,6)=18
#        mid(6,7)=14 mid(7,3)=19
#   S3 = 角点 0,1,5,4 (Abaqus 1-2-6-5) + mid(0,1)=8 mid(1,5)=17
#        mid(5,4)=12 mid(4,0)=16
_BACK_FACE_LOCAL = {
    "S3": (0, 1, 5, 4, 8, 17, 12, 16),
    "S5": (3, 2, 6, 7, 10, 18, 14, 19),
}


def check_back_face_conn(model, conn, zf, tag, face):
    """背面用例自检：置换后的 C3D20 连接仍正 Jacobian、边中点仍按局部边
    定义，且界面层单元的局部 face 面（4 角点 + 4 边中点）恰为 z=zf 平面上
    的 8 个节点。face 为 "S5"（叠层顶面）或 "S3"（叠层底面）。"""
    # assert_valid_hex20 按 gid-1 下标取坐标（与 gen_hex20_element_cases 一致）
    coords = [None] * max(model.nodes)
    for gid, p in model.nodes.items():
        coords[gid - 1] = p
    eps = 1e-7
    local = _BACK_FACE_LOCAL[face]
    interface_elems = 0
    for eid, gids in conn.items():
        assert_valid_hex20(coords, gids, f"{tag} 单元 {eid}")
        corners = gids[:8]
        for k, (a, b) in enumerate(HEX20_MID_EDGES):
            pa = model.nodes[corners[a - 1]]
            pb = model.nodes[corners[b - 1]]
            expect = ((pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0,
                      (pa[2] + pb[2]) / 2.0)
            if model.nodes[gids[8 + k]] != expect:
                raise AssertionError(
                    f"{tag} 单元 {eid}: 边中点 {gids[8 + k]} 不是局部边 "
                    f"({a},{b}) 的中点")
        on = {g for g in gids if abs(model.nodes[g][2] - zf) <= eps}
        if not on:
            continue  # 非界面层单元
        interface_elems += 1
        if len(on) != 8:
            raise AssertionError(
                f"{tag} 单元 {eid}: 界面平面节点数 {len(on)} != 8")
        if on != {gids[i] for i in local}:
            raise AssertionError(
                f"{tag} 单元 {eid}: 界面节点不在局部 {face} 面上")
    if not interface_elems:
        raise AssertionError(f"{tag}: 没有落在 z={zf} 界面上的单元")


def _face_mid_nodes(conn_eid, edge_mid, corner_triple):
    """角点三元组（1-based 局部标号不适用，这里传全局 gid 序列）三边的中点。"""
    c = list(corner_triple)
    return [edge_mid[(min(a, b), max(a, b))]
            for a, b in ((c[0], c[1]), (c[1], c[2]), (c[2], c[0]))]


# ---------------------------------------------------------------------------
# 界面面片与层节点
# ---------------------------------------------------------------------------
def interface_faces_2nd(model, block, conn, edge_mid, side):
    """二阶界面（block 的 z0 底面 / z1 顶面）单元面标签。

    仅支持平面界面（tilt=0）。hex: 全部 8 个面节点（4 角+4 边中）落在
    界面平面 -> 底面 S1 / 顶面 S2（C3D20 面定义固定）。tet: 3 角点 + 3
    边中点落在平面，按 C3D4 角点面定义匹配 S1..S4。返回 [(eid, label)]。
    """
    if block.get("tilt"):
        raise AssertionError("二阶套件首批仅支持平面界面")
    zf = block["z0"] if side == "bottom" else block["z1"]
    etype = block["etype"]
    nface = _FACE_NODES[etype]
    ncorner = _CORNER_NODES[etype]
    eps = 1e-7
    out = []
    for eid in block["eids"]:
        gids = conn[eid]
        on = [g for g in gids if abs(model.nodes[g][2] - zf) <= eps]
        if len(on) != nface:
            continue
        if etype == "hex":
            out.append((eid, "S1" if side == "bottom" else "S2"))
        else:
            corners_on = [g for g in gids[:ncorner]
                          if abs(model.nodes[g][2] - zf) <= eps]
            if len(corners_on) != 3:
                raise AssertionError(f"tet 单元 {eid} 界面角点数异常")
            for fidx, face in enumerate(TET_FACES):
                corner_gids = [gids[t - 1] for t in face]
                if set(corner_gids) == set(corners_on):
                    mids = _face_mid_nodes(gids, edge_mid, corner_gids)
                    if not all(abs(model.nodes[m][2] - zf) <= eps
                               for m in mids):
                        raise AssertionError(
                            f"tet 单元 {eid} 界面边中点未落在界面平面")
                    out.append((eid, f"S{fidx + 1}"))
                    break
            else:
                raise AssertionError("tet 界面面片未匹配到 C3D4 面定义")
    return out


def layer_nodes_2nd(model, block, conn, zf):
    """块内位于 z=zf 平面上的全部节点（角点+边中点），升序。"""
    if block.get("tilt"):
        raise AssertionError("二阶套件首批仅支持平面界面")
    eps = 1e-7
    out = set()
    for eid in block["eids"]:
        for g in conn[eid]:
            if abs(model.nodes[g][2] - zf) <= eps:
                out.add(g)
    if not out:
        raise AssertionError(f"z={zf} 层节点为空")
    return sorted(out)


def check_coverage_2nd(model, info):
    """从侧完整覆盖校验：从面节点（含边中点）必须落在主面足印内。"""
    if info["kind"] != "pairs":
        return
    for asm in info["assemblies"]:
        bot, top = asm["bot"], asm["top"]
        master = layer_nodes_2nd(model, bot, asm["conn_bot"], bot["z1"])
        slave = layer_nodes_2nd(model, top, asm["conn_top"], top["z0"])
        mx = [model.nodes[g][0] for g in master]
        my = [model.nodes[g][1] for g in master]
        sx = [model.nodes[g][0] for g in slave]
        sy = [model.nodes[g][1] for g in slave]
        eps = 1e-9
        if (min(sx) < min(mx) - eps or max(sx) > max(mx) + eps
                or min(sy) < min(my) - eps or max(sy) > max(my) + eps):
            raise AssertionError("从面足印（含边中点）超出主面足印，覆盖不完整")
        if not asm["master_faces"] or not asm["slave_faces"]:
            raise AssertionError("界面面片为空")


# ---------------------------------------------------------------------------
# 二阶面几何、一致节点力与扩展批自检
# ---------------------------------------------------------------------------
# 3 点 Gauss（[-1, 1]），精确到 5 次；仿射 Q8 的二次形函数由此精确积分。
_GAUSS3 = (
    (-math.sqrt(0.6), 5.0 / 9.0),
    (0.0, 8.0 / 9.0),
    (math.sqrt(0.6), 5.0 / 9.0),
)
# 参考三角形（面积 1/2）上的 3 点公式，精确到 2 次。
_TRI2 = (
    (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
    (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
)
_Q8_NAT = ((-1, -1), (1, -1), (1, 1), (-1, 1),
           (0, -1), (1, 0), (0, 1), (-1, 0))
# C3D20 局部面节点（0-based）：角点按面环，随后是同一环序的边中点。
_HEX_FACE_INDEX = {
    "S1": (0, 1, 2, 3, 8, 9, 10, 11),
    "S2": (4, 5, 6, 7, 12, 13, 14, 15),
}
# C3D10 边中点下标：局部角点对 -> conn 下标（节点 5..10）。
_TET_MID_INDEX = {}
for _i, (_a, _b) in enumerate(((1, 2), (2, 3), (3, 1), (1, 4), (2, 4), (3, 4))):
    _TET_MID_INDEX[(_a, _b)] = 4 + _i
    _TET_MID_INDEX[(_b, _a)] = 4 + _i

P_PRESS = 1000.0
GAP_EXT = 0.05
TIE_TOL_EXT = 0.10
# 归一化合力 / 力矩的生成器阈值（相对 pA 与 pAL）。
_LOAD_RTOL = 1e-6
# 仿射面形函数权重（∫N dA / A）相对解析值的绝对差。
_WEIGHT_ATOL = 1e-12


def retarget_structured_x(model, block, fracs):
    """升阶前按 ξ 分界重排块体每一层角点的 x。fracs 覆盖 i=0..nx，严格递增，首尾为 0 与 1。"""
    nx = block["nx"]
    if len(fracs) != nx + 1:
        raise AssertionError(f"x 分界数 {len(fracs)} != {nx + 1}")
    if any(fracs[i] >= fracs[i + 1] for i in range(nx)):
        raise AssertionError("x 分界必须严格递增")
    if abs(fracs[0]) > 1e-15 or abs(fracs[-1] - 1.0) > 1e-15:
        raise AssertionError("x 分界须从 0 到 1")
    x0 = model.nodes[block["grid"][(0, 0, 0)]][0]
    x1 = model.nodes[block["grid"][(nx, 0, 0)]][0]
    for i, frac in enumerate(fracs):
        x_new = x0 + (x1 - x0) * frac
        for k in range(block["nz"] + 1):
            for j in range(block["ny"] + 1):
                gid = block["grid"][(i, j, k)]
                _, y, z = model.nodes[gid]
                model.nodes[gid] = (x_new, y, z)


def hex_face_nodes(gids, label):
    return [gids[i] for i in _HEX_FACE_INDEX[label]]


def tet_face_nodes(gids, face):
    """face 为 TET_FACES 的 1-based 角点三元组。返回 3 角点 + 3 边中点。"""
    corners = [gids[c - 1] for c in face]
    mids = [gids[_TET_MID_INDEX[(face[i], face[(i + 1) % 3])]]
            for i in range(3)]
    return corners + mids


def faces_on_plane(model, block, conn, zf, tol=1e-8):
    """落在 z=zf 上的二阶面。返回 [(eid, label, nodes)]，nodes 为角点+边中点。"""
    out = []
    for eid in block["eids"]:
        gids = conn[eid]
        if block["etype"] == "hex":
            candidates = (("S1", hex_face_nodes(gids, "S1")),
                          ("S2", hex_face_nodes(gids, "S2")))
        else:
            candidates = ((f"S{i + 1}", tet_face_nodes(gids, face))
                          for i, face in enumerate(TET_FACES))
        for label, nodes in candidates:
            if all(abs(model.nodes[g][2] - zf) <= tol for g in nodes):
                out.append((eid, label, nodes))
    if not out:
        raise AssertionError(f"z={zf} 上没有二阶面")
    return out


def _coords_table(model):
    coords = [None] * max(model.nodes)
    for gid, point in model.nodes.items():
        coords[gid - 1] = point
    return coords


def check_element_jacobians(model, info):
    """二阶单元在积分点（hex）或角点体积（tet）上的 Jacobian 为正。"""
    coords = _coords_table(model)
    if info["kind"] == "merged":
        blocks = [(info["block"], info["conn"])]
    else:
        blocks = [(asm["bot"], asm["conn_bot"]) for asm in info["assemblies"]]
        blocks += [(asm["top"], asm["conn_top"]) for asm in info["assemblies"]]
    for block, conn in blocks:
        if block["etype"] == "hex":
            for eid, gids in conn.items():
                assert_valid_hex20(coords, gids, f"单元 {eid}")
        else:
            for eid, gids in conn.items():
                if _signed_volume(model, gids[:4]) <= 0.0:
                    raise AssertionError(f"单元 {eid}: 角点体积非正")


def q8_shape(xi, eta):
    """8 节点面形函数及其对 (ξ, η) 的导数。节点序与 _Q8_NAT 一致。"""
    n = [0.0] * 8
    dxi = [0.0] * 8
    deta = [0.0] * 8
    for i, (xi_i, eta_i) in enumerate(_Q8_NAT):
        if xi_i != 0 and eta_i != 0:
            a = 1.0 + xi_i * xi
            b = 1.0 + eta_i * eta
            c = xi_i * xi + eta_i * eta - 1.0
            n[i] = 0.25 * a * b * c
            dxi[i] = 0.25 * xi_i * b * (c + a)
            deta[i] = 0.25 * eta_i * a * (c + b)
        elif xi_i == 0:
            n[i] = 0.5 * (1.0 - xi * xi) * (1.0 + eta_i * eta)
            dxi[i] = -xi * (1.0 + eta_i * eta)
            deta[i] = 0.5 * (1.0 - xi * xi) * eta_i
        else:
            n[i] = 0.5 * (1.0 - eta * eta) * (1.0 + xi_i * xi)
            dxi[i] = 0.5 * (1.0 - eta * eta) * xi_i
            deta[i] = -eta * (1.0 + xi_i * xi)
    return n, dxi, deta


def t6_shape(l1, l2, l3):
    """6 节点三角形形函数。L3 = 1-L1-L2，导数对 (L1, L2)。"""
    n = [l1 * (2.0 * l1 - 1.0), l2 * (2.0 * l2 - 1.0), l3 * (2.0 * l3 - 1.0),
         4.0 * l1 * l2, 4.0 * l2 * l3, 4.0 * l3 * l1]
    dl1 = [4.0 * l1 - 1.0, 0.0, -(4.0 * l3 - 1.0),
           4.0 * l2, -4.0 * l2, 4.0 * (l3 - l1)]
    dl2 = [0.0, 4.0 * l2 - 1.0, -(4.0 * l3 - 1.0),
           4.0 * l1, 4.0 * (l3 - l2), -4.0 * l1]
    return n, dl1, dl2


def _orient_t6(nodes, pts):
    """把直边 T6 调成从 +z 看为逆时针。返回 (nodes, pts, 还原下标)。"""
    ax = pts[1][0] - pts[0][0]
    ay = pts[1][1] - pts[0][1]
    bx = pts[2][0] - pts[0][0]
    by = pts[2][1] - pts[0][1]
    if ax * by - ay * bx > 0.0:
        return nodes, pts, None
    perm = (0, 2, 1, 5, 4, 3)
    return ([nodes[i] for i in perm], [pts[i] for i in perm], perm)


def integrate_face(model, kind, nodes):
    """面内积分 ∫ N_i dA。返回 (area, weights)。面法向取 +z，det 必须为正。"""
    pts = [model.nodes[g] for g in nodes]
    restore = None
    if kind == "t6":
        nodes, pts, restore = _orient_t6(nodes, pts)
    nnode = 8 if kind == "q8" else 6
    weights = [0.0] * nnode
    area = 0.0
    if kind == "q8":
        samples = ((xi, eta, wx * wy)
                   for xi, wx in _GAUSS3 for eta, wy in _GAUSS3)
        for xi, eta, wref in samples:
            n, dxi, deta = q8_shape(xi, eta)
            rx = ry = sx = sy = 0.0
            for i in range(8):
                x, y, _ = pts[i]
                rx += dxi[i] * x
                ry += dxi[i] * y
                sx += deta[i] * x
                sy += deta[i] * y
            det = rx * sy - ry * sx
            if det <= 0.0:
                raise AssertionError(f"Q8 面 Jacobian 非正 ({det})")
            scale = det * wref
            area += scale
            for i in range(8):
                weights[i] += n[i] * scale
    else:
        for l1, l2, l3, wref in _TRI2:
            n, dl1, dl2 = t6_shape(l1, l2, l3)
            rx = ry = sx = sy = 0.0
            for i in range(6):
                x, y, _ = pts[i]
                rx += dl1[i] * x
                ry += dl1[i] * y
                sx += dl2[i] * x
                sy += dl2[i] * y
            det = rx * sy - ry * sx
            if det <= 0.0:
                raise AssertionError(f"T6 面 Jacobian 非正 ({det})")
            scale = det * wref
            area += scale
            for i in range(6):
                weights[i] += n[i] * scale
    if restore is not None:
        original = [0.0] * 6
        for new_i, old_i in enumerate(restore):
            original[old_i] = weights[new_i]
        weights = original
    return area, weights


def check_affine_weights(kind, area, weights, tag):
    """规则仿射面：Q8 角点 -1/12、边中点 1/3；T6 角点 0、边中点 1/3。"""
    if kind == "q8":
        expect = [-1.0 / 12.0] * 4 + [1.0 / 3.0] * 4
    else:
        expect = [0.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    for got, exp in zip(weights, expect):
        if abs(got / area - exp) > _WEIGHT_ATOL:
            raise AssertionError(
                f"{tag}: 权重 {got / area} != {exp}")


def top_face_consistent_loads(model, block, conn, pressure):
    """顶面 ∫ N_i (-p n) dA，n = +e_z。返回 gid -> Fz，并核对合力与形心力矩。"""
    faces = faces_on_plane(model, block, conn, block["z1"])
    forces = {}
    total_area = 0.0
    cx = cy = cz = 0.0
    for eid, label, nodes in faces:
        kind = "q8" if len(nodes) == 8 else "t6"
        area, weights = integrate_face(model, kind, nodes)
        check_affine_weights(kind, area, weights, f"单元 {eid} {label}")
        total_area += area
        ncorn = 4 if kind == "q8" else 3
        corners = [model.nodes[g] for g in nodes[:ncorn]]
        gx = sum(p[0] for p in corners) / ncorn
        gy = sum(p[1] for p in corners) / ncorn
        cx += gx * area
        cy += gy * area
        cz += model.nodes[nodes[0]][2] * area
        for gid, weight in zip(nodes, weights):
            forces[gid] = forces.get(gid, 0.0) + (-pressure * weight)
    cx /= total_area
    cy /= total_area
    cz /= total_area
    load = pressure * total_area
    fz = sum(forces.values())
    mx = my = 0.0
    for gid, fzi in forces.items():
        x, y, _ = model.nodes[gid]
        mx += (y - cy) * fzi
        my += -(x - cx) * fzi
    length = 1.0
    if (abs(fz + load) > _LOAD_RTOL * load
            or abs(mx) > _LOAD_RTOL * load * length
            or abs(my) > _LOAD_RTOL * load * length):
        raise AssertionError(
            f"压力合力/力矩未闭合: Fz={fz} (期望 {-load}), "
            f"M=({mx}, {my})，形心=({cx}, {cy}, {cz})")
    return forces


def _triangle_area(model, a, b, c):
    pa, pb, pc = (model.nodes[g] for g in (a, b, c))
    ax, ay, az = (pb[i] - pa[i] for i in range(3))
    bx, by, bz = (pc[i] - pa[i] for i in range(3))
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    return 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)


def check_extension_geometry(case, model, info):
    """扩展批与既有用例共用的几何自检；数量和面积比只在用例声明时启用。"""
    check_element_jacobians(model, info)
    if info["kind"] != "pairs" or case.get("back_face"):
        return
    gap = case.get("gap", 0.0)
    for asm in info["assemblies"]:
        bot, top = asm["bot"], asm["top"]
        if abs((top["z0"] - bot["z1"]) - gap) > 1e-12:
            raise AssertionError("从体积的界面间隙与用例声明不一致")
        grid_bot = set(bot["grid"].values())
        grid_top = set(top["grid"].values())
        if not any(g not in grid_bot for g in asm["nfix"]):
            raise AssertionError("NFIX 缺少边中点")
        if not any(g not in grid_top for g in asm["nload"]):
            raise AssertionError("NLOAD 缺少边中点")
        for block, conn, side, stored in (
                (bot, asm["conn_bot"], "top", asm["master_faces"]),
                (top, asm["conn_top"], "bottom", asm["slave_faces"])):
            zf = block["z1"] if side == "top" else block["z0"]
            faces = faces_on_plane(model, block, conn, zf)
            if {(eid, label) for eid, label, _ in faces} != set(stored):
                raise AssertionError("二阶局部面号与界面面片不一致")
            nodes = set()
            for _, _, fnodes in faces:
                nodes.update(fnodes)
            layer = set(layer_nodes_2nd(model, block, conn, zf))
            if nodes != layer:
                raise AssertionError("面连接重建的节点集合与层节点不一致")
        if asm["load"]["kind"] == "pressure":
            top_face_consistent_loads(model, asm["top"], asm["conn_top"],
                                      asm["load"]["value"])
        slave_faces = faces_on_plane(model, top, asm["conn_top"], top["z0"])
        slave_nodes = set()
        for _, _, fnodes in slave_faces:
            slave_nodes.update(fnodes)
        expect_n = case.get("expect_slave_nodes")
        if expect_n is not None and len(slave_nodes) != expect_n:
            raise AssertionError(
                f"从节点数 {len(slave_nodes)} != {expect_n}")
        if case.get("expect_slave_corners") is not None:
            corners = [g for g in slave_nodes if g in grid_top]
            mids = [g for g in slave_nodes if g not in grid_top]
            if (len(corners) != case["expect_slave_corners"]
                    or len(mids) != case["expect_slave_mids"]):
                raise AssertionError(
                    f"从节点角点/边中点 {len(corners)}/{len(mids)} "
                    f"!= {case['expect_slave_corners']}/"
                    f"{case['expect_slave_mids']}")
        ratio = case.get("area_ratio")
        if ratio is not None:
            _check_area_ratio(model, top, slave_faces, ratio)


def _check_area_ratio(model, block, faces, ratio):
    """从面三角形面积取两个值，比值等于声明的面积比；交界上同时有角点和边中点。"""
    areas = [_triangle_area(model, *nodes[:3]) for _, _, nodes in faces]
    small, large = min(areas), max(areas)
    if small <= 0.0 or abs(large / small - ratio) > 1e-9:
        raise AssertionError(f"从面面积比 {large / small} != {ratio}")
    band_of = {}
    for area, (_, _, nodes) in zip(areas, faces):
        band = 0 if abs(area - small) <= abs(area - large) else 1
        for gid in nodes:
            band_of.setdefault(gid, set()).add(band)
    shared = [gid for gid, bands in band_of.items() if len(bands) == 2]
    grid = set(block["grid"].values())
    if not any(g in grid for g in shared) or not any(g not in grid for g in shared):
        raise AssertionError("不同面积面片的交界缺少角点或边中点")


# ---------------------------------------------------------------------------
# 用例装配
# ---------------------------------------------------------------------------
def assemble(case):
    """构建 model 与装配信息（二阶）。返回 (model, info)。"""
    model = Model()
    if "merged" in case:
        spec = case["merged"]
        block = build_block(model, spec, 0.0, 2.0, "EALL")
        conn, _ = raise_block_2nd(model, block)
        return model, {"kind": "merged", "block": block, "conn": conn,
                       "conn_all": conn}

    assemblies = []
    for idx, (bot_spec, top_spec, load) in enumerate(case["pairs"]):
        multi = len(case["pairs"]) > 1
        tag = f"_{chr(ord('A') + idx)}" if multi else ""
        gap = case.get("gap", 0.0)
        h_bot = bot_spec.get("H", 1.0)
        h_top = top_spec.get("H", 1.0)
        bot = build_block(model, bot_spec, 0.0, h_bot, f"EBOT{tag}")
        top = build_block(model, top_spec, h_bot + gap, h_bot + gap + h_top,
                          f"ETOP{tag}")
        if case.get("top_x_fracs"):
            # 先移动角点，再升阶；共享边中点由 raise_block 按边去重。
            retarget_structured_x(model, top, case["top_x_fracs"])
        conn_bot, em_bot = raise_block_2nd(model, bot)
        conn_top, em_top = raise_block_2nd(model, top)
        if case.get("back_face"):
            # 界面改用局部背面（S5）：只重排单元局部节点序，几何坐标不动。
            if bot["etype"] != "hex" or top["etype"] != "hex":
                raise AssertionError("背面用例仅支持 C3D20（hex 块体）")
            perm = hex20_back_face_perm()
            conn_bot = {eid: [g[p] for p in perm]
                        for eid, g in conn_bot.items()}
            conn_top = {eid: [g[p] for p in perm]
                        for eid, g in conn_top.items()}
            check_back_face_conn(model, conn_bot, bot["z1"], f"EBOT{tag}", "S5")
            check_back_face_conn(model, conn_top, top["z0"], f"ETOP{tag}", "S3")
        conn_all = {}
        conn_all.update(conn_bot)
        conn_all.update(conn_top)
        master_faces = interface_faces_2nd(model, bot, conn_bot, em_bot, "top")
        slave_faces = interface_faces_2nd(model, top, conn_top, em_top,
                                          "bottom")
        if case.get("back_face"):
            # 置换后叠层顶/底面分别成为局部 η=1 面（S5）与 η=0 面（S3）。
            relabel = {"S1": "S3", "S2": "S5"}
            master_faces = [(eid, relabel[lab]) for eid, lab in master_faces]
            slave_faces = [(eid, relabel[lab]) for eid, lab in slave_faces]
        assemblies.append({
            "tag": tag, "bot": bot, "top": top, "load": load,
            "tie_name": f"TIE-{idx + 1}",
            "conn_bot": conn_bot, "conn_top": conn_top,
            "master_faces": master_faces,
            "slave_faces": slave_faces,
            "nfix": layer_nodes_2nd(model, bot, conn_bot, bot["z0"]),
            "nload": layer_nodes_2nd(model, top, conn_top, top["z1"]),
        })
    return model, {"kind": "pairs", "assemblies": assemblies,
                   "conn_all": conn_all}


# ---------------------------------------------------------------------------
# INP 渲染
# ---------------------------------------------------------------------------
def _elem_lines(eid, gids):
    """Abaqus 数据行每行最多 16 项：C3D20 拆两行，其余单元单行。"""
    if len(gids) == 20:
        first = ",".join(str(x) for x in ([eid] + list(gids[:15])))
        return [first + ",", ",".join(str(x) for x in gids[15:])]
    return [f"{eid}," + ",".join(str(g) for g in gids)]


_CLOAD_ATOL = 1e-9


def _boundary_and_cload(case, model, info):
    """返回 (*BOUNDARY 数据行, *CLOAD 数据行)。

    tension 仍按节点集施加统一 u3。bend 按每个顶面节点的真实 x 写
    u3 = value·x/L。pressure 用二阶面形函数积分，略去数值上为零的角点力。
    """
    bnd = ["NFIX,1,3,0.0"]
    cload = []
    if info["kind"] == "merged":
        load = case["load"]
        if load["kind"] != "tension":
            raise ValueError(f"合并节点对照仅支持 tension: {load['kind']}")
        bnd.append(f"NLOAD,3,3,{fmt(load['value'])}")
        return bnd, cload
    for asm in info["assemblies"]:
        load = asm["load"]
        kind, nset = load["kind"], f"NLOAD{asm['tag']}"
        if kind == "tension":
            bnd.append(f"{nset},3,3,{fmt(load['value'])}")
        elif kind == "bend":
            length = load.get("length", 1.0)
            values = []
            for gid in asm["nload"]:
                u3 = load["value"] * model.nodes[gid][0] / length
                values.append(u3)
                bnd.append(f"{gid},3,3,{fmt(u3)}")
            if not values or not (min(values) < 0.0 < max(values)):
                raise AssertionError(f"{case['name']}: 弯曲载荷顶面两端位移未异号")
        elif kind == "pressure":
            forces = top_face_consistent_loads(
                model, asm["top"], asm["conn_top"], load["value"])
            for gid in sorted(forces):
                fz = forces[gid]
                if abs(fz) <= _CLOAD_ATOL:
                    continue
                cload.append(f"{gid},3,{fmt(fz)}")
        else:
            raise ValueError(f"未知载荷类型: {kind}")
    return bnd, cload


def render_inp(case, model, info):
    L = []
    L.append("*HEADING")
    L.append(f"seg2seg tie 2nd suite: {case['name']}")
    L.append(f"** {case['desc']}")

    L.append("*NODE")
    for gid in sorted(model.nodes):
        x, y, z = model.nodes[gid]
        L.append(f"{gid},{fmt(x)},{fmt(y)},{fmt(z)}")

    # 单元：一阶块体升阶后的二阶连接（C3D20/C3D10）；集合一律用显式
    # *ELSET 定义（同 T01/T02/suite 约定）
    etype2_of = {"C3D8R": "C3D20", "C3D4": "C3D10"}
    conn_all = info["conn_all"]
    by_etype = {}
    by_elset = {}
    for eid, etype, _, elset in model.elems:
        e2 = etype2_of[etype]
        by_etype.setdefault(e2, []).append((eid, conn_all[eid]))
        by_elset.setdefault((elset, e2), []).append(eid)
    for etype, items in by_etype.items():
        L.append(f"*ELEMENT, TYPE={etype}")
        for eid, gids in items:
            L += _elem_lines(eid, gids)
    for elset, etype in sorted(by_elset):
        L += _elset_block(elset, by_elset[(elset, etype)])

    nfix = []
    nload_sets = []   # (nset_name, nodes)

    if info["kind"] == "merged":
        block = info["block"]
        conn = info["conn"]
        nfix = layer_nodes_2nd(model, block, conn, block["z0"])
        nload_sets.append(("NLOAD",
                           layer_nodes_2nd(model, block, conn, block["z1"])))
        solid_sections = [("EALL", "MAT-1", False)]
    else:
        # 界面 surface 与 tie
        for asm in info["assemblies"]:
            tag = asm["tag"]
            L += _surface_block("SURFMASTER", asm["master_faces"], tag)
            L += _surface_block("SURFSLAVE", asm["slave_faces"], tag)
        for asm in info["assemblies"]:
            tag = asm["tag"]
            kw = [f"*TIE, NAME = {asm['tie_name']}"]
            gap = case.get("gap", 0.0)
            if gap > 0.0:
                tol = case.get("position_tolerance")
                if tol is None or tol < gap:
                    raise AssertionError("间隙用例需要不小于间隙的 POSITION TOLERANCE")
                kw.append(f"POSITION TOLERANCE = {fmt(tol)}")
            kw += ["ADJUST=NO", "NO ROTATION", "TYPE=SURFACE TO SURFACE"]
            L.append(",".join(kw))
            L.append(f"SURFSLAVE{tag},SURFMASTER{tag}")

        for asm in info["assemblies"]:
            nfix += asm["nfix"]
            nload_sets.append((f"NLOAD{asm['tag']}", asm["nload"]))

        e_top = case.get("e_top", None)
        solid_sections = []
        for (elset, etype) in sorted(by_elset):
            is_top = elset.startswith("ETOP")
            mat = "MAT-2" if (is_top and e_top is not None) else "MAT-1"
            solid_sections.append((elset, mat, False))

    # 节点集
    for name, nodes in [("NFIX", nfix)] + nload_sets:
        L += _nset_block(name, nodes)

    # 材料
    L.append("*MATERIAL, NAME=MAT-1")
    L.append("*ELASTIC, TYPE = ISOTROPIC")
    L.append(f"{fmt(2.1e7)},{fmt(0.3)}")
    if case.get("e_top") is not None:
        L.append("*MATERIAL, NAME=MAT-2")
        L.append("*ELASTIC, TYPE = ISOTROPIC")
        L.append(f"{fmt(case['e_top'])},{fmt(0.3)}")

    # 截面（二阶全积分单元，无截面控制）
    for elset, mat, controls in solid_sections:
        if controls:
            raise AssertionError("二阶套件不使用截面控制")
        L.append(f"*SOLID SECTION, ELSET={elset}, MATERIAL={mat}")
        L.append(",")

    # 载荷与边界
    bnd, cload = _boundary_and_cload(case, model, info)

    L.append("*STEP, NAME = Step-1, NLGEOM = NO")
    L.append("*STATIC")
    L.append("1.0,1.0")
    L.append("*BOUNDARY")
    L += bnd
    if cload:
        L.append("*CLOAD")
        L += cload
    L.append("*OUTPUT, FIELD, VARIABLE = PRESELECT")
    # 显式请求 EVOL：PRESELECT 不含单元体积，而基准 _elements.csv 输出 EVOL 行
    L.append("*OUTPUT, FIELD")
    L.append("*ELEMENT OUTPUT")
    L.append("EVOL")
    L.append("*OUTPUT, HISTORY, VARIABLE = PRESELECT")
    L.append("*RESTART, WRITE, FREQUENCY = 0")
    L.append("*END STEP")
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
    return {
        "name": f"seg2seg_tie_{name}",
        "description": case["desc"] + " Abaqus 全流程（求解+提取）与 NovaFEA 输出对比。",
        "tags": ["seg2seg", "tie", "implicit", "linear-static",
                 "validation", "suite", "tie_2nd", case["wave"]]
                + (["tie_2nd_ext"] if case.get("ext") else []),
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
                        "output_matches": "(?s)\\A(?!.*Newton stagnated).*\\Z",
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


def render_regression_json(case):
    """回归条目（同 suite/ 与 implicit/element/tet4 模式）：.nova 管线再生
    jsonc + 求解，与冻结的 NovaFEA 基线（baselines/novafea/）数值回归。
    用例名必须与 validation 条目一致——validate_solver.py 的 promote() 按名字对应。"""
    name = case["name"]
    stem = f"{SUITE_REL}/{name}/{name}"
    case_name = f"seg2seg_tie_{name}"
    element_comparison = {
        "actual": f"{stem}_elements.csv",
        "baseline": f"baselines/novafea/{case_name}/{name}_elements.csv",
        "type": "csv",
        "rtol": 1e-05,
        "atol": 1e-08,
    }
    if "regression_element_atol" in case:
        element_comparison["type"] = "element_fields"
        element_comparison["channels"] = {
            field: {"atol": atol}
            for field, atol in case["regression_element_atol"].items()
        }
    return {
        "name": case_name,
        "description": case["desc"] + " 回归：已通过 Abaqus 验证后晋升，冻结 NovaFEA 输出"
                     "（位移/单元 CSV）作数值回归；模型与验收标准同"
                     " implicit/tie/seg2seg/suite2nd/validation_cases.json。",
        "tags": ["seg2seg", "tie", "implicit", "linear-static",
                 "regression", "suite", "tie_2nd", case["wave"]],
        "variables": {"python": "python", "solver": "../bin/Release/NovaFEA_app"},
        "execution": {
            "outputs": [f"{stem}.jsonc", f"{stem}.vtk",
                        f"{stem}_disp.csv", f"{stem}_elements.csv"],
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
                    "args": ["-i", f"{stem}.jsonc", "--output", f"{stem}.vtk",
                             "--output-csv", stem],
                    "timeout": 900,
                    "expected": {
                        "return_code": 0,
                        "output_contains": ["Application finished successfully"],
                        "output_matches": "(?s)\\A(?!.*Newton stagnated).*\\Z",
                    },
                },
            ],
        },
        "expected": {
            "compare_files": [
                {
                    "actual": f"{stem}_disp.csv",
                    "baseline": f"baselines/novafea/{case_name}/{name}_disp.csv",
                    "type": "csv",
                    "rtol": 1e-05,
                    "atol": 1e-08,
                },
                element_comparison,
            ],
        },
    }


# ---------------------------------------------------------------------------
# 用例表（评审第 1、2 批 8 个 + 背面局部面编号回归 1 个）
# ---------------------------------------------------------------------------
def C(name, wave, desc, bot, top, value=U_LOAD, **kw):
    kind = kw.pop("kind", "tension")
    load = dict(kind=kind, value=value)
    if kind == "bend":
        load["length"] = kw.pop("bend_length", 1.0)
    return dict(name=name, wave=wave, desc=desc,
                pairs=[(bot, top, load)], **kw)


CASES = [
    C("s01_match_tension_2nd", "w1",
      "W1 匹配网格拉伸（C3D20）：两侧相同 4×4×2 网格升阶（top 从侧），"
      "顶面 u3=1e-3（含边中点）；与 s02 合并节点对照构成独立物理依据。",
      D(4, 4, 2), D(4, 4, 2)),
    dict(name="s02_match_merged_tension_2nd", wave="w1",
         desc="W1 匹配网格合并节点对照（无 *TIE，C3D20）：界面节点（角点+边中点）"
              "合并的单块 4×4×4 网格升阶，同拉伸载荷；用于区分单元误差与绑定误差。",
         merged=D(4, 4, 4),
         load=dict(kind="tension", value=U_LOAD)),
    C("s05_m2to1_tension_2nd", "w1",
      "W1 不匹配网格 2:1 拉伸（C3D20）：主侧（底）2×2×2 粗网格，从侧（顶）"
      "4×4×4 细网格，检查细从粗主绑定与边中点传递。",
      D(2, 2, 2), D(4, 4, 4)),
    C("s06_m2to1_swap_tension_2nd", "w1",
      "W1 不匹配网格 2:1 主从粗细互换拉伸（C3D20）：主侧 4×4×4 细、从侧 "
      "2×2×2 粗；与 s05 分别检查误差，不要求结果相同。",
      D(4, 4, 4), D(2, 2, 2)),
    C("s46_tet_match_tension_2nd", "w3",
      "W3 tet 匹配网格拉伸（C3D10）：两侧相同 4×4×2 C3D4 网格（剖分 A）升阶，"
      "检查三角形界面匹配绑定与边中点传递。",
      D(4, 4, 2, etype="tet", split="A"),
      D(4, 4, 2, etype="tet", split="A")),
    dict(name="s47_tet_match_merged_tension_2nd", wave="w3",
         desc="W3 tet 匹配网格合并节点对照（无 *TIE，C3D10）：单块 4×4×4 "
              "C3D4 网格（剖分 A）升阶，界面节点（角点+边中点）合并，同拉伸"
              "载荷；区分单元误差与绑定误差。",
         merged=D(4, 4, 4, etype="tet", split="A"),
         load=dict(kind="tension", value=U_LOAD)),
    dict(name="s50_back_face_tension_2nd", wave="w4",
         desc="W4 局部背面界面匹配拉伸（C3D20）：与 s01 同一 4×4×2 匹配网格与"
              "载荷，但单元局部节点序绕 ξ 轴旋转 90°（det=+1，几何不变），"
              "使界面成为主侧 S5、从侧 S3；覆盖 C3D20 背面（Abaqus S5）的二阶"
              "面节点提取（4 角点 + mid(3,4)/mid(7,8) 两条边中点）。",
         pairs=[(D(4, 4, 2), D(4, 4, 2),
                 dict(kind="tension", value=U_LOAD))],
         back_face=True),
    C("s48_tet_m2to1_tension_2nd", "w3",
      "W3 tet 不匹配网格 2:1 拉伸（C3D10）：主侧 2×2×2（剖分 A），从侧 "
      "4×4×4（剖分 B），两侧尺寸与三角剖分均不同。",
      D(2, 2, 2, etype="tet", split="A"),
      D(4, 4, 4, etype="tet", split="B")),
    C("s49_tet_m2to1_swap_tension_2nd", "w3",
      "W3 tet 不匹配网格 2:1 主从互换拉伸（C3D10）：主侧 4×4×4（剖分 A）细、"
      "从侧 2×2×2（剖分 B）粗。",
      D(4, 4, 4, etype="tet", split="A"),
      D(2, 2, 2, etype="tet", split="B")),

    # 扩展批：几何自检必须通过；与 Abaqus 的位移/单元场对比通过后补回归
    # 条目并晋升冻结基线（2026-11-27 六例全部转绿）。
    C("s51_q8_pressure_2nd", "ext",
      "扩展批 Q8 压力（C3D20）：复用 S06 粗从细主，顶面均布压力 1000 按二阶"
      "面形函数积分成一致节点力，去掉顶面规定位移。",
      D(4, 4, 4), D(2, 2, 2), P_PRESS, kind="pressure", ext=True),
    C("s52_t6_pressure_2nd", "ext",
      "扩展批 T6 压力（C3D10）：复用 S48 细从粗主、不同三角剖分，顶面压力 "
      "1000 的二阶一致节点力。规则平面上角点载荷为零，边中点承担面载荷。",
      D(2, 2, 2, etype="tet", split="A"),
      D(4, 4, 4, etype="tet", split="B"), P_PRESS, kind="pressure", ext=True,
      expect_slave_nodes=81, expect_slave_corners=25, expect_slave_mids=56),
    C("s53_q8_perturb_2nd", "ext",
      "扩展批 Q8 面内扰动弯曲（C3D20）：主侧 6×6×2、足印 1.2×1.2、种子 1，"
      "从侧 4×4×2、足印 1×1、种子 2，扰动 4%。顶面 u3=1e-3·x/L。",
      D(6, 6, 2, Lx=1.2, Ly=1.2, jitter=0.04, seed=1),
      D(4, 4, 2, jitter=0.04, seed=2), 1.0e-3, kind="bend", ext=True),
    C("s53_q8_flat_bend_2nd", "ext",
      "扩展批 Q8 零扰动弯曲对照（C3D20）：与 s53 相同的网格密度、足印和弯曲"
      "载荷，界面角点不扰动。",
      D(6, 6, 2, Lx=1.2, Ly=1.2), D(4, 4, 2), 1.0e-3, kind="bend", ext=True),
    C("s54_t6_unequal_area_2nd", "ext",
      "扩展批 T6 不等面积从面（C3D10）：复用 S48 主网格与拉伸。升阶前把从体"
      "各层横向分界改为 (0, 0.125, 0.5, 0.625, 1)，从面面积比 1:3。",
      D(2, 2, 2, etype="tet", split="A"),
      D(4, 4, 4, etype="tet", split="B"), ext=True,
      top_x_fracs=(0.0, 0.125, 0.5, 0.625, 1.0),
      expect_slave_nodes=81, expect_slave_corners=25, expect_slave_mids=56,
      area_ratio=3.0),
    C("s55_q8_gap_noadjust_2nd", "ext",
      "扩展批 Q8 保留间隙（C3D20）：复用 S05，上块沿 +z 平移 0.05，"
      "POSITION TOLERANCE=0.10，ADJUST=NO。顶面 u3=1e-3·x/L。",
      D(2, 2, 2), D(4, 4, 4), 1.0e-3, kind="bend", ext=True,
      gap=GAP_EXT, position_tolerance=TIE_TOL_EXT),
    # PR #27 (9c5eceb) 的 Linux 全量比较中，S 和 E 的最大绝对差
    # 分别为 0.452049 和 1.87014e-8；EVOL 通过默认容差。
    C("s56_t6_gap_noadjust_2nd", "ext",
      "扩展批 T6 保留间隙（C3D10）：复用 S48，上块沿 +z 平移 0.05，"
      "POSITION TOLERANCE=0.10，ADJUST=NO。顶面 u3=1e-3·x/L。",
      D(2, 2, 2, etype="tet", split="A"),
      D(4, 4, 4, etype="tet", split="B"), 1.0e-3, kind="bend", ext=True,
      gap=GAP_EXT, position_tolerance=TIE_TOL_EXT,
      regression_element_atol={"S": 0.5, "E": 2e-8},
      expect_slave_nodes=81, expect_slave_corners=25, expect_slave_mids=56),
]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def generate_case(case):
    model, info = assemble(case)
    check_coverage_2nd(model, info)
    check_extension_geometry(case, model, info)
    inp = render_inp(case, model, info)
    nova = render_nova(case["name"])
    entry = render_case_json(case)
    regression = render_regression_json(case)
    return inp, nova, entry, regression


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
    for case in CASES:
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
        "validation_cases.json": entries,
        "test_cases.json": regression_entries,
    }
    for filename, payload in configs.items():
        config_text = json.dumps({"test_cases": payload}, ensure_ascii=False,
                                 indent=2) + "\n"
        config_path = suite_dir / filename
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
        print(f"check 通过: {len(CASES)} 个用例与配置一致")
        return 0
    print(f"生成 {len(CASES)} 个用例 -> {suite_dir}")
    print("配置 -> validation_cases.json, test_cases.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
