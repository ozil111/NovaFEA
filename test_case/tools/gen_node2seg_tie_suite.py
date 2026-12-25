#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 node2seg 点面绑定（*TIE, TYPE=NODE TO SURFACE）validation 套件。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_node2seg_tie_suite.py          生成/覆盖全部用例
    python test_case/tools/gen_node2seg_tie_suite.py --check  只校验，不写入

输出（路径相对 test_case/）:
    implicit/tie/node2seg/suite/<case>/<case>.inp
    implicit/tie/node2seg/suite/<case>/import_export.nova
    implicit/tie/node2seg/suite/validation_cases.json
    implicit/tie/node2seg/suite/test_cases.json

范围（Obsidian novafea2026122301_开发线弹性小变形静力分析点面绑定.md）:
    W1 基础正确性 N01–N10
    W2 投影与插值 N11–N19（N11–N13 顶点/边中点/中心权重，N14 偏心点权重四工况，
       N15/N16 相邻主面公共边与多面公共顶点含面片顺序互换，N17 不规则平面四边形，
       N18 翘曲四边形 × 初始间隙，N19 三角形内部重心坐标）
    W3 力学行为与消元 N20–N28（弯曲/扭转/面压力/刚度比/多独立 Tie/三块串联与链式消元）
    W4 几何调整与搜索边界 N40–N49（间隙与穿透的 ADJUST 开关、单侧扰动、整体旋转、
       从面部分超出主面、绑定容差边界、多候选主面及其输入顺序）
    W5 单元组合 N50–N56（C3D8R 与 C3D4 的四/六面体主面与主从互换）

与 seg2seg 套件的差别只有绑定定义:
    主面保持单元型表面（*SURFACE, TYPE=ELEMENT），
    从侧改为节点型表面（*SURFACE, TYPE=NODE）+ *TIE, TYPE=NODE TO SURFACE。
网格、材料、截面、载荷与边界沿用 gen_seg2seg_tie_suite.py 的同一套构建，
因此同一模型只改变绑定类型，便于与 S 系列逐项对照。

N47–N49 属于搜索边界用例：笔记要求先记录 Abaqus 实际绑定的节点与警告，
再确定验收预期；这里只注册模型与同 Abaqus 的数值对比，不预设绑定集合。

所有用例确定性生成：同一用例表永远产生字节级相同的文件。
"""

import argparse
import json
import math
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gen_seg2seg_tie_suite as s2s  # noqa: E402  复用网格/材料/截面/输出渲染

SUITE_REL = "implicit/tie/node2seg/suite"

E0 = s2s.E0
NU = s2s.NU
U_LOAD = s2s.U_LOAD
P_PRESS = s2s.P_PRESS
P_FORCE = s2s.P_FORCE
B_BEND = s2s.B_BEND
T_TORS = s2s.T_TORS
GAP = s2s.GAP
TIE_TOL = s2s.TIE_TOL
BC_U1 = s2s.BC_U1
BC_U2 = s2s.BC_U2
fmt = s2s.fmt

# N14 手算对照（笔记「N14 手算对照」）:
# 单位正方形主面按周向取 A(0,0)、B(1,0)、C(1,1)、D(0,1)，从节点 P 位于 (0.3,0.4)，
# 初始间隙为零，双线性权重 0.42 / 0.18 / 0.12 / 0.28。
N14_CORNERS = (("A", (0.0, 0.0)), ("B", (1.0, 0.0)),
               ("C", (1.0, 1.0)), ("D", (0.0, 1.0)))
N14_SLAVE_XY = ((0.3, 0.4), (0.5, 0.4), (0.5, 0.6), (0.3, 0.6))
N14_MASTER_DEPTH = 1.0   # 主块 z ∈ [-1, 0]，界面为顶面 z=0
N14_SLAVE_HEIGHT = 0.5   # 从块 z ∈ [0, 0.5]，界面为底面 z=0

# W2 探针模型共用的单位正方形主面（与 N14 相同，便于与手算权重对照）
UNIT_CORNERS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
PROBE_MASTER_DEPTH = 1.0
PROBE_SLAVE_HEIGHT = 0.5

# N48 绑定容差边界: 从块绕 y 轴倾斜，使界面节点到主面的距离随 x 线性变化，
# 参考节点（x=0 列）距离 = 间隙 g，容差固定 T48，分别取 g 略小于/等于/略大于 T48。
T48 = 0.1
T48_TILT = 10.0          # 度；距离范围 ≈ g ∓ 0.5·sin10° ≈ g ∓ 0.0868
T48_DELTA = 1e-3         # 略小于/略大于的相对偏移

# N49 多候选主面: 两块主块顶面同高、互不相邻，从块跨在其间，
# x=0 列的从节点到两块主面等距，选择由主面输入顺序决定。
N49_MASTER_LX = 0.8
N49_MASTER_OFFSET = 0.6
N49_SLAVE_Z = 1.1
N49_TOL = 0.5
N49_U1_A = 1.0e-3        # 主块 A 界面节点 u1
N49_U1_B = 2.0e-3        # 主块 B 界面节点 u1


# ---------------------------------------------------------------------------
# 基础装配工具
# ---------------------------------------------------------------------------
def _tie(name, master_faces, slave_nodes, tag="", adjust=False, tolerance=None):
    return {"name": name, "tag": tag, "master_faces": master_faces,
            "slave_nodes": slave_nodes, "adjust": adjust,
            "tolerance": tolerance}


def _rotate_y(p, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x, y, z = p
    return (x * c + z * s, y, -x * s + z * c)


def _footprint(model, nodes):
    return ([model.nodes[g][0] for g in nodes],
            [model.nodes[g][1] for g in nodes])


def _coverage_ok(model, master_nodes, slave_nodes):
    mx, my = _footprint(model, master_nodes)
    sx, sy = _footprint(model, slave_nodes)
    eps = 1e-9
    return not (min(sx) < min(mx) - eps or max(sx) > max(mx) + eps
                or min(sy) < min(my) - eps or max(sy) > max(my) + eps)


# ---------------------------------------------------------------------------
# W2 探针模型：单主单元（界面 = 顶面）+ 单从单元（界面 = 底面）
# ---------------------------------------------------------------------------
def build_hex_probe(model, top_pts, z_bottom, slave_xy, z_slave,
                    slave_height=PROBE_SLAVE_HEIGHT,
                    elset_master="EMASTER", elset_slave="ESLAVE"):
    """top_pts: 主单元顶面（界面）四个角点 (x, y, z)，俯视逆时针；底面统一 z_bottom。"""
    mb, mt = [], []
    for x, y, z in top_pts:
        mb.append(model.add_node(x, y, z_bottom))
        mt.append(model.add_node(x, y, z))
    eid_master = model.add_elem("C3D8R", mb + mt, elset_master)

    sb, st = [], []
    for x, y in slave_xy:
        sb.append(model.add_node(x, y, z_slave))
        st.append(model.add_node(x, y, z_slave + slave_height))
    model.add_elem("C3D8R", sb + st, elset_slave)
    return eid_master, mb, mt, sb


def build_tet_probe(model, tri_pts, apex, slave_xy, z_slave,
                    slave_height=PROBE_SLAVE_HEIGHT,
                    elset_master="EMASTER", elset_slave="ESLAVE"):
    """主单元为 C3D4，界面三角形取局部节点 1-2-3（Abaqus 面 S1）。"""
    tri = [model.add_node(*p) for p in tri_pts]
    apex_node = model.add_node(*apex)
    gids = tri + [apex_node]
    if s2s._signed_volume(model, gids) < 0.0:
        gids[0], gids[1] = gids[1], gids[0]
    eid_master = model.add_elem("C3D4", gids, elset_master)

    sb, st = [], []
    for x, y in slave_xy:
        sb.append(model.add_node(x, y, z_slave))
        st.append(model.add_node(x, y, z_slave + slave_height))
    model.add_elem("C3D8R", sb + st, elset_slave)
    return eid_master, [apex_node], tri, sb


def _probe_info(kind, eid_master, face, nfix, interface_nodes, slave_nodes,
                u1_values, tolerance=None, pin_interface=False):
    bnd = ["NFIX,1,3,0.0"]
    for gid, value in zip(interface_nodes, u1_values):
        bnd.append(f"{gid},1,1,{fmt(value)}")
    if pin_interface:
        # 单个四面体主单元只固定顶点时仍可绕顶点刚体转动，界面节点需完全约束
        for gid in interface_nodes:
            bnd.append(f"{gid},2,2,0.0")
            bnd.append(f"{gid},3,3,0.0")
    return {
        "kind": kind,
        "ties": [_tie("TIE-1", [(eid_master, face)], slave_nodes,
                      tolerance=tolerance)],
        "nsets": [("NFIX", nfix)],
        "bnd": bnd,
        "cload": [],
        "e_top": None,
        "coverage": None,
    }


def _corner_u1(n, active):
    return [U_LOAD if i == active else 0.0 for i in range(n)]


def _bilinear(corners, xi, eta):
    """四角点 (x, y) 的双线性插值，xi/eta ∈ [-1, 1]（与求解器面片参数一致）。"""
    n = [0.25 * (1 - xi) * (1 - eta), 0.25 * (1 + xi) * (1 - eta),
         0.25 * (1 + xi) * (1 + eta), 0.25 * (1 - xi) * (1 + eta)]
    return (sum(n[i] * corners[i][0] for i in range(4)),
            sum(n[i] * corners[i][1] for i in range(4)))


def build_n14(model, corner_label):
    """N14：单个主单元（单位正方形界面）+ 单个从单元（含偏心节点 P）。"""
    master_bottom, master_top = [], []
    for _, (x, y) in N14_CORNERS:
        master_bottom.append(model.add_node(x, y, -N14_MASTER_DEPTH))
        master_top.append(model.add_node(x, y, 0.0))
    master_eid = model.add_elem("C3D8R", master_bottom + master_top, "EMASTER")

    slave_bottom, slave_top = [], []
    for x, y in N14_SLAVE_XY:
        slave_bottom.append(model.add_node(x, y, 0.0))
        slave_top.append(model.add_node(x, y, N14_SLAVE_HEIGHT))
    model.add_elem("C3D8R", slave_bottom + slave_top, "ESLAVE")

    labels = [label for label, _ in N14_CORNERS]
    return model, {
        "kind": "n14",
        "master_faces": [(master_eid, "S2")],
        "slave_nodes": list(slave_bottom),
        "nfix": list(master_bottom),
        "corner_nodes": list(master_top),
        "corner_index": labels.index(corner_label),
        "probe_node": slave_bottom[0],
        "tie_name": "TIE-1",
    }


# ---------------------------------------------------------------------------
# W2/W4 专用装配
# ---------------------------------------------------------------------------
def assemble_probe(case):
    """N11–N13、N17、N18、N19：探针模型（单主单元 + 单从单元）。"""
    model = s2s.Model()
    spec = case["probe"]
    top_pts = [(x, y, z) for x, y, z in spec["master_top"]]
    if spec.get("master_etype") == "tet":
        eid, nfix, interface, slave = build_tet_probe(
            model, spec["master_top"], spec["apex"], spec["slave_xy"],
            spec["slave_z"])
        face = "S1"
        pin = True
    else:
        eid, nfix, interface, slave = build_hex_probe(
            model, top_pts, spec["master_bottom_z"], spec["slave_xy"],
            spec["slave_z"])
        face = "S2"
        pin = False
    u1 = spec["u1"]
    return model, _probe_info("probe", eid, face, nfix, interface, slave, u1,
                              tolerance=spec.get("tolerance"),
                              pin_interface=pin)


def assemble_shared(case):
    """N15/N16：多主面公共边/公共顶点，交换面片输入顺序考察选择稳定性。"""
    model = s2s.Model()
    spec = case["shared"]
    h = spec["H"]
    block = s2s.build_block(model, spec["master"], 0.0, h, "EMASTER")
    faces = s2s.interface_faces(model, block, "top")
    if spec.get("swap"):
        faces = list(reversed(faces))
    nfix = s2s.layer_nodes(block, 0)
    interface = s2s.layer_nodes(block, block["nz"])

    slave_bottom, slave_top = [], []
    for x, y in spec["slave_xy"]:
        slave_bottom.append(model.add_node(x, y, h))
        slave_top.append(model.add_node(x, y, h + PROBE_SLAVE_HEIGHT))
    model.add_elem("C3D8R", slave_bottom + slave_top, "ESLAVE")

    bnd = ["NFIX,1,3,0.0"]
    for gid in interface:
        x, y, _ = model.nodes[gid]
        bnd.append(f"{gid},1,1,{fmt(U_LOAD * (1.0 + x + 0.5 * y))}")
    return model, {
        "kind": "shared",
        "ties": [_tie("TIE-1", faces, slave_bottom)],
        "nsets": [("NFIX", nfix)],
        "bnd": bnd,
        "cload": [],
        "e_top": None,
        "coverage": None,
    }


def assemble_multi_candidate(case):
    """N49：两块互不相邻的候选主面，从块跨在其间；可选交换主面输入顺序。"""
    model = s2s.Model()
    bot_a = s2s.build_block(
        model, s2s.D(2, 2, 2, Lx=N49_MASTER_LX, Ly=1.0,
                     offset=(-N49_MASTER_OFFSET, 0.0)), 0.0, 1.0, "EMA")
    bot_b = s2s.build_block(
        model, s2s.D(2, 2, 2, Lx=N49_MASTER_LX, Ly=1.0,
                     offset=(N49_MASTER_OFFSET, 0.0)), 0.0, 1.0, "EMB")
    faces_a = s2s.interface_faces(model, bot_a, "top")
    faces_b = s2s.interface_faces(model, bot_b, "top")
    faces = (faces_b + faces_a) if case.get("swap") else (faces_a + faces_b)

    top = s2s.build_block(model, s2s.D(4, 2, 1, Lx=0.8, Ly=0.4),
                          N49_SLAVE_Z, N49_SLAVE_Z + 0.5, "ESLAVE")
    slave_nodes = s2s.layer_nodes(top, 0)

    bnd = ["NFIX,1,3,0.0"]
    for gid in s2s.layer_nodes(bot_a, bot_a["nz"]):
        bnd.append(f"{gid},1,1,{fmt(N49_U1_A)}")
    for gid in s2s.layer_nodes(bot_b, bot_b["nz"]):
        bnd.append(f"{gid},1,1,{fmt(N49_U1_B)}")
    return model, {
        "kind": "multi_candidate",
        "ties": [_tie("TIE-1", faces, slave_nodes, tolerance=N49_TOL)],
        "nsets": [("NFIX", s2s.layer_nodes(bot_a, 0) + s2s.layer_nodes(bot_b, 0))],
        "bnd": bnd,
        "cload": [],
        "e_top": None,
        "coverage": None,
    }


def assemble_series(case):
    """N28：三块串联；链式变体让同一自由度在一条约束中为从属、另一条中为主。"""
    model = s2s.Model()
    spec = case["series"]
    bot = s2s.build_block(model, spec["bot"], 0.0, 1.0, "EBOT")
    mid = s2s.build_block(model, spec["mid"], 1.0, 1.0 + spec["mid"]["H"], "EMID")
    z_top = 1.0 + spec["mid"]["H"]
    top = s2s.build_block(model, spec["top"], z_top, z_top + 1.0, "ETOP")

    ties = [_tie("TIE-1", s2s.interface_faces(model, bot, "top"),
                 s2s.layer_nodes(mid, 0))]
    if spec.get("chain"):
        # 主面取中间块的底面：其节点同时是 TIE-1 的从节点 → 链式消元
        ties.append(_tie("TIE-2", s2s.interface_faces(model, mid, "bottom"),
                         s2s.layer_nodes(top, 0), tag="_B",
                         tolerance=spec["chain_tolerance"]))
    else:
        ties.append(_tie("TIE-2", s2s.interface_faces(model, mid, "top"),
                         s2s.layer_nodes(top, 0), tag="_B"))

    bnd = ["NFIX,1,3,0.0", f"NLOAD,3,3,{fmt(U_LOAD)}"]
    return model, {
        "kind": "series",
        "ties": ties,
        "nsets": [("NFIX", s2s.layer_nodes(bot, 0)),
                  ("NLOAD", s2s.layer_nodes(top, top["nz"]))],
        "bnd": bnd,
        "cload": [],
        "e_top": None,
        "coverage": None,
    }


# ---------------------------------------------------------------------------
# 通用双块（可多组）装配
# ---------------------------------------------------------------------------
def layer_nodal_forces(model, block, k, pressure):
    """第 k 层节点的一致节点力（结构化矩形网格 = pressure × 供水面积）。"""
    nx, ny, grid = block["nx"], block["ny"], block["grid"]
    xs = [model.nodes[grid[(i, 0, k)]][0] for i in range(nx + 1)]
    ys = [model.nodes[grid[(0, j, k)]][1] for j in range(ny + 1)]
    wx = [(xs[i + 1 if i < nx else i] - xs[i - 1 if i > 0 else i]) / 2.0
          for i in range(nx + 1)]
    wy = [(ys[j + 1 if j < ny else j] - ys[j - 1 if j > 0 else j]) / 2.0
          for j in range(ny + 1)]
    return [(grid[(i, j, k)], pressure * wx[i] * wy[j])
            for j in range(ny + 1) for i in range(nx + 1)]


def _load_lines(model, asm, nset_name, load, bnd, cload):
    kind, val = load["kind"], load["value"]
    top = asm["top"]
    if kind == "tension":
        bnd.append(f"{nset_name},3,3,{fmt(val)}")
    elif kind == "shear_x":
        bnd.append(f"{nset_name},1,1,{fmt(val)}")
    elif kind == "shear_y":
        bnd.append(f"{nset_name},2,2,{fmt(val)}")
    elif kind == "bend":
        for gid in s2s.layer_nodes(top, top["nz"]):
            bnd.append(f"{gid},3,3,{fmt(val * model.nodes[gid][0])}")
    elif kind == "torsion":
        for gid in s2s.layer_nodes(top, top["nz"]):
            x, y, _ = model.nodes[gid]
            bnd.append(f"{gid},1,1,{fmt(-val * y)}")
            bnd.append(f"{gid},2,2,{fmt(val * x)}")
    elif kind == "pressure":
        for gid, f in s2s.top_face_nodal_forces(model, top, val):
            cload.append(f"{gid},3,{fmt(-f)}")
    elif kind == "slave_node_force":
        # 直接施加在从属界面节点上（区别于 s30 的从体顶面加载）
        for gid, f in layer_nodal_forces(model, top, 0, val):
            cload.append(f"{gid},3,{fmt(f)}")
    else:
        raise ValueError(f"未知载荷类型: {kind}")


def assemble_pairs(case):
    model = s2s.Model()
    pairs = case.get("pairs") or [case["pair"]]
    multi = len(pairs) > 1
    gap = case.get("gap", 0.0)
    adjust = bool(case.get("adjust", False))
    tolerance = case.get("tolerance")
    rotate = case.get("rotate_deg")

    assemblies = []
    for idx, (bot_spec, top_spec, load) in enumerate(pairs):
        tag = f"_{chr(ord('A') + idx)}" if multi else ""
        h_bot = bot_spec.get("H", 1.0)
        h_top = top_spec.get("H", 1.0)
        bot = s2s.build_block(model, bot_spec, 0.0, h_bot, f"EBOT{tag}")
        top = s2s.build_block(model, top_spec, h_bot + gap,
                              h_bot + gap + h_top, f"ETOP{tag}")
        assemblies.append({
            "tag": tag, "bot": bot, "top": top, "load": load,
            "tie": _tie(f"TIE-{idx + 1}", s2s.interface_faces(model, bot, "top"),
                        s2s.layer_nodes(top, 0), tag=tag, adjust=adjust,
                        tolerance=tolerance),
        })

    bnd, cload = [], []
    if case.get("nonzero_bc"):
        bnd += [f"NFIX,1,1,{fmt(BC_U1)}",
                f"NFIX,2,2,{fmt(BC_U2)}",
                "NFIX,3,3,0.0"]
    else:
        bnd.append("NFIX,1,3,0.0")

    nfix, nsets = [], []
    for asm in assemblies:
        nfix += s2s.layer_nodes(asm["bot"], 0)
        nsets.append((f"NLOAD{asm['tag']}", s2s.layer_nodes(asm["top"],
                                                          asm["top"]["nz"])))

    if rotate is not None:
        # 整体旋转模型、载荷与边界：支座为零位移（旋转不变），
        # 载荷取顶面一致节点力并按同一旋转矩阵变换。
        for asm in assemblies:
            if asm["load"]["kind"] != "pressure":
                raise ValueError("旋转用例只支持面压力一致节点力载荷")
        forces = []
        for asm in assemblies:
            for gid, f in s2s.top_face_nodal_forces(model, asm["top"],
                                                   asm["load"]["value"]):
                forces.append((gid, (0.0, 0.0, -f)))
        for gid in list(model.nodes):
            model.nodes[gid] = _rotate_y(model.nodes[gid], rotate)
        for gid, vec in forces:
            rx, ry, rz = _rotate_y(vec, rotate)
            for comp, value in ((1, rx), (2, ry), (3, rz)):
                if value != 0.0:
                    cload.append(f"{gid},{comp},{fmt(value)}")
    else:
        for asm, (name, _) in zip(assemblies, nsets):
            _load_lines(model, asm, name, asm["load"], bnd, cload)

    coverage = None
    if not case.get("allow_outside") and len(assemblies) == 1:
        asm = assemblies[0]
        coverage = (s2s.layer_nodes(asm["bot"], asm["bot"]["nz"]),
                    asm["tie"]["slave_nodes"])

    return model, {
        "kind": "pairs",
        "ties": [asm["tie"] for asm in assemblies],
        "nsets": [("NFIX", nfix)] + nsets,
        "bnd": bnd,
        "cload": cload,
        "e_top": case.get("e_top", E0),
        "coverage": coverage,
    }


def assemble(case):
    if "merged" in case:
        model = s2s.Model()
        block = s2s.build_block(model, case["merged"], 0.0, 2.0, "EALL")
        load = case["load"]
        return model, {
            "kind": "merged",
            "ties": [],
            "nsets": [("NFIX", s2s.layer_nodes(block, 0)),
                      ("NLOAD", s2s.layer_nodes(block, block["nz"]))],
            "bnd": ["NFIX,1,3,0.0", f"NLOAD,3,3,{fmt(load['value'])}"],
            "cload": [],
            "e_top": None,
            "coverage": None,
        }
    if "n14_corner" in case:
        model, raw = build_n14(s2s.Model(), case["n14_corner"])
        bnd = ["NFIX,1,3,0.0"]
        for idx, gid in enumerate(raw["corner_nodes"]):
            value = U_LOAD if idx == raw["corner_index"] else 0.0
            bnd.append(f"{gid},1,1,{fmt(value)}")
        return model, {
            "kind": "n14",
            "ties": [_tie(raw["tie_name"], raw["master_faces"],
                          raw["slave_nodes"])],
            "nsets": [("NFIX", raw["nfix"])],
            "bnd": bnd,
            "cload": [],
            "e_top": None,
            "coverage": None,
        }
    if "probe" in case:
        return assemble_probe(case)
    if "shared" in case:
        return assemble_shared(case)
    if "multi_candidate" in case:
        return assemble_multi_candidate(case)
    if "series" in case:
        return assemble_series(case)
    return assemble_pairs(case)


def check_model(model, info):
    if info["kind"] == "merged":
        return
    for tie in info["ties"]:
        if not tie["master_faces"]:
            raise AssertionError("主面面片为空")
        if not tie["slave_nodes"]:
            raise AssertionError("从侧节点集为空")
    coverage = info.get("coverage")
    if coverage is None:
        return
    master_nodes, slave_nodes = coverage
    # 从节点足印必须落在主面足印内（点面绑定逐点投影，超出即漏绑）
    if not _coverage_ok(model, master_nodes, slave_nodes):
        raise AssertionError("从侧节点足印超出主面足印，覆盖不完整")


# ---------------------------------------------------------------------------
# INP 渲染
# ---------------------------------------------------------------------------
def render_ties(ties):
    L = []
    for tie in ties:
        tag = tie["tag"]
        L += s2s._surface_block("SURFMASTER", tie["master_faces"], tag)
        L += s2s._nset_block(f"_SURF_SURFSLAVE{tag}", tie["slave_nodes"])
        L.append(f"*SURFACE, TYPE=NODE, NAME=SURFSLAVE{tag}")
        L.append(f"_SURF_SURFSLAVE{tag}")
        kw = [f"*TIE, NAME = {tie['name']}"]
        if tie["tolerance"] is not None:
            kw.append(f"POSITION TOLERANCE = {fmt(tie['tolerance'])}")
        kw.append("ADJUST=YES" if tie["adjust"] else "ADJUST=NO")
        kw.append("TYPE=NODE TO SURFACE")
        L.append(",".join(kw))
        L.append(f"SURFSLAVE{tag},SURFMASTER{tag}")
    return L


def render_inp(case, model, info):
    L = ["*HEADING", f"node2seg tie suite: {case['name']}", f"** {case['desc']}"]

    L.append("*NODE")
    for gid in sorted(model.nodes):
        x, y, z = model.nodes[gid]
        L.append(f"{gid},{fmt(x)},{fmt(y)},{fmt(z)}")

    # 单元：按类型分块；集合一律显式 *ELSET（NovaFEA 解析器不注册 *ELEMENT 的
    # ELSET= 参数，隐式集合会导致 SOLID SECTION 找不到 ELSET）
    by_etype = {}
    for eid, etype, gids, _ in model.elems:
        by_etype.setdefault(etype, []).append((eid, gids))
    for etype, items in by_etype.items():
        L.append(f"*ELEMENT, TYPE={etype}")
        for eid, gids in items:
            L.append(f"{eid}," + ",".join(str(g) for g in gids))
    by_elset = {}
    for eid, etype, _, elset in model.elems:
        by_elset.setdefault((elset, etype), []).append(eid)
    for elset, etype in sorted(by_elset):
        L += s2s._elset_block(elset, by_elset[(elset, etype)])

    # 绑定：主面为单元型表面，从侧为节点型表面
    L += render_ties(info["ties"])

    # 节点集
    for name, nodes in info["nsets"]:
        L += s2s._nset_block(name, nodes)

    # 材料与截面
    e_top = info.get("e_top")
    L.append("*MATERIAL, NAME=MAT-1")
    L.append("*ELASTIC, TYPE = ISOTROPIC")
    L.append(f"{fmt(E0)},{fmt(NU)}")
    if e_top is not None and e_top != E0:
        L.append("*MATERIAL, NAME=MAT-2")
        L.append("*ELASTIC, TYPE = ISOTROPIC")
        L.append(f"{fmt(e_top)},{fmt(NU)}")

    if any(e[1] == "C3D8R" for e in model.elems):
        L.append("*SECTION CONTROLS, NAME = EC-1, HOURGLASS = ENHANCED, "
                 "SECOND ORDER ACCURACY = YES, KINEMATIC SPLIT = AVERAGE STRAIN, "
                 "ELEMENT DELETION = NO")
        L.append("1.0,1.0")
    for elset, etype in sorted(by_elset):
        mat = ("MAT-2" if (e_top is not None and e_top != E0
                           and elset.startswith("ETOP")) else "MAT-1")
        if etype == "C3D8R":
            L.append(f"*SOLID SECTION, ELSET={elset}, CONTROLS = EC-1, "
                     f"MATERIAL={mat}")
        else:
            L.append(f"*SOLID SECTION, ELSET={elset}, MATERIAL={mat}")
        L.append(",")

    bnd, cload = info["bnd"], info["cload"]

    L.append("*STEP, NAME = Step-1, NLGEOM = NO")
    L.append("*STATIC")
    L.append("1.0,1.0")
    if bnd:
        L.append("*BOUNDARY")
        L += bnd
    if cload:
        L.append("*CLOAD")
        L += cload
    L.append("*OUTPUT, FIELD, VARIABLE = PRESELECT")
    # 显式请求 EVOL：PRESELECT 不含单元体积，而两侧 _elements.csv 都输出 EVOL 行
    L.append("*OUTPUT, FIELD")
    L.append("*ELEMENT OUTPUT")
    L.append("EVOL")
    L.append("*OUTPUT, HISTORY, VARIABLE = PRESELECT")
    L.append("*RESTART, WRITE, FREQUENCY = 0")
    L.append("*END STEP")
    return "\n".join(L) + "\n"


def render_nova(name):
    return ("# NovaFEA 预处理管线: Abaqus inp -> NovaFEA jsonc\n"
            f"import {SUITE_REL}/{name}/{name}.inp\n"
            "info\n"
            f"save {SUITE_REL}/{name}/{name}.jsonc\n")


def render_case_json(case):
    name = case["name"]
    stem = f"{SUITE_REL}/{name}/{name}"
    output_matches = "(?s)\\A(?!.*Newton stagnated).*\\Z"
    counts = case.get("expect_tie_counts")
    if counts:
        # 约束条数检查：仅看位移发现不了重复约束（N15/N16）
        output_matches = (
            "(?s)\\A(?!.*Newton stagnated).*"
            f"{counts['tied']} tied / {counts['untied']} untied secondary node\\(s\\)"
            ".*\\Z")
    return {
        "name": f"node2seg_tie_{name}",
        "description": case["desc"] + " Abaqus 全流程（求解+提取）与 NovaFEA 输出对比。",
        "tags": ["node2seg", "tie", "implicit", "linear-static",
                 "validation", "suite", case["wave"]],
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
                        "output_matches": output_matches,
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
    """回归条目（同 seg2seg/tet4 模式）：.nova 管线再生 jsonc + 求解，
    与冻结的 NovaFEA 基线（baselines/novafea/）数值回归。用例名必须与
    validation 条目一致——validate_solver.py 的 promote() 按名字对应。"""
    name = case["name"]
    stem = f"{SUITE_REL}/{name}/{name}"
    case_name = f"node2seg_tie_{name}"
    output_matches = "(?s)\\A(?!.*Newton stagnated).*\\Z"
    counts = case.get("expect_tie_counts")
    if counts:
        output_matches = (
            "(?s)\\A(?!.*Newton stagnated).*"
            f"{counts['tied']} tied / {counts['untied']} untied secondary node\\(s\\)"
            ".*\\Z")
    return {
        "name": case_name,
        "description": case["desc"] + " 回归：已通过 Abaqus 验证后晋升，冻结 NovaFEA 输出"
                     "（位移/单元 CSV）作数值回归；模型与验收标准同"
                     " implicit/tie/node2seg/suite/validation_cases.json。",
        "tags": ["node2seg", "tie", "implicit", "linear-static",
                 "regression", "suite", case["wave"]],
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
                        "output_matches": output_matches,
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
                {
                    "actual": f"{stem}_elements.csv",
                    "baseline": f"baselines/novafea/{case_name}/{name}_elements.csv",
                    "type": "csv",
                    "rtol": 1e-05,
                    "atol": 1e-08,
                },
            ],
        },
    }


# ---------------------------------------------------------------------------
# 用例表
# ---------------------------------------------------------------------------
def D(nx, ny, nz, **kw):
    spec = dict(div=(nx, ny, nz))
    spec.update(kw)
    return spec


def C(name, wave, desc, bot, top, kind, value=None, **kw):
    load = dict(kind=kind)
    if value is not None:
        load["value"] = value
    return dict(name=name, wave=wave, desc=desc, pair=(bot, top, load), **kw)


def P(name, wave, desc, probe, **kw):
    return dict(name=name, wave=wave, desc=desc, probe=probe, **kw)


def _unit_probe(slave_xy, active, desc, **kw):
    return P(kw.pop("name"), "w2", desc, dict(
        master_top=[(x, y, 0.0) for x, y in UNIT_CORNERS],
        master_bottom_z=-PROBE_MASTER_DEPTH,
        slave_xy=list(slave_xy),
        slave_z=0.0,
        u1=_corner_u1(4, active),
    ), **kw)


def _w2_corner_cases(prefix, slave_xy, corner, desc):
    return _unit_probe(slave_xy, corner, desc, name=f"{prefix}_{'abcd'[corner]}")


def _irregular_case(active):
    corners = ((0.0, 0.0), (1.2, 0.1), (1.1, 0.9), (-0.1, 0.8))
    px, py = _bilinear(corners, -0.3, 0.4)
    slave_xy = ((px, py), (px + 0.1, py), (px + 0.1, py + 0.1), (px, py + 0.1))
    label = "ABCD"[active]
    return P(f"n17_irregular_{label.lower()}", "w2",
             "W2 N17 不规则平面四边形：从已知自然坐标 (xi,eta)=(-0.3,0.4) 正算物理点 "
             f"P≈({px:.6g},{py:.6g}) 作为从节点，仅角点 {label} 施加 u1=1e-3、"
             "其余三角点 u1=0，由 P 的 u1 读出权重（手算 A 0.195 / B 0.105 / "
             "C 0.245 / D 0.455）。",
             dict(master_top=[(x, y, 0.0) for x, y in corners],
                  master_bottom_z=-PROBE_MASTER_DEPTH,
                  slave_xy=list(slave_xy),
                  slave_z=0.0,
                  u1=_corner_u1(4, active)))


def _warped_case(name, warp, gap, tolerance=None):
    corners = ((0.0, 0.0, 0.0), (1.0, 0.0, warp), (1.0, 1.0, 0.0), (0.0, 1.0, -warp))
    slave_xy = ((0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7))
    tol_desc = (f"，POSITION TOLERANCE={fmt(tolerance)} 使四个从节点全部绑定"
                if tolerance is not None else "")
    return P(name, "w2",
             f"W2 N18 翘曲四边形：主面四角 z 偏移 ±{fmt(warp)}（翘曲量），"
             f"从节点底面位于 z={fmt(gap)}（初始间隙），四角分别施加 "
             f"u1=1e-3/2e-3/3e-3/4e-3 以区分不同投影方式下的权重分配{tol_desc}。",
             dict(master_top=list(corners),
                  master_bottom_z=-PROBE_MASTER_DEPTH,
                  slave_xy=list(slave_xy),
                  slave_z=gap,
                  u1=[1.0e-3, 2.0e-3, 3.0e-3, 4.0e-3],
                  tolerance=tolerance))


def _triangle_case(active):
    tri = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    slave_xy = ((0.25, 0.25), (0.45, 0.25), (0.45, 0.45), (0.25, 0.45))
    label = "ABC"[active]
    return P(f"n19_tri_{label.lower()}", "w2",
             "W2 N19 三角形内部：主单元 C3D4，界面三角形 A(0,0)、B(1,0)、C(0,1)，"
             f"从节点 P(0.25,0.25) 位于内部；仅 {label} 施加 u1=1e-3、其余两点 u1=0，"
             "由 P 的 u1 读出重心坐标（手算 A 0.5 / B 0.25 / C 0.25）。",
             dict(master_etype="tet",
                  master_top=list(tri),
                  apex=(0.2, 0.2, -1.0),
                  slave_xy=list(slave_xy),
                  slave_z=0.0,
                  u1=_corner_u1(3, active)))


def _t48_case(name, gap, tolerance, desc):
    return dict(
        name=name, wave="w4",
        desc=desc,
        pair=(D(2, 2, 2),
              D(4, 4, 2, tilt=T48_TILT, tilt_about_z=1.0 + gap, H=1.0),
              dict(kind="tension", value=U_LOAD)),
        gap=gap,
        tolerance=tolerance,
    )


CASES = [
    # ---------------- W1 基础正确性 ----------------
    C("n01_match_tension", "w1",
      "W1 匹配网格拉伸：两侧相同 4×4×2 网格（top 从侧），顶面 u3=1e-3；"
      "与 n02 合并节点对照构成独立物理依据。",
      D(4, 4, 2), D(4, 4, 2), "tension", U_LOAD),
    dict(name="n02_match_merged_tension", wave="w1",
         desc="W1 匹配网格合并节点对照（无 *TIE）：界面节点合并的单块 4×4×4 网格，"
              "同拉伸载荷；用于区分单元误差与绑定误差。",
         merged=D(4, 4, 4), load=dict(kind="tension", value=U_LOAD)),
    C("n03_match_shear_x", "w1",
      "W1 匹配网格 x 向剪切：两侧相同 4×4×2 网格，顶面 u1=1e-3。",
      D(4, 4, 2), D(4, 4, 2), "shear_x", U_LOAD),
    C("n04_match_shear_y", "w1",
      "W1 匹配网格 y 向剪切：两侧相同 4×4×2 网格，顶面 u2=1e-3。",
      D(4, 4, 2), D(4, 4, 2), "shear_y", U_LOAD),
    C("n05_m2to1_tension", "w1",
      "W1 不匹配网格 2:1 拉伸：主侧（底）2×2×2 粗网格，从侧（顶）4×4×4 细网格。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD),
    C("n06_m2to1_swap_tension", "w1",
      "W1 不匹配网格 2:1 主从粗细互换拉伸：主侧 4×4×4 细、从侧 2×2×2 粗；"
      "与 n05 分别对照各自的 Abaqus 解，不要求两者相等。",
      D(4, 4, 4), D(2, 2, 2), "tension", U_LOAD),
    C("n07_m3to2_tension", "w1",
      "W1 不匹配网格 3:2 拉伸：主侧 2×2×2，从侧 3×3×3。",
      D(2, 2, 2), D(3, 3, 3), "tension", U_LOAD),
    C("n08_m5to3_tension", "w1",
      "W1 不匹配网格 5:3 拉伸：主侧 3×3×3，从侧 5×5×5。",
      D(3, 3, 3), D(5, 5, 5), "tension", U_LOAD),
    C("n09_m2to1_shear_x", "w1",
      "W1 不匹配网格 2:1 x 向剪切：主侧 2×2×2，从侧 4×4×4。",
      D(2, 2, 2), D(4, 4, 4), "shear_x", U_LOAD),
    C("n10_m2to1_shear_y", "w1",
      "W1 不匹配网格 2:1 y 向剪切：主侧 2×2×2，从侧 4×4×4。",
      D(2, 2, 2), D(4, 4, 4), "shear_y", U_LOAD),

    # ---------------- W2 投影与插值 ----------------
    # N11 主面顶点：唯一非零权重为 1
    _w2_corner_cases("n11_vertex", ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
                     0, "W2 N11 从节点位于主面顶点 A(0,0)：仅 A 施加 u1=1e-3、"
                        "其余三角点 u1=0，权重应为 1（唯一非零权重）。"),
    _w2_corner_cases("n11_vertex", ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
                     1, "W2 N11 从节点位于主面顶点 A(0,0)：仅 B 施加 u1=1e-3，"
                        "A 的权重为 1 时 P 的 u1 应为 0。"),
    _w2_corner_cases("n11_vertex", ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
                     2, "W2 N11 从节点位于主面顶点 A(0,0)：仅 C 施加 u1=1e-3，"
                        "A 的权重为 1 时 P 的 u1 应为 0。"),
    _w2_corner_cases("n11_vertex", ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
                     3, "W2 N11 从节点位于主面顶点 A(0,0)：仅 D 施加 u1=1e-3，"
                        "A 的权重为 1 时 P 的 u1 应为 0。"),
    # N12 直边中点：两端权重各 1/2
    _w2_corner_cases("n12_edge_mid",
                     ((0.5, 0.0), (0.8, 0.0), (0.8, 0.4), (0.5, 0.4)),
                     0, "W2 N12 从节点位于主面直边 AB 中点 (0.5,0)：仅 A 施加 "
                        "u1=1e-3，权重应为 1/2。"),
    _w2_corner_cases("n12_edge_mid",
                     ((0.5, 0.0), (0.8, 0.0), (0.8, 0.4), (0.5, 0.4)),
                     1, "W2 N12 从节点位于主面直边 AB 中点 (0.5,0)：仅 B 施加 "
                        "u1=1e-3，权重应为 1/2。"),
    _w2_corner_cases("n12_edge_mid",
                     ((0.5, 0.0), (0.8, 0.0), (0.8, 0.4), (0.5, 0.4)),
                     2, "W2 N12 从节点位于主面直边 AB 中点 (0.5,0)：仅 C 施加 "
                        "u1=1e-3，P 的 u1 应为 0（不在该边上）。"),
    _w2_corner_cases("n12_edge_mid",
                     ((0.5, 0.0), (0.8, 0.0), (0.8, 0.4), (0.5, 0.4)),
                     3, "W2 N12 从节点位于主面直边 AB 中点 (0.5,0)：仅 D 施加 "
                        "u1=1e-3，P 的 u1 应为 0（不在该边上）。"),
    # N13 矩形中心：四角权重各 1/4
    _w2_corner_cases("n13_center",
                     ((0.5, 0.5), (0.8, 0.5), (0.8, 0.8), (0.5, 0.8)),
                     0, "W2 N13 从节点位于主面矩形中心 (0.5,0.5)：仅 A 施加 "
                        "u1=1e-3，权重应为 1/4。"),
    _w2_corner_cases("n13_center",
                     ((0.5, 0.5), (0.8, 0.5), (0.8, 0.8), (0.5, 0.8)),
                     1, "W2 N13 从节点位于主面矩形中心 (0.5,0.5)：仅 B 施加 "
                        "u1=1e-3，权重应为 1/4。"),
    _w2_corner_cases("n13_center",
                     ((0.5, 0.5), (0.8, 0.5), (0.8, 0.8), (0.5, 0.8)),
                     2, "W2 N13 从节点位于主面矩形中心 (0.5,0.5)：仅 C 施加 "
                        "u1=1e-3，权重应为 1/4。"),
    _w2_corner_cases("n13_center",
                     ((0.5, 0.5), (0.8, 0.5), (0.8, 0.8), (0.5, 0.8)),
                     3, "W2 N13 从节点位于主面矩形中心 (0.5,0.5)：仅 D 施加 "
                        "u1=1e-3，权重应为 1/4。"),
    # N14 偏心点权重（四个角点各一次）
    dict(name="n14_offcenter_a", wave="w2", n14_corner="A",
         desc="W2 N14 偏心点权重（角点 A）：单位正方形主面 A(0,0)、B(1,0)、C(1,1)、"
              "D(0,1)，从节点 P(0.3,0.4) 零间隙；仅 A 施加 u1=1e-3、其余三角点 "
              "u1=0，由 P 的 u1 读出权重（手算 0.42）。"),
    dict(name="n14_offcenter_b", wave="w2", n14_corner="B",
         desc="W2 N14 偏心点权重（角点 B）：同上模型，仅 B 施加 u1=1e-3"
              "（手算权重 0.18）。"),
    dict(name="n14_offcenter_c", wave="w2", n14_corner="C",
         desc="W2 N14 偏心点权重（角点 C）：同上模型，仅 C 施加 u1=1e-3"
              "（手算权重 0.12）。"),
    dict(name="n14_offcenter_d", wave="w2", n14_corner="D",
         desc="W2 N14 偏心点权重（角点 D）：同上模型，仅 D 施加 u1=1e-3"
              "（手算权重 0.28）。"),
    # N15 相邻主面公共边 / N16 多面公共顶点（含面片输入顺序互换）
    dict(name="n15_shared_edge", wave="w2",
         desc="W2 N15 相邻主面公共边：主侧 2×1×1 两个单元共享 x=0 边，从单元两个"
              "底面节点正好落在该公共边上；界面节点按 u1=1e-3·(1+x+0.5y) 施加"
              "可区分位移，附加约束条数检查（4 绑定 / 0 未绑）。",
         shared=dict(master=D(2, 1, 1), H=1.0,
                     slave_xy=((0.0, -0.2), (0.2, -0.2), (0.2, 0.2), (0.0, 0.2))),
         expect_tie_counts=dict(tied=4, untied=0)),
    dict(name="n15_shared_edge_swapped", wave="w2",
         desc="W2 N15 相邻主面公共边（交换主面面片输入顺序）：同 n15_shared_edge 模型，"
              "主面面片顺序反转，检查结果是否稳定、约束条数是否不变。",
         shared=dict(master=D(2, 1, 1), H=1.0,
                     slave_xy=((0.0, -0.2), (0.2, -0.2), (0.2, 0.2), (0.0, 0.2)),
                     swap=True),
         expect_tie_counts=dict(tied=4, untied=0)),
    dict(name="n16_shared_vertex", wave="w2",
         desc="W2 N16 多面公共顶点：主侧 2×2×1 四个单元共享中心顶点 (0,0)，从单元"
              "一个底面节点正好落在该顶点；界面节点按 u1=1e-3·(1+x+0.5y) 施加"
              "可区分位移，附加约束条数检查（4 绑定 / 0 未绑）。",
         shared=dict(master=D(2, 2, 1), H=1.0,
                     slave_xy=((0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2))),
         expect_tie_counts=dict(tied=4, untied=0)),
    dict(name="n16_shared_vertex_swapped", wave="w2",
         desc="W2 N16 多面公共顶点（交换主面面片输入顺序）：同 n16_shared_vertex 模型，"
              "主面面片顺序反转，检查结果是否稳定、约束条数是否不变。",
         shared=dict(master=D(2, 2, 1), H=1.0,
                     slave_xy=((0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)),
                     swap=True),
         expect_tie_counts=dict(tied=4, untied=0)),
    # N17 不规则平面四边形（四个角点各一次）
    _irregular_case(0), _irregular_case(1), _irregular_case(2), _irregular_case(3),
    # N18 翘曲四边形 × 初始间隙
    _warped_case("n18_warp_s_gap0", 0.05, 0.0),
    _warped_case("n18_warp_s_gap", 0.05, 0.05),
    _warped_case("n18_warp_l_gap0", 0.20, 0.0, tolerance=0.1),
    _warped_case("n18_warp_l_gap", 0.20, 0.05),
    # N19 三角形内部（三个角点各一次）
    _triangle_case(0), _triangle_case(1), _triangle_case(2),

    # ---------------- W3 力学行为与消元 ----------------
    C("n20_bend_m2to1", "w3",
      "W3 非匹配弯曲（参考 s20）：2:1 不匹配网格，顶面 u3=2e-3·x 线性位移场，"
      "放大界面非均匀变形。",
      D(2, 2, 2), D(4, 4, 4), "bend", B_BEND),
    C("n21_torsion_m2to1", "w3",
      "W3 非匹配扭转（参考 s24）：主侧 4×4×4，从侧 8×8×8，"
      "顶面 u1=-2e-3·y、u2=2e-3·x。",
      D(4, 4, 4), D(8, 8, 8), "torsion", T_TORS),
    C("n22_pressure_m2to1", "w3",
      "W3 均布压力（参考 s25）：2:1 不匹配网格，从体顶面一致节点力 p=1000（-z），"
      "检查面载传递。NovaFEA 暂不支持 *DLOAD，以一致节点力等价施加。",
      D(2, 2, 2), D(4, 4, 4), "pressure", P_PRESS),
    C("n23_matratio10_tension", "w3",
      "W3 材料刚度比 10（参考 s27）：从侧 E=2.1e6、主侧 E=2.1e7，2:1 不匹配拉伸。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD, e_top=2.1e6),
    C("n24_matratio1000_tension", "w3",
      "W3 材料刚度比 1000（参考 s28）：从侧 E=2.1e4、主侧 E=2.1e7，2:1 不匹配拉伸。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD, e_top=2.1e4),
    C("n25_nonzero_bc_tension", "w3",
      "W3 主侧非零位移边界：底面 u1=2e-4、u2=1e-4 预定位移 + 顶面 u3=1e-3，"
      "检查消元时主侧指定位移直接参与插值及右端修正。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD, nonzero_bc=True),
    C("n26_slave_node_force", "w3",
      "W3 从属界面节点直接施加集中力：2:1 不匹配网格，从侧界面节点一致节点力"
      "（+z 合力 21000，σ=21000），区别于 s30 的从体顶面加载，直接检查从属载荷变换。",
      D(2, 2, 2), D(4, 4, 4), "slave_node_force", P_FORCE),
    dict(name="n27_multi_tie", wave="w3",
         desc="W3 两组独立绑定（参考 s31）：同模型两组独立 2:1 双块绑定，"
              "A 组拉伸、B 组 x 向剪切，检查两组是否互相干扰。",
         pairs=[
             (D(2, 2, 2, offset=(-0.75, 0.0)),
              D(4, 4, 4, offset=(-0.75, 0.0)),
              dict(kind="tension", value=U_LOAD)),
             (D(2, 2, 2, offset=(0.75, 0.0)),
              D(4, 4, 4, offset=(0.75, 0.0)),
              dict(kind="shear_x", value=U_LOAD)),
         ]),
    dict(name="n28_three_blocks", wave="w3",
         desc="W3 三块串联绑定：底块 2×2×2、中块与顶块 4×4×2，"
              "TIE-1 绑定底块顶面与中块底面节点，TIE-2 绑定中块顶面与顶块底面节点，"
              "检查跨界面传力。",
         series=dict(bot=D(2, 2, 2), mid=D(4, 4, 2, H=1.0), top=D(4, 4, 2))),
    dict(name="n28_chain", wave="w3",
         desc="W3 三块串联链式消元：中间块取薄层 H=0.05，TIE-2 的主面改为中间块"
              "底面（POSITION TOLERANCE=0.5），使中块底面节点既是 TIE-1 的从节点"
              "又是 TIE-2 的主节点，检查链式消元展开；顶块取 3×3 网格、Lx=Ly=0.75，"
              "使 TIE-2 从节点投影落在主面面片中心（唯一候选面片），避免等距离面片歧义。",
         series=dict(bot=D(2, 2, 2), mid=D(4, 4, 1, H=0.05),
                     top=D(3, 3, 2, Lx=0.75, Ly=0.75),
                     chain=True, chain_tolerance=0.5)),

    # ---------------- W4 几何调整与搜索边界 ----------------
    C("n40_gap_adjust_tension", "w4",
      "W4 正间隙 + ADJUST=YES（参考 s40）：法向间隙 0.05，POSITION TOLERANCE=0.5，"
      "从节点重定位后拉伸。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD,
      gap=GAP, adjust=True, tolerance=TIE_TOL),
    C("n41_gap_noadjust_tension", "w4",
      "W4 正间隙 + ADJUST=NO（参考 s41）：法向间隙 0.05，POSITION TOLERANCE=0.5，"
      "不移动从节点，检查含间隙约束的施加。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD,
      gap=GAP, adjust=False, tolerance=TIE_TOL),
    C("n42_penetration_adjust_tension", "w4",
      "W4 初始穿透 + ADJUST=YES：穿透量 0.05（与 n40 相同绝对距离），"
      "POSITION TOLERANCE=0.5，从节点重定位后拉伸，检查方向影响。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD,
      gap=-GAP, adjust=True, tolerance=TIE_TOL),
    C("n43_penetration_noadjust_tension", "w4",
      "W4 初始穿透 + ADJUST=NO：穿透量 0.05（与 n41 相同绝对距离），"
      "POSITION TOLERANCE=0.5，不移动从节点，检查方向影响。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD,
      gap=-GAP, adjust=False, tolerance=TIE_TOL),
    C("n44_perturb_slave_tension", "w4",
      "W4 仅扰动从侧网格：主侧 1.2×1.2（6×6×2）规则网格，从侧 1.0×1.0（4×4×2）"
      "界面内部节点面内扰动 ±4% 单元尺寸（确定性），分离从点位置变化的影响。",
      D(6, 6, 2, Lx=1.2, Ly=1.2),
      D(4, 4, 2, jitter=0.04, seed=2), "tension", U_LOAD),
    C("n45_perturb_master_tension", "w4",
      "W4 仅扰动主侧网格：主侧 1.2×1.2（6×6×2）界面内部节点面内扰动 ±4% 单元尺寸"
      "（确定性），从侧 1.0×1.0（4×4×2）规则网格，分离主面畸变的影响。",
      D(6, 6, 2, Lx=1.2, Ly=1.2, jitter=0.04, seed=1),
      D(4, 4, 2), "tension", U_LOAD),
    C("n46_tilt_tension", "w4",
      "W4 倾斜界面：模型、载荷与边界同步绕 y 轴旋转 20°（支座全约束为零位移，"
      "载荷为顶面一致节点力并按同一旋转矩阵变换），2:1 不匹配网格；"
      "比较在同一旋转坐标系下进行。",
      D(2, 2, 2), D(4, 4, 4), "pressure", P_PRESS, rotate_deg=20.0),
    C("n47_slave_outside_master", "w4",
      "W4 从面部分超出主面：主侧 1.0×1.0（2×2×2），从侧 1.0×1.0（4×4×2）整体平移 "
      "(0.25,0)，使从节点同时出现面内（x=-0.25/0/0.25）、边界（x=0.5）与面外"
      "（x=0.75）三种位置，观察边缘处理；先记录 Abaqus 实际绑定的节点与警告。",
      D(2, 2, 2), D(4, 4, 2, offset=(0.25, 0.0)), "tension", U_LOAD,
      allow_outside=True),
    _t48_case("n48_tol_below", T48 * (1.0 - T48_DELTA), T48,
              "W4 绑定容差边界（距离略小于容差）：从块绕 y 轴倾斜 10°，"
              "POSITION TOLERANCE=0.1，x=0 列参考节点距离 0.0999（略小于容差），"
              "部分从节点超出容差。"),
    _t48_case("n48_tol_equal", T48, T48,
              "W4 绑定容差边界（距离等于容差）：从块绕 y 轴倾斜 10°，"
              "POSITION TOLERANCE=0.1，x=0 列参考节点距离在数值上等于容差 0.1，"
              "是否绑定取决于浮点舍入，属边界情形；部分从节点超出容差。"),
    _t48_case("n48_tol_above", T48 * (1.0 + T48_DELTA), T48,
              "W4 绑定容差边界（距离略大于容差）：从块绕 y 轴倾斜 10°，"
              "POSITION TOLERANCE=0.1，x=0 列参考节点距离 0.1001（略大于容差），"
              "部分从节点超出容差。"),
    _t48_case("n48_tol_default", T48, None,
              "W4 绑定容差边界（默认容差）：同 n48_tol_equal 模型但不显式指定 "
              "POSITION TOLERANCE，检查默认容差下的绑定集合。"),
    dict(name="n49_multi_candidate", wave="w4", multi_candidate=True,
         desc="W4 多个候选主面：两块互不相邻的 2×2×2 主块（x∈[-1,-0.2] 与 "
              "[0.2,1]）顶面同高，从块跨在其间；x=0 列从节点到两块主面等距，"
              "两块主面分别施加 u1=1e-3 与 2e-3 以便从响应辨认所选主面，"
              "POSITION TOLERANCE=0.5。"),
    dict(name="n49_multi_candidate_swapped", wave="w4", multi_candidate=True,
         swap=True,
         desc="W4 多个候选主面（交换输入顺序）：同 n49_multi_candidate 模型，"
              "主面面片输入顺序反转，检查等距候选主面的选择是否随输入顺序改变。"),

    # ---------------- W5 单元组合 ----------------
    C("n50_tet4_match_tension", "w5",
      "W5 tet4–tet4 匹配网格拉伸（参考 s46）：两侧相同 4×4×2 C3D4 网格、相同三角剖分"
      "（剖分 A），检查三角形主面的匹配绑定。",
      D(4, 4, 2, etype="tet", split="A"),
      D(4, 4, 2, etype="tet", split="A"), "tension", U_LOAD),
    C("n51_tet4_m2to1_tension", "w5",
      "W5 tet4–tet4 不匹配网格 2:1 拉伸（参考 s48）：主侧 2×2×2（剖分 A），"
      "从侧 4×4×4（剖分 B），两侧尺寸与三角剖分均不同。",
      D(2, 2, 2, etype="tet", split="A"),
      D(4, 4, 4, etype="tet", split="B"), "tension", U_LOAD),
    C("n52_tet4_m2to1_swap_tension", "w5",
      "W5 tet4–tet4 不匹配网格 2:1 主从互换拉伸（参考 s49）：主侧 4×4×4（剖分 A）细、"
      "从侧 2×2×2（剖分 B）粗。",
      D(4, 4, 4, etype="tet", split="A"),
      D(2, 2, 2, etype="tet", split="B"), "tension", U_LOAD),
    C("n53_tet4slave_hex8master_tension", "w5",
      "W5 tet4 从侧 + hex8 主侧拉伸（参考 s50）：主侧 C3D8R 2×2×2，从侧 C3D4 4×4×4"
      "（剖分 B），检查四边形主面与三角形从侧节点的耦合。",
      D(2, 2, 2),
      D(4, 4, 4, etype="tet", split="B"), "tension", U_LOAD),
    C("n54_tet4slave_hex8master_match_tension", "w5",
      "W5 tet4 从侧 + hex8 主侧匹配网格拉伸：两侧同为 4×4×2，主侧 C3D8R、"
      "从侧 C3D4（剖分 B）。",
      D(4, 4, 2),
      D(4, 4, 2, etype="tet", split="B"), "tension", U_LOAD),
    C("n55_hex8slave_tet4master_tension", "w5",
      "W5 hex8 从侧 + tet4 主侧拉伸（参考 s51，n53 反向配置）：主侧 C3D4 2×2×2"
      "（剖分 A），从侧 C3D8R 4×4×4，检查三角形主面的插值。",
      D(2, 2, 2, etype="tet", split="A"),
      D(4, 4, 4), "tension", U_LOAD),
    C("n56_hex8slave_tet4master_match_tension", "w5",
      "W5 hex8 从侧 + tet4 主侧匹配网格拉伸：两侧同为 4×4×2，主侧 C3D4（剖分 A）、"
      "从侧 C3D8R。",
      D(4, 4, 2, etype="tet", split="A"),
      D(4, 4, 2), "tension", U_LOAD),
]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def generate_case(case):
    model, info = assemble(case)
    check_model(model, info)
    return render_inp(case, model, info), render_nova(case["name"]), \
        render_case_json(case), render_regression_json(case)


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
    print(f"配置 -> {', '.join(configs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
