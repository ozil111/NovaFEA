#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 seg2seg 面面绑定（*TIE, surface to surface）大规模 validation 套件。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_seg2seg_tie_suite.py          生成/覆盖全部用例
    python test_case/tools/gen_seg2seg_tie_suite.py --check  只校验，不写入

输出（路径相对 test_case/）:
    contact_implicit/seg2seg/suite/<case>/<case>.inp
    contact_implicit/seg2seg/suite/<case>/import_export.nova
    contact_implicit/seg2seg/suite/validation_cases.json
    contact_implicit/seg2seg/suite/test_cases.json

模型范围（对齐 Obsidian 面面绑定开发.md「大规模测试」第一批）:
    三维小变形线弹性、平面界面、从侧完整覆盖。载荷为确定性位移场或等价节点力
    （NovaFEA 暂不支持 *DLOAD，面压力以一致节点力施加）。所有用例确定性生成：
    同一用例表永远产生字节级相同的文件。

四波推进（40 用例）:
    w1 基准: 匹配/不匹配网格拉伸与双向剪切, 含合并节点对照与主从互换
    w2 传力: 弯曲（三档网格收敛）、扭转、面压力、刚度反差、非零指定位移、
             从侧施力、多独立 Tie
    w3 几何: 间隙+ADJUST 开关、网格扰动、面内旋转、tet4–tet4 / tet4–hex8
    w4 交叉: 不匹配+间隙+面压力、扰动+弯曲、旋转+剪切、刚度反差+弯曲

NLGEOM 变体（*_lg，对应 Obsidian novafea_绑定大变形支持.md）:
    与线性用例同模型同载荷，*STEP 改为 NLGEOM=YES（jsonc 的 nlgeom 由
    AbaqusParser 解析 INP 自动写入）；*STATIC 后收紧场方程收敛容差
    （*CONTROLS, PARAMETERS=FIELD，Abaqus 默认收敛条件留下的微小位移误差
    会在小 S11 分量上放大）；tags 含 seg2segLG 可用 --tag seg2segLG
    单独运行。已通过 Abaqus 验证并晋升回归，test_cases.json 同名注册。
"""

import argparse
import json
import math
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 物理与建模常量
# ---------------------------------------------------------------------------
E0 = 2.1e7          # 主侧弹性模量（同 T01 MATERIAL-1）
NU = 0.3
U_LOAD = 1.0e-3    # 常规位移加载幅值
P_PRESS = 1000.0   # 面压力（等价节点力，-z）
P_FORCE = 21000.0   # 从侧顶面等价节点拉力合力（A=1 -> sigma=21000, eps=1e-3）
B_BEND = 2.0e-3    # 弯曲: 顶面 u3 = B*(x-xc)
T_TORS = 2.0e-3    # 扭转: 顶面 u1 = -T*(y-yc), u2 = T*(x-xc)
GAP = 0.05         # 法向初始间隙
TIE_TOL = 0.5      # 间隙用例的 tie 位置容差
BC_U1 = 2.0e-4     # 非零指定位移用例
BC_U2 = 1.0e-4

# 六面体 -> 6 个四面体的固定剖分（1-based 局部节点号，C3D8 顺序）。
# 两种剖分分别使用体对角线 1-7 与 2-8；结构化编号下各自保持网格协调，
# 且两侧界面三角剖分不同（s48/s49 的「不同三角剖分」要求）。
TET_SPLIT_A = ((1, 2, 3, 7), (1, 3, 4, 7), (1, 4, 8, 7), (1, 8, 5, 7),
               (1, 5, 6, 7), (1, 6, 2, 7))
TET_SPLIT_B = ((1, 2, 5, 8), (2, 5, 6, 8), (2, 6, 7, 8), (2, 3, 7, 8),
               (2, 3, 4, 8), (1, 2, 4, 8))
# Abaqus C3D4 面定义: S1=1-2-3, S2=1-4-2, S3=2-4-3, S4=3-4-1
TET_FACES = ((1, 2, 3), (1, 4, 2), (2, 4, 3), (3, 4, 1))

SUITE_REL = "contact_implicit/seg2seg/suite"


def fmt(v):
    return f"{v:.12g}"


def jitter_of(i, j, seed):
    """(i,j) 的确定性面内扰动系数，各向 [-1,1)。列一致：同一 (i,j) 不同层相同。"""
    def h(a, b, c):
        x = math.sin(a * 127.1 + b * 311.7 + c * 74.7) * 43758.5453
        return x - math.floor(x)
    return 2.0 * h(i, j, seed) - 1.0, 2.0 * h(j, i, seed + 17.0) - 1.0


# ---------------------------------------------------------------------------
# 网格构建
# ---------------------------------------------------------------------------
class Model:
    def __init__(self):
        self.nodes = {}          # gid -> (x, y, z)
        self._next_node = 1
        self.elems = []          # (eid, etype, gids, elset)
        self._next_elem = 1

    def add_node(self, x, y, z):
        gid = self._next_node
        self._next_node += 1
        self.nodes[gid] = (x, y, z)
        return gid

    def add_elem(self, etype, gids, elset):
        eid = self._next_elem
        self._next_elem += 1
        self.elems.append((eid, etype, list(gids), elset))
        return eid

    def elem_of(self, eid):
        return self.elems[eid - 1]


def build_block(model, spec, z0, z1, elset):
    """结构化块体网格，注册进 model。

    spec 字段:
        div=(nx,ny,nz)  每方向单元数
        Lx, Ly           足印边长（默认 1，块体居中于原点+offset）
        H                块高（默认 1）
        theta            面内旋转角（度，绕块体中心）
        jitter           面内扰动幅值（单元尺寸的分数，仅内部节点，列一致）
        seed             扰动种子
        offset=(ox,oy)   足印中心平移（多 Tie 用例）
        etype            'hex'（C3D8R）或 'tet'（C3D4）
        split            'A'|'B'（仅 tet）
        tilt              面外倾斜角（度，绕过 (ox, ·, tilt_about_z) 的 y 轴向轴
                          旋转全部节点；两侧块体同角同轴时界面成对平行，
                          法向间隙 = 竖直偏移 × cos(tilt)）
        tilt_about_z      旋转轴 z（与 tilt 配合使用；s41_1 取为各自界面 z，
                          使界面平面通过原界面位置）
    返回 dict(grid, nx, ny, nz, z0, z1, eids, etype)
    """
    nx, ny, nz = spec["div"]
    lx = spec.get("Lx", 1.0)
    ly = spec.get("Ly", 1.0)
    theta = math.radians(spec.get("theta", 0.0))
    amp = spec.get("jitter", 0.0)
    seed = float(spec.get("seed", 0))
    ox, oy = spec.get("offset", (0.0, 0.0))
    tilt = math.radians(spec.get("tilt", 0.0))
    tzp = spec.get("tilt_about_z", 0.0)
    dx, dy, dz = lx / nx, ly / ny, (z1 - z0) / nz
    ct, st = math.cos(theta), math.sin(theta)
    tct, tst = math.cos(tilt), math.sin(tilt)

    grid = {}
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                u = -lx / 2 + i * dx
                v = -ly / 2 + j * dy
                if amp and 0 < i < nx and 0 < j < ny:
                    rx, ry = jitter_of(i, j, seed)
                    u += rx * amp * dx
                    v += ry * amp * dy
                if theta:
                    ru, rv = u * ct - v * st, u * st + v * ct
                else:
                    ru, rv = u, v
                x, z = ru + ox, z0 + k * dz
                if tilt:
                    # 绕过 (ox, ·, tzp) 的 y 轴向轴旋转
                    dx0, dz0 = x - ox, z - tzp
                    x = ox + dx0 * tct + dz0 * tst
                    z = tzp - dx0 * tst + dz0 * tct
                grid[(i, j, k)] = model.add_node(x, rv + oy, z)

    hex_conn = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                hex_conn.append((
                    grid[(i, j, k)], grid[(i + 1, j, k)],
                    grid[(i + 1, j + 1, k)], grid[(i, j + 1, k)],
                    grid[(i, j, k + 1)], grid[(i + 1, j, k + 1)],
                    grid[(i + 1, j + 1, k + 1)], grid[(i, j + 1, k + 1)],
                ))

    eids = []
    if spec.get("etype", "hex") == "hex":
        for c in hex_conn:
            eids.append(model.add_elem("C3D8R", c, elset))
    else:
        split = TET_SPLIT_A if spec.get("split", "A") == "A" else TET_SPLIT_B
        for c in hex_conn:
            for loc in split:
                tet = [c[t - 1] for t in loc]
                if _signed_volume(model, tet) < 0.0:
                    tet[0], tet[1] = tet[1], tet[0]
                eids.append(model.add_elem("C3D4", tet, elset))
    return {"grid": grid, "nx": nx, "ny": ny, "nz": nz,
            "z0": z0, "z1": z1, "eids": eids,
            "etype": spec.get("etype", "hex"),
            "tilt": tilt, "tilt_ox": ox, "tilt_zp": tzp}


def _signed_volume(model, gids):
    pts = [model.nodes[g] for g in gids]
    (x0, y0, z0) = pts[0]
    a = [pts[1][d] - pts[0][d] for d in range(3)]
    b = [pts[2][d] - pts[0][d] for d in range(3)]
    c = [pts[3][d] - pts[0][d] for d in range(3)]
    det = (a[0] * (b[1] * c[2] - b[2] * c[1])
           - a[1] * (b[0] * c[2] - b[2] * c[0])
           + a[2] * (b[0] * c[1] - b[1] * c[0]))
    return det / 6.0


def interface_faces(model, block, side):
    """界面（block 的 z0 底面 / z1 顶面）上的单元面标签。

    返回 [(eid, face_label)]；hex 底面=S1 顶面=S2，tet 按 C3D4 面定义判定。
    tilt 块的界面绕 y 轴倾斜：原 z=zf 面上的点旋转后满足 z' = f(x')，
    用平面方程替代常量 z 判定（tilt=0 时退化为原常量判定）。
    """
    zf = block["z0"] if side == "bottom" else block["z1"]
    tilt = block.get("tilt", 0.0)
    ox = block.get("tilt_ox", 0.0)
    tzp = block.get("tilt_zp", zf)
    eps = 1e-7
    if tilt:
        ct, st = math.cos(tilt), math.sin(tilt)

        def face_z(x):
            # 正旋转 (见 build_block) 的逆: 由 x' 反解原 dx0, 再得面点 z'
            dx0 = ((x - ox) - (zf - tzp) * st) / ct
            return tzp - dx0 * st + (zf - tzp) * ct
    else:
        def face_z(x):
            return zf
    out = []
    for eid in block["eids"]:
        _, etype, gids, _ = model.elem_of(eid)
        on = [g for g in gids
              if abs(model.nodes[g][2] - face_z(model.nodes[g][0])) <= eps]
        if etype == "C3D8R":
            if len(on) == 4:
                out.append((eid, "S1" if side == "bottom" else "S2"))
        else:
            if len(on) == 3:
                face_set = set(on)
                for fidx, face in enumerate(TET_FACES):
                    if {gids[t - 1] for t in face} == face_set:
                        out.append((eid, f"S{fidx + 1}"))
                        break
                else:
                    raise AssertionError("tet 界面面片未匹配到 C3D4 面定义")
    return out


def layer_nodes(block, k):
    return [block["grid"][(i, j, k)]
            for j in range(block["ny"] + 1) for i in range(block["nx"] + 1)]


def top_face_nodal_forces(model, block, pressure):
    """结构化网格顶面的一致节点力（矩形/平行四边形网格 = p * 供水面积）。

    权重取自边界行节点坐标（扰动/旋转用例不与面压力组合，此实现覆盖当前表）。
    返回 [(gid, force)]，force = pressure * w。
    """
    nx, ny, grid = block["nx"], block["ny"], block["grid"]
    k = block["nz"]
    xs = [model.nodes[grid[(i, 0, k)]][0] for i in range(nx + 1)]
    ys = [model.nodes[grid[(0, j, k)]][1] for j in range(ny + 1)]
    wx = [(xs[i + 1 if i < nx else i] - xs[i - 1 if i > 0 else i]) / 2.0
          for i in range(nx + 1)]
    wy = [(ys[j + 1 if j < ny else j] - ys[j - 1 if j > 0 else j]) / 2.0
          for j in range(ny + 1)]
    return [(grid[(i, j, k)], pressure * wx[i] * wy[j])
            for j in range(ny + 1) for i in range(nx + 1)]


# ---------------------------------------------------------------------------
# 用例装配
# ---------------------------------------------------------------------------
def assemble(case):
    """构建 model 与装配信息。返回 (model, info)。"""
    model = Model()
    if "merged" in case:
        spec = case["merged"]
        block = build_block(model, spec, 0.0, 2.0, "EALL")
        return model, {"kind": "merged", "block": block}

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
        assemblies.append({
            "tag": tag, "bot": bot, "top": top, "load": load,
            "tie_name": f"TIE-{idx + 1}",
            "master_faces": interface_faces(model, bot, "top"),
            "slave_faces": interface_faces(model, top, "bottom"),
            "nfix": layer_nodes(bot, 0),
            "nload": layer_nodes(top, top["nz"]),
        })
    return model, {"kind": "pairs", "assemblies": assemblies}


def check_coverage(model, info):
    """从侧完整覆盖校验：从面节点必须落在主面足印内（含旋转/扰动后）。"""
    if info["kind"] != "pairs":
        return
    for asm in info["assemblies"]:
        bot, top = asm["bot"], asm["top"]
        mx = [model.nodes[g][0] for g in layer_nodes(bot, bot["nz"])]
        my = [model.nodes[g][1] for g in layer_nodes(bot, bot["nz"])]
        sx = [model.nodes[g][0] for g in layer_nodes(top, 0)]
        sy = [model.nodes[g][1] for g in layer_nodes(top, 0)]
        eps = 1e-9
        if (min(sx) < min(mx) - eps or max(sx) > max(mx) + eps
                or min(sy) < min(my) - eps or max(sy) > max(my) + eps):
            raise AssertionError("从面足印超出主面足印，覆盖不完整")
        if not asm["master_faces"] or not asm["slave_faces"]:
            raise AssertionError("界面面片为空")


# ---------------------------------------------------------------------------
# INP 渲染
# ---------------------------------------------------------------------------
def _wrap_ids(ids):
    lines = []
    for start in range(0, len(ids), 16):
        chunk = ids[start:start + 16]
        lines.append(",".join(str(i) for i in chunk))
    return lines


def _elset_block(name, ids):
    return [f"*ELSET, ELSET={name}"] + _wrap_ids(ids)


def _nset_block(name, ids):
    return [f"*NSET, NSET={name}"] + _wrap_ids(ids)


def _surface_block(name, faces, tag):
    groups = {}
    for eid, face in faces:
        groups.setdefault(face, []).append(eid)
    if not groups:
        raise AssertionError(f"surface {name} 无面片")
    lines = []
    for face in sorted(groups):
        lines += _elset_block(f"_SURF_{name}{tag}_{face}", groups[face])
    lines.append(f"*SURFACE, NAME={name}{tag}, TYPE=ELEMENT")
    for face in sorted(groups):
        lines.append(f"_SURF_{name}{tag}_{face},{face}")
    return lines


def render_inp(case, model, info):
    L = []
    L.append("*HEADING")
    L.append(f"seg2seg tie suite: {case['name']}")
    L.append(f"** {case['desc']}")

    L.append("*NODE")
    for gid in sorted(model.nodes):
        x, y, z = model.nodes[gid]
        L.append(f"{gid},{fmt(x)},{fmt(y)},{fmt(z)}")

    # 单元：按单元类型分块；集合一律用显式 *ELSET 定义（与 T01/T02 相同，
    # NovaFEA 解析器不注册 *ELEMENT 的 ELSET= 参数，隐式集合会导致
    # SOLID SECTION 找不到 ELSET，单元在导出时被丢弃）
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
        L += _elset_block(elset, by_elset[(elset, etype)])

    nfix = []
    nload_sets = []   # (nset_name, nodes)

    if info["kind"] == "merged":
        block = info["block"]
        nfix = layer_nodes(block, 0)
        nload_sets.append(("NLOAD", layer_nodes(block, block["nz"])))
        solid_sections = [("EALL", "MAT-1", block["etype"] == "hex")]
    else:
        # 界面 surface 与 tie
        for asm in info["assemblies"]:
            tag = asm["tag"]
            L += _surface_block("SURFMASTER", asm["master_faces"], tag)
            L += _surface_block("SURFSLAVE", asm["slave_faces"], tag)
        for asm in info["assemblies"]:
            tag = asm["tag"]
            kw = [f"*TIE, NAME = {asm['tie_name']}"]
            if case.get("gap", 0.0) > 0.0:
                kw.append(f"POSITION TOLERANCE = {fmt(TIE_TOL)}")
            kw.append("ADJUST=YES" if case.get("adjust") else "ADJUST=NO")
            kw += ["NO ROTATION", "TYPE=SURFACE TO SURFACE"]
            L.append(",".join(kw))
            L.append(f"SURFSLAVE{tag},SURFMASTER{tag}")

        for asm in info["assemblies"]:
            nfix += asm["nfix"]
            nload_sets.append((f"NLOAD{asm['tag']}", asm["nload"]))

        e_top = case.get("e_top", E0)
        solid_sections = []
        for (elset, etype) in sorted(by_elset):
            is_top = elset.startswith("ETOP")
            mat = "MAT-2" if (is_top and e_top != E0) else "MAT-1"
            solid_sections.append((elset, mat, etype == "C3D8R"))

    # 节点集
    for name, nodes in [("NFIX", nfix)] + nload_sets:
        L += _nset_block(name, nodes)

    # 材料
    L.append("*MATERIAL, NAME=MAT-1")
    L.append("*ELASTIC, TYPE = ISOTROPIC")
    L.append(f"{fmt(E0)},{fmt(NU)}")
    if case.get("e_top", E0) != E0:
        L.append("*MATERIAL, NAME=MAT-2")
        L.append("*ELASTIC, TYPE = ISOTROPIC")
        L.append(f"{fmt(case['e_top'])},{fmt(NU)}")

    # 截面
    has_hex = any(e[1] == "C3D8R" for e in model.elems)
    if has_hex:
        L.append("*SECTION CONTROLS, NAME = EC-1, HOURGLASS = ENHANCED, "
                 "SECOND ORDER ACCURACY = YES, KINEMATIC SPLIT = AVERAGE STRAIN, "
                 "ELEMENT DELETION = NO")
        L.append("1.0,1.0")
    for elset, mat, controls in solid_sections:
        if controls:
            L.append(f"*SOLID SECTION, ELSET={elset}, CONTROLS = EC-1, "
                     f"MATERIAL={mat}")
        else:
            L.append(f"*SOLID SECTION, ELSET={elset}, MATERIAL={mat}")
        L.append(",")

    # 载荷与边界
    bnd, cload = render_loads(case, model, info)

    L.append(f"*STEP, NAME = Step-1, "
             f"NLGEOM = {'YES' if case.get('nlgeom') else 'NO'}")
    L.append("*STATIC")
    L.append("1.0,1.0")
    if case.get("nlgeom"):
        # Abaqus 默认收敛条件留下的微小位移误差会在较小的 S11 分量上被放大，
        # 收紧场方程收敛容差（Obsidian novafea_绑定大变形支持.md）
        L.append("*CONTROLS, PARAMETERS=FIELD")
        L.append("1.e-8,1.e-8")
    if bnd:
        L.append("*BOUNDARY")
        L += bnd
    if cload:
        L.append("*CLOAD")
        L += cload
    L.append("*OUTPUT, FIELD, VARIABLE = PRESELECT")
    # 显式请求 EVOL：PRESELECT 不含单元体积，而 NovaFEA 与 Abaqus 基准的
    # _elements.csv 都输出 EVOL 行（线性与 NLGEOM、hex 与 tet 一致）
    L.append("*OUTPUT, FIELD")
    L.append("*ELEMENT OUTPUT")
    L.append("EVOL")
    L.append("*OUTPUT, HISTORY, VARIABLE = PRESELECT")
    L.append("*RESTART, WRITE, FREQUENCY = 0")
    L.append("*END STEP")
    return "\n".join(L) + "\n"


def render_loads(case, model, info):
    """返回 (BOUNDARY 数据行, CLOAD 数据行)。"""
    bnd, cload = [], []

    if info["kind"] == "merged":
        loads = [(case["load"], "NLOAD", info["block"])]
        bnd.append("NFIX,1,3,0.0")
    else:
        loads = [(asm["load"], f"NLOAD{asm['tag']}", asm["top"])
                 for asm in info["assemblies"]]
        if case.get("nonzero_bc"):
            bnd += [f"NFIX,1,1,{fmt(BC_U1)}",
                    f"NFIX,2,2,{fmt(BC_U2)}",
                    "NFIX,3,3,0.0"]
        else:
            bnd.append("NFIX,1,3,0.0")

    for load, nset, top in loads:
        kind, val = load["kind"], load["value"]
        if kind == "tension":
            bnd.append(f"{nset},3,3,{fmt(val)}")
        elif kind == "shear_x":
            bnd.append(f"{nset},1,1,{fmt(val)}")
        elif kind == "shear_y":
            bnd.append(f"{nset},2,2,{fmt(val)}")
        elif kind == "bend":
            for gid in layer_nodes(top, top["nz"]):
                x = model.nodes[gid][0]
                bnd.append(f"{gid},3,3,{fmt(val * x)}")
        elif kind == "torsion":
            for gid in layer_nodes(top, top["nz"]):
                x, y, _ = model.nodes[gid]
                bnd.append(f"{gid},1,1,{fmt(-val * y)}")
                bnd.append(f"{gid},2,2,{fmt(val * x)}")
        elif kind == "pressure":
            for gid, f in top_face_nodal_forces(model, top, val):
                cload.append(f"{gid},3,{fmt(-f)}")
        elif kind == "slave_force":
            for gid, f in top_face_nodal_forces(model, top, val):
                cload.append(f"{gid},3,{fmt(f)}")
        else:
            raise ValueError(f"未知载荷类型: {kind}")
    return bnd, cload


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
        "tags": (["seg2seg", "tie", "implicit",
                  "nonlinear-static" if case.get("nlgeom") else "linear-static",
                  "validation", "suite", case["wave"]]
                 + (["seg2segLG"] if case.get("nlgeom") else [])),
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
    """回归条目（同 element/tet4 模式）：.nova 管线再生 jsonc + 求解，
    与冻结的 NovaFEA 基线（baselines/novafea/）数值回归。用例名必须与
    validation 条目一致——validate_solver.py 的 promote() 按名字对应。"""
    name = case["name"]
    stem = f"{SUITE_REL}/{name}/{name}"
    case_name = f"seg2seg_tie_{name}"
    nlgeom = case.get("nlgeom", False)
    tags = ["seg2seg", "tie", "implicit",
            "nonlinear-static" if nlgeom else "linear-static",
            "regression", "suite", case["wave"]]
    if nlgeom:
        tags.append("seg2segLG")
    return {
        "name": case_name,
        "description": case["desc"] + " 回归：已通过 Abaqus 验证后晋升，冻结 NovaFEA 输出"
                     "（位移/单元 CSV）作数值回归；模型与验收标准同"
                     " contact_implicit/seg2seg/suite/validation_cases.json。",
        "tags": tags,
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
                        "output_contains": [
                            *(["Nonlinear static solver completed."]
                              if case.get("nlgeom", False) else []),
                            "Application finished successfully",
                        ],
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
# 用例表（40 个线性 + 40 个 NLGEOM 变体）
# ---------------------------------------------------------------------------
def D(nx, ny, nz, **kw):
    spec = dict(div=(nx, ny, nz))
    spec.update(kw)
    return spec


def C(name, wave, desc, bot, top, kind, value=None, **kw):
    load = dict(kind=kind)
    if value is not None:
        load["value"] = value
    return dict(name=name, wave=wave, desc=desc, pairs=[(bot, top, load)], **kw)


CASES = [
    # ---------------- w1 基准 ----------------
    C("s01_match_tension", "w1",
      "W1 匹配网格拉伸：两侧相同 4×4×2 网格（top 从侧），顶面 u3=1e-3；"
      "与 s02 合并节点对照构成独立物理依据。",
      D(4, 4, 2), D(4, 4, 2), "tension", U_LOAD),
    dict(name="s02_match_merged_tension", wave="w1",
         desc="W1 匹配网格合并节点对照（无 *TIE）：界面节点合并的单块 4×4×4 网格，"
              "同拉伸载荷；用于区分单元误差与绑定误差。",
         merged=D(4, 4, 4), load=dict(kind="tension", value=U_LOAD)),
    C("s03_match_shear_x", "w1",
      "W1 匹配网格 x 向剪切：两侧相同 4×4×2 网格，顶面 u1=1e-3。",
      D(4, 4, 2), D(4, 4, 2), "shear_x", U_LOAD),
    C("s04_match_shear_y", "w1",
      "W1 匹配网格 y 向剪切：两侧相同 4×4×2 网格，顶面 u2=1e-3。",
      D(4, 4, 2), D(4, 4, 2), "shear_y", U_LOAD),
    C("s05_m2to1_tension", "w1",
      "W1 不匹配网格 2:1 拉伸：主侧（底）2×2×2 粗网格，从侧（顶）4×4×4 细网格。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD),
    C("s06_m2to1_swap_tension", "w1",
      "W1 不匹配网格 2:1 主从粗细互换拉伸：主侧 4×4×4 细、从侧 2×2×2 粗；"
      "与 s05 分别检查误差，不要求结果相同。",
      D(4, 4, 4), D(2, 2, 2), "tension", U_LOAD),
    C("s07_m3to2_tension", "w1",
      "W1 不匹配网格 3:2 拉伸：主侧 2×2×2，从侧 3×3×3。",
      D(2, 2, 2), D(3, 3, 3), "tension", U_LOAD),
    C("s08_m5to3_tension", "w1",
      "W1 不匹配网格 5:3 拉伸：主侧 3×3×3，从侧 5×5×5。",
      D(3, 3, 3), D(5, 5, 5), "tension", U_LOAD),
    C("s09_m2to1_shear_x", "w1",
      "W1 不匹配网格 2:1 x 向剪切：主侧 2×2×2，从侧 4×4×4。",
      D(2, 2, 2), D(4, 4, 4), "shear_x", U_LOAD),
    C("s10_m2to1_shear_y", "w1",
      "W1 不匹配网格 2:1 y 向剪切：主侧 2×2×2，从侧 4×4×4。",
      D(2, 2, 2), D(4, 4, 4), "shear_y", U_LOAD),
    C("s11_m2to1_swap_shear_x", "w1",
      "W1 不匹配网格 2:1 主从粗细互换 x 向剪切：主侧 4×4×4 细、从侧 2×2×2 粗。",
      D(4, 4, 4), D(2, 2, 2), "shear_x", U_LOAD),

    # ---------------- w2 传力 ----------------
    C("s20_bend_m2to1_l1", "w2",
      "W2 不匹配网格弯曲（收敛第 1 档）：2:1，顶面 u3=2e-3·x 线性位移场。",
      D(2, 2, 2), D(4, 4, 4), "bend", B_BEND),
    C("s21_bend_m2to1_l2", "w2",
      "W2 不匹配网格弯曲（收敛第 2 档）：主侧 4×4×4，从侧 8×8×8。",
      D(4, 4, 4), D(8, 8, 8), "bend", B_BEND),
    C("s22_bend_m2to1_l3", "w2",
      "W2 不匹配网格弯曲（收敛第 3 档）：主侧 6×6×6，从侧 12×12×12。",
      D(6, 6, 6), D(12, 12, 12), "bend", B_BEND),
    C("s23_bend_match", "w2",
      "W2 匹配网格弯曲：两侧相同 4×4×4 网格，顶面线性位移场。",
      D(4, 4, 4), D(4, 4, 4), "bend", B_BEND),
    C("s24_torsion_m2to1_l2", "w2",
      "W2 不匹配网格扭转：主侧 4×4×4，从侧 8×8×8，顶面 u1=-2e-3·y、u2=2e-3·x。",
      D(4, 4, 4), D(8, 8, 8), "torsion", T_TORS),
    C("s25_pressure_m2to1", "w2",
      "W2 不匹配网格面压力：p=1000（-z）。NovaFEA 暂不支持 *DLOAD，"
      "以顶面一致节点力等价施加（A=1 合力 1000）。",
      D(2, 2, 2), D(4, 4, 4), "pressure", P_PRESS),
    C("s26_pressure_match", "w2",
      "W2 匹配网格面压力：p=1000（-z），一致节点力等价施加。",
      D(4, 4, 2), D(4, 4, 2), "pressure", P_PRESS),
    C("s27_matratio10_tension", "w2",
      "W2 弹模比 10 拉伸：从侧 E=2.1e6，主侧 E=2.1e7，2:1 不匹配网格。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD, e_top=2.1e6),
    C("s28_matratio1000_tension", "w2",
      "W2 弹模比 1000 拉伸：从侧 E=2.1e4，主侧 E=2.1e7，2:1 不匹配网格。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD, e_top=2.1e4),
    C("s29_nonzero_bc_tension", "w2",
      "W2 非零指定位移：底面 u1=2e-4、u2=1e-4 预定位移 + 顶面 u3=1e-3，"
      "检查消元时主侧指定位移的载荷变换。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD, nonzero_bc=True),
    C("s30_slave_force_tension", "w2",
      "W2 从侧施力：从侧顶面一致节点拉力（+z 合力 21000，σ=21000），"
      "检查消元时从侧载荷变换。",
      D(2, 2, 2), D(4, 4, 4), "slave_force", P_FORCE),
    dict(name="s31_multi_tie", wave="w2",
         desc="W2 多个独立 Tie：同模型两组独立 2:1 双块绑定，A 组拉伸、B 组 x 向剪切，"
              "检查数据隔离、漏装配与重复处理。",
         pairs=[
             (D(2, 2, 2, offset=(-0.75, 0.0)),
              D(4, 4, 4, offset=(-0.75, 0.0)),
              dict(kind="tension", value=U_LOAD)),
             (D(2, 2, 2, offset=(0.75, 0.0)),
              D(4, 4, 4, offset=(0.75, 0.0)),
              dict(kind="shear_x", value=U_LOAD)),
         ]),

    # ---------------- w3 几何 ----------------
    C("s40_gap_adjust_tension", "w3",
      "W3 初始间隙+ADJUST=YES：法向间隙 0.05，POSITION TOLERANCE=0.5，"
      "从节点重定位后拉伸。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD,
      gap=GAP, adjust=True),
    C("s41_gap_noadjust_tension", "w3",
      "W3 初始间隙+ADJUST=NO：法向间隙 0.05，POSITION TOLERANCE=0.5，"
      "不移动从节点，检查含间隙约束的施加。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD,
      gap=GAP, adjust=False),
    # 倾斜界面变体: 两块界面绕 y 轴同步倾斜 10° (主从面成对平行, 满足
    # 等权采样的平行面要求), 法向间隙 GAP·cos10°; n_ms 与全局轴斜交,
    # 检查保留间隙耦合在非轴对齐法向下的生成与符号。
    # 主面足印放大到 1.1: 法向投影相对竖直对齐有 GAP·tan10° 的面内错位,
    # 放大后主面的法向投影仍完整覆盖从面足印
    C("s41_1", "w3",
      "W3 间隙+ADJUST=NO+倾斜界面：两块界面绕 y 轴同步倾斜 10°（成对"
      "平行，法向间隙 0.05·cos10°），主面足印放大到 1.1×1.1 保证法向"
      "投影完整覆盖，不移动从节点，检查保留间隙耦合在非轴对齐法向下"
      "的施加。",
      D(2, 2, 2, Lx=1.1, Ly=1.1, tilt=10.0, tilt_about_z=1.0),
      D(4, 4, 4, tilt=10.0, tilt_about_z=1.05), "tension", U_LOAD,
      gap=GAP, adjust=False),
    # 扰动用例：主面足印放大到 1.2 保证从面（含扰动）仍被完整覆盖
    C("s42_perturb_tension", "w3",
      "W3 网格扰动拉伸：主侧 1.2×1.2 网格（6×6×2），从侧 1.0×1.0（4×4×2），"
      "两侧界面内部节点面内扰动 ±4% 单元尺寸（确定性），检查非规则网格稳健性。",
      D(6, 6, 2, Lx=1.2, Ly=1.2, jitter=0.04, seed=1),
      D(4, 4, 2, jitter=0.04, seed=2), "tension", U_LOAD),
    C("s43_perturb_shear_x", "w3",
      "W3 网格扰动 x 向剪切：同 s42 扰动网格，顶面 u1=1e-3。",
      D(6, 6, 2, Lx=1.2, Ly=1.2, jitter=0.04, seed=1),
      D(4, 4, 2, jitter=0.04, seed=2), "shear_x", U_LOAD),
    # 面内旋转用例：从块整体旋转，旋转后足印仍完全落在放大后的主面内
    C("s44_rot15_tension", "w3",
      "W3 面内旋转 15° 拉伸：主侧 1.3×1.3（6×6×2），从侧 1.0×1.0（4×4×2）"
      "绕界面中心旋转 15°，两侧界面网格相对斜交，检查多边形裁剪与积分。",
      D(6, 6, 2, Lx=1.3, Ly=1.3),
      D(4, 4, 2, theta=15.0), "tension", U_LOAD),
    C("s45_rot30_tension", "w3",
      "W3 面内旋转 30° 拉伸：主侧 1.4×1.4（7×7×2），从侧旋转 30°。",
      D(7, 7, 2, Lx=1.4, Ly=1.4),
      D(4, 4, 2, theta=30.0), "tension", U_LOAD),
    C("s46_tet4_match_tension", "w3",
      "W3 tet4–tet4 匹配网格拉伸：两侧相同 4×4×2 C3D4 网格、相同三角剖分"
      "（剖分 A），检查三角形界面匹配绑定。",
      D(4, 4, 2, etype="tet", split="A"),
      D(4, 4, 2, etype="tet", split="A"), "tension", U_LOAD),
    dict(name="s47_tet4_match_merged_tension", wave="w3",
         desc="W3 tet4 匹配网格合并节点对照（无 *TIE）：单块 4×4×4 C3D4 网格"
              "（剖分 A），同拉伸载荷；区分 tet4 单元误差与绑定误差。",
         merged=D(4, 4, 4, etype="tet", split="A"),
         load=dict(kind="tension", value=U_LOAD)),
    C("s48_tet4_m2to1_tension", "w3",
      "W3 tet4–tet4 不匹配网格 2:1 拉伸：主侧 2×2×2（剖分 A），"
      "从侧 4×4×4（剖分 B），两侧尺寸与三角剖分均不同。",
      D(2, 2, 2, etype="tet", split="A"),
      D(4, 4, 4, etype="tet", split="B"), "tension", U_LOAD),
    C("s49_tet4_m2to1_swap_tension", "w3",
      "W3 tet4–tet4 不匹配网格 2:1 主从互换拉伸：主侧 4×4×4（剖分 A）细、"
      "从侧 2×2×2（剖分 B）粗。",
      D(4, 4, 4, etype="tet", split="A"),
      D(2, 2, 2, etype="tet", split="B"), "tension", U_LOAD),
    C("s49_1", "w3",
      "W3 tet4–tet4 不匹配网格 2:1 主从互换变体：主侧 4×4×4（剖分 A）细、"
      "从侧 2×2×2（剖分 B）粗，从体面内缩小 0.8 并平移 (0.037, 0.019)，"
      "保持完整覆盖及原拉伸工况。",
      D(4, 4, 4, etype="tet", split="A"),
      D(2, 2, 2, etype="tet", split="B", Lx=0.8, Ly=0.8,
        offset=(0.037, 0.019)), "tension", U_LOAD),
    C("s50_tet4slave_hex8master_tension", "w3",
      "W3 tet4 从侧 + hex8 主侧拉伸：主侧 C3D8R 2×2×2，从侧 C3D4 4×4×4"
      "（剖分 B），检查三角形–四边形界面耦合。",
      D(2, 2, 2),
      D(4, 4, 4, etype="tet", split="B"), "tension", U_LOAD),
    C("s51_hex8slave_tet4master_tension", "w3",
      "W3 hex8 从侧 + tet4 主侧拉伸（s50 反向配置）：主侧 C3D4 2×2×2"
      "（剖分 A），从侧 C3D8R 4×4×4。",
      D(2, 2, 2, etype="tet", split="A"),
      D(4, 4, 4), "tension", U_LOAD),

    # ---------------- w4 交叉 ----------------
    C("s60_mismatch_gap_pressure", "w4",
      "W4 不匹配+间隙+面压力：2:1 网格，法向间隙 0.05，ADJUST=YES，"
      "p=1000（-z，一致节点力等价施加）。",
      D(2, 2, 2), D(4, 4, 4), "pressure", P_PRESS,
      gap=GAP, adjust=True),
    C("s61_perturb_bend", "w4",
      "W4 扰动+弯曲：同 s42 扰动网格，顶面 u3=2e-3·x 线性位移场。",
      D(6, 6, 2, Lx=1.2, Ly=1.2, jitter=0.04, seed=1),
      D(4, 4, 2, jitter=0.04, seed=2), "bend", B_BEND),
    C("s62_rot15_shear_x", "w4",
      "W4 旋转+剪切：同 s44 旋转 15° 网格，顶面 u1=1e-3。",
      D(6, 6, 2, Lx=1.3, Ly=1.3),
      D(4, 4, 2, theta=15.0), "shear_x", U_LOAD),
    C("s63_matratio10_m2to1_bend", "w4",
      "W4 刚度反差+不匹配+弯曲：从侧 E=2.1e6、主侧 E=2.1e7，2:1 网格，"
      "顶面 u3=2e-3·x。",
      D(2, 2, 2), D(4, 4, 4), "bend", B_BEND, e_top=2.1e6),
]


# ---------------------------------------------------------------------------
# NLGEOM 变体（*_lg）
# ---------------------------------------------------------------------------
def _lg_variant(case):
    """NLGEOM 大变形变体：同原用例模型与载荷，*STEP 改为 NLGEOM=YES。"""
    out = dict(case)
    out["name"] = case["name"] + "_lg"
    out["desc"] = (f"LG(NLGEOM) 变体：同 {case['name']} 模型与载荷，"
                   "*STEP 开启 NLGEOM=YES；检验面面绑定几何非线性路径。")
    out["nlgeom"] = True
    return out


ALL_CASES = CASES + [_lg_variant(case) for case in CASES]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def generate_case(case):
    model, info = assemble(case)
    check_coverage(model, info)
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
        print(f"check 通过: {len(ALL_CASES)} 个用例与配置一致")
        return 0
    print(f"生成 {len(ALL_CASES)} 个用例 -> {suite_dir}")
    print(f"配置 -> {', '.join(configs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

