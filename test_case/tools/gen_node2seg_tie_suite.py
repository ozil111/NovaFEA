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

范围（Obsidian novafea2026122301_开发线弹性小变形静力分析点面绑定.md）:
    W1 基础正确性 N01–N10、W2 N14 偏心点权重（四个角点各一次）、
    W3 N25 主侧非零位移边界、N26 从属界面节点集中力。

与 seg2seg 套件的差别只有绑定定义:
    主面保持单元型表面（*SURFACE, TYPE=ELEMENT），
    从侧改为节点型表面（*SURFACE, TYPE=NODE）+ *TIE, TYPE=NODE TO SURFACE。
网格、材料、截面、载荷与边界沿用 gen_seg2seg_tie_suite.py 的同一套构建，
因此同一模型只改变绑定类型，便于与 S 系列逐项对照。

预期状态（红灯）:
    NovaFea 的 AbaqusParser 目前跳过 *SURFACE, TYPE=NODE
    （system/parser_abaqus/AbaqusParser.cpp），*TIE 因从表面未定义被整体跳过，
    两块体不再相连，案例预期失败。Abaqus 侧应正常求解并给出参考 CSV。

所有用例确定性生成：同一用例表永远产生字节级相同的文件。
"""

import argparse
import json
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
P_FORCE = s2s.P_FORCE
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


# ---------------------------------------------------------------------------
# 模型装配
# ---------------------------------------------------------------------------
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


def assemble(case):
    model = s2s.Model()
    if "merged" in case:
        block = s2s.build_block(model, case["merged"], 0.0, 2.0, "EALL")
        return model, {"kind": "merged", "block": block, "load": case["load"],
                       "nfix": s2s.layer_nodes(block, 0)}
    if "n14_corner" in case:
        return build_n14(model, case["n14_corner"])

    bot_spec, top_spec, load = case["pair"]
    h_bot = bot_spec.get("H", 1.0)
    h_top = top_spec.get("H", 1.0)
    bot = s2s.build_block(model, bot_spec, 0.0, h_bot, "EBOT")
    top = s2s.build_block(model, top_spec, h_bot, h_bot + h_top, "ETOP")
    return model, {
        "kind": "pairs",
        "bot": bot,
        "top": top,
        "load": load,
        "tie_name": "TIE-1",
        "master_faces": s2s.interface_faces(model, bot, "top"),
        "slave_nodes": s2s.layer_nodes(top, 0),
        "nfix": s2s.layer_nodes(bot, 0),
        "nload": s2s.layer_nodes(top, top["nz"]),
    }


def check_model(model, info):
    if info["kind"] == "merged":
        return
    if not info["master_faces"]:
        raise AssertionError("主面面片为空")
    if not info["slave_nodes"]:
        raise AssertionError("从侧节点集为空")
    if info["kind"] != "pairs":
        return
    # 从节点足印必须落在主面足印内（点面绑定逐点投影，超出即漏绑）
    bot, top = info["bot"], info["top"]
    mx = [model.nodes[g][0] for g in s2s.layer_nodes(bot, bot["nz"])]
    my = [model.nodes[g][1] for g in s2s.layer_nodes(bot, bot["nz"])]
    sx = [model.nodes[g][0] for g in info["slave_nodes"]]
    sy = [model.nodes[g][1] for g in info["slave_nodes"]]
    eps = 1e-9
    if (min(sx) < min(mx) - eps or max(sx) > max(mx) + eps
            or min(sy) < min(my) - eps or max(sy) > max(my) + eps):
        raise AssertionError("从侧节点足印超出主面足印，覆盖不完整")


# ---------------------------------------------------------------------------
# INP 渲染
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


def render_loads(case, model, info):
    """返回 (BOUNDARY 数据行, CLOAD 数据行)。"""
    bnd, cload = [], []

    if info["kind"] == "merged":
        bnd.append("NFIX,1,3,0.0")
        bnd.append(f"NLOAD,3,3,{fmt(info['load']['value'])}")
        return bnd, cload

    if info["kind"] == "n14":
        # 底面固定；界面四角中只给一个角点施加 u1=U_LOAD，其余三角点 u1=0，
        # 用 P 的 u1 除以 U_LOAD 逐项读出双线性权重（避免刚体平移或均匀拉伸）。
        bnd.append("NFIX,1,3,0.0")
        for idx, gid in enumerate(info["corner_nodes"]):
            value = U_LOAD if idx == info["corner_index"] else 0.0
            bnd.append(f"{gid},1,1,{fmt(value)}")
        return bnd, cload

    if case.get("nonzero_bc"):
        bnd += [f"NFIX,1,1,{fmt(BC_U1)}",
                f"NFIX,2,2,{fmt(BC_U2)}",
                "NFIX,3,3,0.0"]
    else:
        bnd.append("NFIX,1,3,0.0")

    kind, val = info["load"]["kind"], info["load"]["value"]
    if kind == "tension":
        bnd.append(f"NLOAD,3,3,{fmt(val)}")
    elif kind == "shear_x":
        bnd.append(f"NLOAD,1,1,{fmt(val)}")
    elif kind == "shear_y":
        bnd.append(f"NLOAD,2,2,{fmt(val)}")
    elif kind == "slave_node_force":
        # 直接施加在从属界面节点上（区别于 s30 的从体顶面加载）
        for gid, f in layer_nodal_forces(model, info["top"], 0, val):
            cload.append(f"{gid},3,{fmt(f)}")
    else:
        raise ValueError(f"未知载荷类型: {kind}")
    return bnd, cload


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
    if info["kind"] != "merged":
        L += s2s._surface_block("SURFMASTER", info["master_faces"], "")
        L += s2s._nset_block("_SURF_SURFSLAVE", info["slave_nodes"])
        L.append("*SURFACE, TYPE=NODE, NAME=SURFSLAVE")
        L.append("_SURF_SURFSLAVE")
        L.append(",".join([f"*TIE, NAME = {info['tie_name']}",
                           "ADJUST=NO", "TYPE=NODE TO SURFACE"]))
        L.append("SURFSLAVE,SURFMASTER")

    # 节点集
    nsets = [("NFIX", info["nfix"])]
    if info["kind"] == "merged":
        block = info["block"]
        nsets.append(("NLOAD", s2s.layer_nodes(block, block["nz"])))
    elif info["kind"] == "pairs":
        nsets.append(("NLOAD", info["nload"]))
    for name, nodes in nsets:
        L += s2s._nset_block(name, nodes)

    # 材料与截面
    L.append("*MATERIAL, NAME=MAT-1")
    L.append("*ELASTIC, TYPE = ISOTROPIC")
    L.append(f"{fmt(E0)},{fmt(NU)}")

    if any(e[1] == "C3D8R" for e in model.elems):
        L.append("*SECTION CONTROLS, NAME = EC-1, HOURGLASS = ENHANCED, "
                 "SECOND ORDER ACCURACY = YES, KINEMATIC SPLIT = AVERAGE STRAIN, "
                 "ELEMENT DELETION = NO")
        L.append("1.0,1.0")
    for elset, etype in sorted(by_elset):
        if etype == "C3D8R":
            L.append(f"*SOLID SECTION, ELSET={elset}, CONTROLS = EC-1, "
                     f"MATERIAL=MAT-1")
        else:
            L.append(f"*SOLID SECTION, ELSET={elset}, MATERIAL=MAT-1")
        L.append(",")

    bnd, cload = render_loads(case, model, info)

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

    # ---------------- W2 投影与插值：N14 手算对照 ----------------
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

    # ---------------- W3 力学行为与消元 ----------------
    C("n25_nonzero_bc_tension", "w3",
      "W3 主侧非零位移边界：底面 u1=2e-4、u2=1e-4 预定位移 + 顶面 u3=1e-3，"
      "检查消元时主侧指定位移直接参与插值及右端修正。",
      D(2, 2, 2), D(4, 4, 4), "tension", U_LOAD, nonzero_bc=True),
    C("n26_slave_node_force", "w3",
      "W3 从属界面节点直接施加集中力：2:1 不匹配网格，从侧界面节点一致节点力"
      "（+z 合力 21000，σ=21000），区别于 s30 的从体顶面加载，直接检查从属载荷变换。",
      D(2, 2, 2), D(4, 4, 4), "slave_node_force", P_FORCE),
]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def generate_case(case):
    model, info = assemble(case)
    check_model(model, info)
    return render_inp(case, model, info), render_nova(case["name"]), \
        render_case_json(case)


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

    config_text = json.dumps({"test_cases": entries}, ensure_ascii=False,
                             indent=2) + "\n"
    config_path = suite_dir / "validation_cases.json"
    if args.check:
        if not config_path.is_file() or \
                config_path.read_text(encoding="utf-8") != config_text:
            drift.append(config_path.relative_to(args.root).as_posix())
        if drift:
            print("以下文件与用例表再生结果不一致:")
            for rel in drift:
                print(f"  {rel}")
            return 1
        print(f"check 通过: {len(CASES)} 个用例与配置一致")
        return 0

    config_path.write_text(config_text, encoding="utf-8", newline="\n")
    print(f"生成 {len(CASES)} 个用例 -> {suite_dir}")
    print("配置 -> validation_cases.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
