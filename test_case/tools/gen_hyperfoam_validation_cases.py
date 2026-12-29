#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 hyperfoam 材料 validation 套件（Abaqus 对照，首期红灯注册）。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_hyperfoam_validation_cases.py
    python test_case/tools/gen_hyperfoam_validation_cases.py --check

输出（路径相对 test_case/）:
    implicit/material/hyperfoam/<case>/<case>.inp
    implicit/material/hyperfoam/<case>/import_export.nova
    implicit/material/hyperfoam/validation_cases.json
    implicit/material/hyperfoam/test_cases.json

模型范围（对齐 Obsidian novafea2026122501_开发hyperfoam材料.md 的 V1–V4）:
    V1 Tet4 自由/锁定压缩与自由拉伸（10%、30%、50% 压缩，50% 锁横向，拉伸至 1.3）
    V2 Tet4 完全指定仿射 F（等三轴 F=0.8I、简单剪切 γ=0.5、压缩叠加剪切）
       及 N=2、ν=0.35、α=4 的自由压缩参数变体
    V3 C3D8R 规则立方体重复 V1/V2（仿射、自由压缩、锁定压缩、自由拉伸、参数变体）
    V4 C3D8R 翘曲单单元（压缩/剪切）与 8 单元悬臂梁大挠度弯曲

说明:
    - 所有模型直接输入 Abaqus *HYPERFOAM 系数，NLGEOM=YES，隐式静力。
    - 全位移指定（仿射）案例的 U 不是有效判据，必须比较 S/LE/EVOL。
    - 近零应力的绝对容差按初始剪切模量 G0=sum(mu_i) 取 2e-4*G0，
      非零量用 rtol=0.02；位移/对数应变/Evol 使用独立容差。
    - 单单元沙漏模态的内力投影斜率与 RF 对照待单元测试 / RF 输出接通后补充；
      本套件当前只注册可用 U、S、LE、EVOL 验收的 Abaqus 对照。
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITE_DIR = ROOT / "test_case" / "implicit" / "material" / "hyperfoam"
SUITE_REL = "implicit/material/hyperfoam"

BASE = [(1.0, 2.0, 0.2)]
N2 = [(1.0, 2.0, 0.2), (0.5, 4.0, 0.2)]
NU035 = [(1.0, 2.0, 0.35)]
ALPHA4 = [(1.0, 4.0, 0.2)]


def fmt(v):
    return f"{v:.12g}"


def shear_modulus(params):
    return sum(p[0] for p in params)


def material_block(params):
    n = len(params)
    if n == 1:
        mu, a, nu = params[0]
        line = ", ".join(fmt(x) for x in (mu, a, nu))
    elif n == 2:
        (m1, a1, n1), (m2, a2, n2) = params
        line = ", ".join(fmt(x) for x in (m1, a1, m2, a2, n1, n2))
    else:
        raise ValueError(f"unsupported hyperfoam order N={n}")
    return f"*MATERIAL, NAME=MAT-1\n*HYPERFOAM, N={n}\n{line}"


def common_step(steps):
    return steps


def tet4_free_inp(desc, disp, locked, params):
    nodes = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    lines = [
        "*HEADING",
        f"hyperfoam validation: {desc}",
        "** V1/V2 Tet4：原点与三个单位轴端点，零坐标面法向约束，X 点施加 x 位移，",
        "** Y/Z 点横向自由（locked 时锁住）；NLGEOM 隐式静力。",
        "*NODE",
    ]
    lines += [f"{i + 1}, {fmt(x)}, {fmt(y)}, {fmt(z)}" for i, (x, y, z) in enumerate(nodes)]
    lines += [
        "*ELEMENT, TYPE=C3D4",
        "1, 1, 2, 3, 4",
        "*ELSET, ELSET=EALL",
        "1",
        material_block(params),
        "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1",
        ",",
        "*AMPLITUDE, NAME=AMP-1",
        "0.0, 0.0, 1.0, 1.0",
        "*STEP, NAME=Step-1, NLGEOM=YES",
        "*STATIC",
        "0.1, 1.0, 1.0e-05, 1.0",
        "*BOUNDARY",
        "1, 1, 3, 0.0",
        "2, 2, 3, 0.0",
        "*BOUNDARY, AMPLITUDE=AMP-1",
        f"2, 1, 1, {fmt(disp)}",
        "*BOUNDARY",
        "3, 1, 1, 0.0",
        "3, 3, 3, 0.0",
        "4, 1, 2, 0.0",
    ]
    if locked:
        lines += [
            "3, 2, 2, 0.0",
            "4, 3, 3, 0.0",
        ]
    lines += [
        "*OUTPUT, FIELD, VARIABLE=ALL",
        "*OUTPUT, HISTORY, VARIABLE=ALL",
        "*RESTART, WRITE, FREQUENCY=0",
        "*END STEP",
    ]
    return "\n".join(lines) + "\n"


def affine_displacement(F, X):
    # *BOUNDARY prescribes displacement u = F X - X, not current coordinates.
    return tuple(sum(F[i][j] * X[j] for j in range(3)) - X[i] for i in range(3))


def tet4_affine_inp(desc, F, params):
    nodes = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    lines = [
        "*HEADING",
        f"hyperfoam validation: {desc}",
        "** V2 Tet4 完全指定仿射 F：全部 12 个自由度由 u=(F-I)X 指定，",
        "** 位移不构成判据，按 S/LE/EVOL 与 Abaqus 比较。",
        "*NODE",
    ]
    lines += [f"{i + 1}, {fmt(x)}, {fmt(y)}, {fmt(z)}" for i, (x, y, z) in enumerate(nodes)]
    lines += [
        "*ELEMENT, TYPE=C3D4",
        "1, 1, 2, 3, 4",
        "*ELSET, ELSET=EALL",
        "1",
        material_block(params),
        "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1",
        ",",
        "*AMPLITUDE, NAME=AMP-1",
        "0.0, 0.0, 1.0, 1.0",
        "*STEP, NAME=Step-1, NLGEOM=YES",
        "*STATIC",
        "0.1, 1.0, 1.0e-05, 1.0",
        "*BOUNDARY, AMPLITUDE=AMP-1",
    ]
    for i, X in enumerate(nodes):
        u = affine_displacement(F, X)
        for d in range(3):
            lines.append(f"{i + 1}, {d + 1}, {d + 1}, {fmt(u[d])}")
    lines += [
        "*OUTPUT, FIELD, VARIABLE=ALL",
        "*OUTPUT, HISTORY, VARIABLE=ALL",
        "*RESTART, WRITE, FREQUENCY=0",
        "*END STEP",
    ]
    return "\n".join(lines) + "\n"


def c3d8r_nodes(warp_node7=False):
    nodes = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    if warp_node7:
        nodes[6] = (1.15, 1.0, 1.0)
    return nodes


def c3d8r_common_head(desc, params, warped=False):
    nodes = c3d8r_nodes(warp_node7=warped)
    lines = [
        "*HEADING",
        f"hyperfoam validation: {desc}",
        "*NODE",
    ]
    lines += [f"{i + 1}, {fmt(x)}, {fmt(y)}, {fmt(z)}" for i, (x, y, z) in enumerate(nodes)]
    lines += [
        "*ELEMENT, TYPE=C3D8R",
        "1, 1, 2, 3, 4, 5, 6, 7, 8",
        "*ELSET, ELSET=EALL",
        "1",
        material_block(params),
        "*SOLID SECTION, ELSET=EALL, CONTROLS=EC-1, MATERIAL=MAT-1",
        ",",
        "*SECTION CONTROLS, NAME=EC-1, HOURGLASS=ENHANCED, ELEMENT DELETION=NO",
        "1.0, 1.0",
        "*AMPLITUDE, NAME=AMP-1",
        "0.0, 0.0, 1.0, 1.0",
    ]
    return lines


def c3d8r_free_inp(desc, disp, locked, params, warped=False):
    lines = c3d8r_common_head(desc, params, warped=warped)
    lines += [
        "*NSET, NSET=X0",
        "1, 4, 5, 8",
        "*NSET, NSET=X1",
        "2, 3, 6, 7",
        "*NSET, NSET=Y0",
        "1, 2, 5, 6",
        "*NSET, NSET=Y1",
        "3, 4, 7, 8",
        "*NSET, NSET=Z0",
        "1, 2, 3, 4",
        "*NSET, NSET=Z1",
        "5, 6, 7, 8",
        "*STEP, NAME=Step-1, NLGEOM=YES",
        "*STATIC",
        "0.1, 1.0, 1.0e-05, 1.0",
        "*BOUNDARY",
        "X0, 1, 1, 0.0",
        "Y0, 2, 2, 0.0",
        "Z0, 3, 3, 0.0",
        "*BOUNDARY, AMPLITUDE=AMP-1",
        f"X1, 1, 1, {fmt(disp)}",
    ]
    if locked:
        lines += [
            "*BOUNDARY",
            "Y1, 2, 2, 0.0",
            "Z1, 3, 3, 0.0",
        ]
    lines += [
        "*OUTPUT, FIELD, VARIABLE=ALL",
        "*OUTPUT, HISTORY, VARIABLE=ALL",
        "*RESTART, WRITE, FREQUENCY=0",
        "*END STEP",
    ]
    return "\n".join(lines) + "\n"


def c3d8r_affine_inp(desc, F, params, warped=False):
    lines = c3d8r_common_head(desc, params, warped=warped)
    nodes = c3d8r_nodes(warp_node7=warped)
    lines += [
        "*STEP, NAME=Step-1, NLGEOM=YES",
        "*STATIC",
        "0.1, 1.0, 1.0e-05, 1.0",
        "*BOUNDARY, AMPLITUDE=AMP-1",
    ]
    for i, X in enumerate(nodes):
        u = affine_displacement(F, X)
        for d in range(3):
            lines.append(f"{i + 1}, {d + 1}, {d + 1}, {fmt(u[d])}")
    lines += [
        "*OUTPUT, FIELD, VARIABLE=ALL",
        "*OUTPUT, HISTORY, VARIABLE=ALL",
        "*RESTART, WRITE, FREQUENCY=0",
        "*END STEP",
    ]
    return "\n".join(lines) + "\n"


def cantilever_inp(desc, params):
    # 8 x C3D8R 梁：x,y in [0,1]，z in [0,8]；z=8 端全固支，z=0 端 U2=4.0。
    lines = [
        "*HEADING",
        f"hyperfoam validation: {desc}",
        "** V4 C3D8R 悬臂梁大挠度弯曲：8 单元，z=8 端固支，z=0 端 U2=4.0（L 的 50%），",
        "** 增强沙漏控制；自由节点位移与单元场由 Abaqus 对照。",
        "*NODE",
    ]
    nid = 1
    layer_of = {}
    for iz in range(9):
        z = float(iz)
        for (x, y) in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)):
            lines.append(f"{nid}, {fmt(x)}, {fmt(y)}, {fmt(z)}")
            layer_of[(iz, x, y)] = nid
            nid += 1
    lines += ["*ELEMENT, TYPE=C3D8R"]
    corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    for e in range(8):
        n_bot = [layer_of[(e, x, y)] for (x, y) in corners]
        n_top = [layer_of[(e + 1, x, y)] for (x, y) in corners]
        conn = n_bot + n_top
        lines.append(f"{e + 1}, " + ", ".join(str(n) for n in conn))
    lines += [
        "*ELSET, ELSET=EALL",
        "1, 2, 3, 4, 5, 6, 7, 8",
    ]
    lines += material_block(params).splitlines()
    lines += [
        "*SOLID SECTION, ELSET=EALL, CONTROLS=EC-1, MATERIAL=MAT-1",
        ",",
        "*SECTION CONTROLS, NAME=EC-1, HOURGLASS=ENHANCED, ELEMENT DELETION=NO",
        "1.0, 1.0",
        "*NSET, NSET=FIX",
    ]
    fix_nodes = [layer_of[(8, x, y)] for (x, y) in corners]
    lines.append(", ".join(str(n) for n in fix_nodes))
    lines.append("*NSET, NSET=LOAD")
    load_nodes = [layer_of[(0, x, y)] for (x, y) in corners]
    lines.append(", ".join(str(n) for n in load_nodes))
    lines += [
        "*AMPLITUDE, NAME=AMP-1",
        "0.0, 0.0, 1.0, 1.0",
        "*STEP, NAME=Step-1, NLGEOM=YES",
        "*STATIC, DIRECT",
        "0.1, 1.0",
        "*BOUNDARY",
        "FIX, 1, 3, 0.0",
        "*BOUNDARY, AMPLITUDE=AMP-1",
        "LOAD, 2, 2, 4.0",
        "*OUTPUT, FIELD, VARIABLE=ALL",
        "*OUTPUT, HISTORY, VARIABLE=ALL",
        "*RESTART, WRITE, FREQUENCY=0",
        "*END STEP",
    ]
    return "\n".join(lines) + "\n"


def compare_specs(name, n_elements, params, disp_atol=1e-8, disp_rtol=0.02):
    base = f"./{SUITE_REL}/{name}/{name}"
    s_atol = 2e-4 * shear_modulus(params)
    return [
        {
            "baseline": f"{base}_abaqus_disp.csv",
            "actual": f"{base}_disp.csv",
            "type": "csv",
            "rtol": disp_rtol,
            "atol": disp_atol,
        },
        {
            "baseline": f"{base}_abaqus_elements.csv",
            "actual": f"{base}_elements.csv",
            "type": "csv",
            "start_line": 2,
            "end_line": 1 + 6 * n_elements,
            "rtol": 0.02,
            "atol": s_atol,
        },
        {
            "baseline": f"{base}_abaqus_elements.csv",
            "actual": f"{base}_elements.csv",
            "type": "csv",
            "start_line": 2 + 6 * n_elements,
            "end_line": 1 + 12 * n_elements,
            "rtol": 0.02,
            "atol": 1e-6,
        },
        {
            "baseline": f"{base}_abaqus_elements.csv",
            "actual": f"{base}_elements.csv",
            "type": "csv",
            "start_line": 2 + 12 * n_elements,
            "end_line": 1 + 13 * n_elements,
            "rtol": 0.02,
            "atol": 1e-5,
        },
    ]


def build_cases():
    cases = []

    def add(name, description, tags, inp, params, n_elements=1, disp_atol=1e-8):
        cases.append(
            {
                "name": name,
                "description": description,
                "tags": tags,
                "inp": inp,
                "params": params,
                "n_elements": n_elements,
                "disp_atol": disp_atol,
            }
        )

    # ---------------- V1 Tet4：自由/锁定压缩与自由拉伸 ----------------
    base_tags = ["hyperfoam", "tet4", "implicit", "nonlinear-static", "nlgeom", "single-element", "validation"]
    for pct, disp in ((10, -0.1), (30, -0.3), (50, -0.5)):
        name = f"hyperfoam_v1_tet4_comp{pct:02d}_free"
        desc = (
            f"V1 Tet4 自由单轴压缩 {pct}%（u1=-{abs(disp)}），μ=1, α=2, ν=0.2；"
            "Y/Z 横向自由，检验 Newton 横向耦合、主伸长与 J；解析/ Abaqus/NovaFEA 三方对照。"
        )
        add(name, desc, base_tags + ["v1", "compression"], tet4_free_inp(name, disp, False, BASE), BASE)

    name = "hyperfoam_v1_tet4_comp50_locked"
    desc = (
        "V1 Tet4 锁定横向单轴压缩 50%（u1=-0.5 且 Y/Z 横向位移为 0），μ=1, α=2, ν=0.2；"
        "解析 J=0.5、EVOL=J/6、侧向产生压应力；与 comp50_free 成对运行，抓误锁横向与应力度量错误。"
    )
    add(name, desc, base_tags + ["v1", "compression", "locked"], tet4_free_inp(name, -0.5, True, BASE), BASE)

    name = "hyperfoam_v1_tet4_tens30_free"
    desc = (
        "V1 Tet4 自由单轴拉伸至 1.3（u1=+0.3），μ=1, α=2, ν=0.2；横向自由收缩，"
        "解析/ Abaqus/NovaFEA 三方对照。"
    )
    add(name, desc, base_tags + ["v1", "tension"], tet4_free_inp(name, 0.3, False, BASE), BASE)

    # ---------------- V2 Tet4：完全指定仿射 F 与参数变体 ----------------
    affine_tags = ["hyperfoam", "tet4", "implicit", "nonlinear-static", "nlgeom", "single-element", "validation", "v2", "affine"]
    name = "hyperfoam_v2_tet4_triax_080"
    desc = (
        "V2 Tet4 等三轴压缩 F=0.8I，μ=1, α=2, ν=0.2；全位移指定（u=(F-I)X），"
        "按 S/LE/EVOL 校核（U 不作判据）。"
    )
    F = [[0.8, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.8]]
    add(name, desc, affine_tags + ["triaxial"], tet4_affine_inp(name, F, BASE), BASE)

    name = "hyperfoam_v2_tet4_shear_050"
    desc = (
        "V2 Tet4 简单剪切 γ=0.5（F=I+0.5 e1⊗e2），μ=1, α=2, ν=0.2；全位移指定，"
        "按 S/LE/EVOL 校核剪切伴随法向应力。"
    )
    F = [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    add(name, desc, affine_tags + ["shear"], tet4_affine_inp(name, F, BASE), BASE)

    name = "hyperfoam_v2_tet4_comp_shear"
    desc = (
        "V2 Tet4 压缩叠加剪切 F=[[0.8,0.3,0],[0,1,0],[0,0,1]]，μ=1, α=2, ν=0.2；"
        "全位移指定，按 S/LE/EVOL 校核。"
    )
    F = [[0.8, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    add(name, desc, affine_tags + ["compression", "shear"], tet4_affine_inp(name, F, BASE), BASE)

    param_tags = ["hyperfoam", "tet4", "implicit", "nonlinear-static", "nlgeom", "single-element", "validation", "v2", "compression", "free-lateral"]
    name = "hyperfoam_v2_tet4_n2_free_comp50"
    desc = (
        "V2 Tet4 N=2 自由压缩 50%（μ1=1, α1=2；μ2=0.5, α2=4；ν1=ν2=0.2）；"
        "横向由求解器解出（不能套单一 ν 公式），G0=1.5，按 S/LE/EVOL 对照。"
    )
    add(name, desc, param_tags + ["order2"], tet4_free_inp(name, -0.5, False, N2), N2)

    name = "hyperfoam_v2_tet4_nu035_free_comp50"
    desc = (
        "V2 Tet4 不同泊松比 ν=0.35 自由压缩 50%（N=1, μ=1, α=2）；"
        "横向平衡单独求解，按 S/LE/EVOL 对照。"
    )
    add(name, desc, param_tags + ["nu035"], tet4_free_inp(name, -0.5, False, NU035), NU035)

    name = "hyperfoam_v2_tet4_alpha4_free_comp50"
    desc = (
        "V2 Tet4 非二次指数 α=4 自由压缩 50%（N=1, μ=1, ν=0.2）；"
        "横向平衡单独求解，按 S/LE/EVOL 对照。"
    )
    add(name, desc, param_tags + ["alpha4"], tet4_free_inp(name, -0.5, False, ALPHA4), ALPHA4)

    # ---------------- V3 C3D8R：规则立方体重复 V1/V2 ----------------
    c_tags = ["hyperfoam", "c3d8r", "implicit", "nonlinear-static", "nlgeom", "single-element", "validation"]
    affine_c_tags = c_tags + ["v3", "affine"]
    name = "hyperfoam_v3_c3d8r_affine_triax_080"
    desc = (
        "V3 C3D8R 规则立方体仿射等三轴压缩 F=0.8I，μ=1, α=2, ν=0.2；"
        "全位移指定，按 S/LE/EVOL 与 Tet4 V2 及 Abaqus 对照（仿射通过仅说明均匀响应）。"
    )
    F = [[0.8, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.8]]
    add(name, desc, affine_c_tags + ["triaxial"], c3d8r_affine_inp(name, F, BASE), BASE)

    name = "hyperfoam_v3_c3d8r_affine_shear_050"
    desc = (
        "V3 C3D8R 规则立方体仿射简单剪切 γ=0.5，μ=1, α=2, ν=0.2；"
        "全位移指定，按 S/LE/EVOL 与 Tet4 V2 及 Abaqus 对照。"
    )
    F = [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    add(name, desc, affine_c_tags + ["shear"], c3d8r_affine_inp(name, F, BASE), BASE)

    name = "hyperfoam_v3_c3d8r_affine_comp_shear"
    desc = (
        "V3 C3D8R 规则立方体仿射压缩叠加剪切 F=[[0.8,0.3,0],[0,1,0],[0,0,1]]，"
        "μ=1, α=2, ν=0.2；全位移指定，按 S/LE/EVOL 对照。"
    )
    F = [[0.8, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    add(name, desc, affine_c_tags + ["compression", "shear"], c3d8r_affine_inp(name, F, BASE), BASE)

    free_c_tags = c_tags + ["v3", "compression", "free-lateral"]
    name = "hyperfoam_v3_c3d8r_comp50_free"
    desc = (
        "V3 C3D8R 规则立方体自由压缩 50%（对称面法向约束，x=1 面 u1=-0.5，横向自由），"
        "μ=1, α=2, ν=0.2；同 F 应与 Tet4 V1 comp50_free 的 S、EVOL/V0 一致；"
        "反力按初始面积由单元测试/后续 RF 核对。"
    )
    add(name, desc, free_c_tags, c3d8r_free_inp(name, -0.5, False, BASE), BASE)

    name = "hyperfoam_v3_c3d8r_comp50_locked"
    desc = (
        "V3 C3D8R 规则立方体锁定横向压缩 50%（y/z 面也锁法向位移），μ=1, α=2, ν=0.2；"
        "解析 J=0.5，与 free 变体成对检查侧向压应力。"
    )
    add(name, desc, c_tags + ["v3", "compression", "locked"], c3d8r_free_inp(name, -0.5, True, BASE), BASE)

    name = "hyperfoam_v3_c3d8r_tens30_free"
    desc = (
        "V3 C3D8R 规则立方体自由拉伸至 1.3（x=1 面 u1=+0.3），μ=1, α=2, ν=0.2；"
        "横向自由收缩，按 S/LE/EVOL 对照。"
    )
    add(name, desc, c_tags + ["v3", "tension", "free-lateral"], c3d8r_free_inp(name, 0.3, False, BASE), BASE)

    name = "hyperfoam_v3_c3d8r_n2_free_comp50"
    desc = (
        "V3 C3D8R N=2 自由压缩 50%（μ1=1, α1=2；μ2=0.5, α2=4；ν1=ν2=0.2）；"
        "横向求解，按 S/LE/EVOL 对照。"
    )
    add(name, desc, free_c_tags + ["order2"], c3d8r_free_inp(name, -0.5, False, N2), N2)

    name = "hyperfoam_v3_c3d8r_nu035_free_comp50"
    desc = (
        "V3 C3D8R 不同泊松比 ν=0.35 自由压缩 50%（N=1, μ=1, α=2）；"
        "横向求解，按 S/LE/EVOL 对照。"
    )
    add(name, desc, free_c_tags + ["nu035"], c3d8r_free_inp(name, -0.5, False, NU035), NU035)

    name = "hyperfoam_v3_c3d8r_alpha4_free_comp50"
    desc = (
        "V3 C3D8R 非二次指数 α=4 自由压缩 50%（N=1, μ=1, ν=0.2）；"
        "横向求解，按 S/LE/EVOL 对照。"
    )
    add(name, desc, free_c_tags + ["alpha4"], c3d8r_free_inp(name, -0.5, False, ALPHA4), ALPHA4)

    # ---------------- V4 C3D8R：翘曲单元与悬臂梁 ----------------
    name = "hyperfoam_v4_c3d8r_warp_comp50"
    desc = (
        "V4 C3D8R 单节点翘曲单元（节点 7 移至 (1.15,1,1)）自由压缩 50%，"
        "μ=1, α=2, ν=0.2；非仿射参考构形下按 S/LE/EVOL 对照。"
    )
    add(name, desc, c_tags + ["v4", "compression", "distorted"], c3d8r_free_inp(name, -0.5, False, BASE, warped=True), BASE)

    name = "hyperfoam_v4_c3d8r_warp_shear050"
    desc = (
        "V4 C3D8R 同一翘曲单元上施加仿射简单剪切 γ=0.5，μ=1, α=2, ν=0.2；"
        "全位移指定，按 S/LE/EVOL 检查翘曲参考构形下的均匀变形。"
    )
    F = [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    add(name, desc, c_tags + ["v4", "shear", "distorted"], c3d8r_affine_inp(name, F, BASE, warped=True), BASE)

    name = "hyperfoam_v4_c3d8r_cantilever_d40"
    desc = (
        "V4 C3D8R 8 单元悬臂梁大挠度弯曲：z=8 端全固支，z=0 端 U2=4.0（L 的 50%），"
        "μ=1, α=2, ν=0.2，增强沙漏控制；比较全部自由节点位移与 S/LE/EVOL。"
        "单单元预压沙漏模态内力斜率需单元测试或 RF 输出接通后补充。"
    )
    add(name, desc, ["hyperfoam", "c3d8r", "implicit", "nonlinear-static", "nlgeom", "cantilever", "distorted", "validation", "v4"],
        cantilever_inp(name, BASE), BASE, n_elements=8, disp_atol=1e-4)

    return cases


def render_case(case):
    name = case["name"]
    case_rel = f"{SUITE_REL}/{name}"
    entry = {
        "name": name,
        "description": case["description"],
        "tags": case["tags"],
        "variables": {
            "python": "python",
            "solver": "../bin/Release/NovaFEA_app",
            "element_fields": "S,LE,EVOL",
        },
        "execution": {
            "outputs": [
                f"{case_rel}/{name}.jsonc",
                f"{case_rel}/{name}.vtk",
                f"{case_rel}/{name}_disp.csv",
                f"{case_rel}/{name}_elements.csv",
            ],
            "steps": [
                {
                    "command": "{python}",
                    "args": [
                        "tools/run_abaqus_benchmark.py",
                        f"{case_rel}/{name}.inp",
                        "--extractor-dir",
                        "{extractor_dir}",
                        "--element-fields",
                        "{element_fields}",
                    ],
                    "timeout": 900,
                    "expected": {"return_code": 0, "output_contains": ["运行完成"]},
                },
                {
                    "command": "{solver}",
                    "args": ["-s", f"{case_rel}/import_export.nova"],
                    "timeout": 300,
                    "expected": {"output_contains": ["Application finished successfully"]},
                },
                {
                    "command": "{solver}",
                    "args": [
                        "-i",
                        f"{case_rel}/{name}.jsonc",
                        "--output",
                        f"{case_rel}/{name}.vtk",
                        "--output-csv",
                        f"{case_rel}/{name}",
                    ],
                    "timeout": 900,
                    "expected": {"output_contains": ["Application finished successfully"]},
                },
            ],
        },
        "expected": {
            "compare_files": compare_specs(
                name,
                case["n_elements"],
                case["params"],
                disp_atol=case["disp_atol"],
            )
        },
    }
    nova = (
        "# NovaFEA 预处理管线: Abaqus inp -> NovaFEA jsonc\n"
        f"import {case_rel}/{name}.inp\n"
        "info\n"
        f"save {case_rel}/{name}.jsonc\n"
    )
    return entry, case["inp"], nova


def render_regression_case(case):
    """回归条目：通过 Abaqus 验证并晋升后，与冻结的 NovaFEA 基线数值回归。
    用例名与 validation 条目一致，validate_solver.py 的 promote() 按名字对应。"""
    name = case["name"]
    case_rel = f"{SUITE_REL}/{name}"
    tags = ["regression" if tag == "validation" else tag for tag in case["tags"]]
    return {
        "name": name,
        "description": case["description"]
        + " 回归：已通过 Abaqus 验证后晋升，冻结 NovaFEA 输出（位移/单元 CSV）作数值回归；"
        "模型与验收标准同 implicit/material/hyperfoam/validation_cases.json。",
        "tags": tags,
        "variables": {
            "python": "python",
            "solver": "../bin/Release/NovaFEA_app",
        },
        "execution": {
            "outputs": [
                f"{case_rel}/{name}.jsonc",
                f"{case_rel}/{name}.vtk",
                f"{case_rel}/{name}_disp.csv",
                f"{case_rel}/{name}_elements.csv",
            ],
            "steps": [
                {
                    "command": "{solver}",
                    "args": ["-s", f"{case_rel}/import_export.nova"],
                    "timeout": 300,
                    "expected": {"output_contains": ["Application finished successfully"]},
                },
                {
                    "command": "{solver}",
                    "args": [
                        "-i",
                        f"{case_rel}/{name}.jsonc",
                        "--output",
                        f"{case_rel}/{name}.vtk",
                        "--output-csv",
                        f"{case_rel}/{name}",
                    ],
                    "timeout": 900,
                    "expected": {"output_contains": ["Application finished successfully"]},
                },
            ],
        },
        "expected": {
            "compare_files": [
                {
                    "actual": f"{case_rel}/{name}_disp.csv",
                    "baseline": f"baselines/novafea/{name}/{name}_disp.csv",
                    "type": "csv",
                    "rtol": 1e-05,
                    "atol": 1e-08,
                },
                {
                    "actual": f"{case_rel}/{name}_elements.csv",
                    "baseline": f"baselines/novafea/{name}/{name}_elements.csv",
                    "type": "csv",
                    "rtol": 1e-05,
                    "atol": 1e-08,
                },
            ]
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验生成文件是否与当前输出一致")
    args = ap.parse_args()

    cases = build_cases()
    entries = []
    regression_entries = []
    mismatch = []
    for case in cases:
        entry, inp, nova = render_case(case)
        entries.append(entry)
        regression_entries.append(render_regression_case(case))
        name = case["name"]
        files = {
            SUITE_DIR / name / f"{name}.inp": inp,
            SUITE_DIR / name / "import_export.nova": nova,
        }
        if args.check:
            for path, content in files.items():
                if not path.exists() or path.read_text(encoding="utf-8") != content:
                    mismatch.append(str(path))
        else:
            for path, content in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8", newline="\n")
    configs = {
        "validation_cases.json": entries,
        "test_cases.json": regression_entries,
    }
    for filename, payload in configs.items():
        config_text = json.dumps({"test_cases": payload}, ensure_ascii=False, indent=2) + "\n"
        cfg_path = SUITE_DIR / filename
        if args.check:
            if not cfg_path.exists() or cfg_path.read_text(encoding="utf-8") != config_text:
                mismatch.append(str(cfg_path))
        else:
            SUITE_DIR.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(config_text, encoding="utf-8", newline="\n")
    if args.check:
        if mismatch:
            print("以下文件与生成结果不一致:")
            for m in mismatch:
                print("  " + m)
            raise SystemExit(1)
        print(f"check OK: {len(cases)} 个 hyperfoam validation/regression 用例")
    else:
        print(f"已生成 {len(cases)} 个 hyperfoam validation/regression 用例 -> {SUITE_REL}")


if __name__ == "__main__":
    main()
