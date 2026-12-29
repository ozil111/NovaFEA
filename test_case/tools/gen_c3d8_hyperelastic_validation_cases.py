#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 C3D8 超弹 validation 套件（Abaqus 对照，首期红灯注册）。

用法（在 NovaFea 仓库根目录）:
    python test_case/tools/gen_c3d8_hyperelastic_validation_cases.py
    python test_case/tools/gen_c3d8_hyperelastic_validation_cases.py --check

输出（路径相对 test_case/）:
    implicit/element/c3d8/hyperelastic/<case>/<case>.inp
    implicit/element/c3d8/hyperelastic/<case>/import_export.nova
    implicit/element/c3d8/hyperelastic/validation_cases.json
    implicit/element/c3d8/hyperelastic/test_cases.json

模型范围（对齐 Obsidian novafea2026122901_c3d8单元对超弹材料支持.md 首轮 6 个核心案例）:
    V101 单轴拉伸 50%（横向自由）
    V104 简单剪切 gamma=0.5（全位移指定仿射）
    V201 非均匀等体积（u_x=0.5 Y Z，各 IP J_i=Jbar=1）
    V202 非均匀体积变化（u_x=0.4 X Z，下层/上层 J_i=1.084530/1.315470，Jbar=1.2）
    V205 Warp 复合变形（节点 7=(1.15,1,1)，非等权体积平均）
    V302 Warp 压缩 50%（横向自由，验证自由求解与内力装配）
每种材料（Reduced Polynomial N=1、Hyperfoam N=1）各 6 个案例，共 12 个核心 validation 案例。

说明:
    - 所有模型为单单元 C3D8、隐式静力、NLGEOM=YES，直接输入 Abaqus 材料系数。
    - 全位移指定案例（V104/V201/V202/V205）的 U 不是验收判据，按 S/LE/EVOL 比较；
      U 仍作为输出一致性检查保留。
    - S 近零分量绝对容差按 2e-4*G0（RP: G0=2*C10；Hyperfoam: G0=sum(mu_i)），
      非零量用 rtol=0.02；LE/EVOL 容差按材料套件既有口径分别设置。
    - 首期只注册 validation 配置；test_cases.json 为晋升后的回归占位，暂不在顶层
      test_cases.json 导入。
"""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITE_DIR = ROOT / "test_case" / "implicit" / "element" / "c3d8" / "hyperelastic"
SUITE_REL = "implicit/element/c3d8/hyperelastic"

GAUSS = 1.0 / math.sqrt(3.0)


def fmt(v):
    return f"{v:.15g}"


def cube_nodes(warp=False):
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
    if warp:
        nodes[6] = (1.15, 1.0, 1.0)
    return nodes


RP = {
    "key": "rp",
    "label": "Reduced Polynomial N=1",
    "kind": "reduced_polynomial",
    "g0": 2.0 * 4038461.5384615385,
    "s_atol": 2000.0,
    "le_atol": 1e-3,
    "evol_atol": 1e-2,
}

HF = {
    "key": "hf",
    "label": "Hyperfoam N=1",
    "kind": "hyperfoam",
    "g0": 1.0,
    "s_atol": 2e-4,
    "le_atol": 1e-6,
    "evol_atol": 1e-5,
}


def material_block(mat):
    if mat["kind"] == "reduced_polynomial":
        return [
            "*MATERIAL, NAME=MAT-1",
            "*DENSITY",
            "1000.0, 0.0",
            "*HYPERELASTIC, REDUCED POLYNOMIAL",
            "4038461.5384615385, 1.1428571428571431e-07",
        ]
    return [
        "*MATERIAL, NAME=MAT-1",
        "*HYPERFOAM, N=1",
        "1.0, 2.0, 0.2",
    ]


def common_head(desc, mat, warp=False, extra_comments=()):
    nodes = cube_nodes(warp=warp)
    lines = [
        "*HEADING",
        f"c3d8 hyperelastic validation: {desc}",
    ]
    lines += [f"** {c}" for c in extra_comments]
    lines += ["*NODE"]
    lines += [f"{i + 1}, {fmt(x)}, {fmt(y)}, {fmt(z)}" for i, (x, y, z) in enumerate(nodes)]
    lines += [
        "*ELEMENT, TYPE=C3D8",
        "1, 1, 2, 3, 4, 5, 6, 7, 8",
        "*ELSET, ELSET=EALL",
        "1",
    ]
    lines += material_block(mat)
    lines += [
        "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1",
        ",",
        "*AMPLITUDE, NAME=AMP-1",
        "0.0, 0.0, 1.0, 1.0",
    ]
    return lines, nodes


def step_footer(lines):
    lines += [
        "*OUTPUT, FIELD, VARIABLE=ALL",
        "*OUTPUT, HISTORY, VARIABLE=ALL",
        "*RESTART, WRITE, FREQUENCY=0",
        "*END STEP",
    ]
    return lines


def prescribed_inp(desc, mat, field, warp=False, extra_comments=()):
    lines, nodes = common_head(desc, mat, warp=warp, extra_comments=extra_comments)
    lines += [
        "*STEP, NAME=Step-1, NLGEOM=YES",
        "*STATIC",
        "0.1, 1.0, 1.0e-05, 1.0",
        "*BOUNDARY, AMPLITUDE=AMP-1",
    ]
    for i, (x, y, z) in enumerate(nodes):
        u = field(x, y, z)
        for d in range(3):
            lines.append(f"{i + 1}, {d + 1}, {d + 1}, {fmt(u[d])}")
    step_footer(lines)
    return "\n".join(lines) + "\n"


def free_x_inp(desc, mat, disp, warp=False, extra_comments=()):
    lines, _ = common_head(desc, mat, warp=warp, extra_comments=extra_comments)
    lines += [
        "*NSET, NSET=X0",
        "1, 4, 5, 8",
        "*NSET, NSET=X1",
        "2, 3, 6, 7",
        "*NSET, NSET=Y0",
        "1, 2, 5, 6",
        "*NSET, NSET=Z0",
        "1, 2, 3, 4",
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
    step_footer(lines)
    return "\n".join(lines) + "\n"


def build_cases():
    cases = []

    def add(name, description, tags, inp, mat, fully_prescribed):
        cases.append(
            {
                "name": name,
                "description": description,
                "tags": tags,
                "inp": inp,
                "mat": mat,
                "fully_prescribed": fully_prescribed,
            }
        )

    for mat in (RP, HF):
        tag = mat["key"]
        mlabel = mat["label"]
        base_tags = [
            "c3d8_hyper",
            "c3d8",
            "hyperelastic",
            "implicit",
            "nonlinear-static",
            "nlgeom",
            "single-element",
            "validation",
            tag,
        ]

        name = f"c3d8_hyper_v101_{tag}_tens50_free"
        desc = (
            f"V101 C3D8 单单元单轴拉伸 50%（{mlabel}）：单位立方体 x=1 面 u1=+0.5，"
            "y/z 横向自由（对称面法向约束）；验证材料接入、泊松收缩与全部 8 个积分点 S/LE/EVOL 与 Abaqus 一致。"
        )
        inp = free_x_inp(
            name,
            mat,
            0.5,
            extra_comments=(
                "V101: unit cube, x=1 face U1=+0.5, lateral y/z free.",
                "C3D8 full integration has no hourglass modes; no section controls needed.",
            ),
        )
        add(name, desc, base_tags + ["v1", "tension", "free-lateral"], inp, mat, False)

        name = f"c3d8_hyper_v104_{tag}_shear050"
        desc = (
            f"V104 C3D8 单单元仿射简单剪切 gamma=0.5（{mlabel}）：全部节点 u_x=0.5*Y、u_y=u_z=0，"
            "F=I+0.5 e1(x)e2；全位移指定，按 8 个积分点 S/LE/EVOL 校核剪切与法向应力（U 不作验收判据）。"
        )
        inp = prescribed_inp(
            name,
            mat,
            lambda x, y, z: (0.5 * y, 0.0, 0.0),
            extra_comments=(
                "V104: affine simple shear gamma=0.5, all 24 DOFs prescribed.",
                "U is not an acceptance criterion; compare S/LE/EVOL.",
            ),
        )
        add(name, desc, base_tags + ["v1", "shear", "affine"], inp, mat, True)

        name = f"c3d8_hyper_v201_{tag}_nonuniform_isochoric"
        desc = (
            f"V201 C3D8 非均匀等体积剪切（{mlabel}）：全部节点 u_x=0.5*Y*Z、u_y=u_z=0，"
            "F=[[1,0.5Z,0.5Y],[0,1,0],[0,0,1]]，各积分点 J_i=Jbar=1 但剪切随 Z 变化；"
            "验证 8 个积分点独立保留与逐点材料响应（U 不作验收判据）。"
        )
        inp = prescribed_inp(
            name,
            mat,
            lambda x, y, z: (0.5 * y * z, 0.0, 0.0),
            extra_comments=(
                "V201: nonuniform isochoric shear u_x=0.5*Y*Z, all 24 DOFs prescribed.",
                "All IPs have J_i=Jbar=1 while shear varies with Z.",
            ),
        )
        add(name, desc, base_tags + ["v2", "nonuniform", "isochoric", "affine"], inp, mat, True)

        name = f"c3d8_hyper_v202_{tag}_nonuniform_volumetric"
        desc = (
            f"V202 C3D8 非均匀体积变化（{mlabel}）：全部节点 u_x=0.4*X*Z、u_y=u_z=0，"
            "原始 J_i 下层 1.084530、上层 1.315470，体积平均 Jbar=1.2；"
            "验证体积平均 Fbar_i=(Jbar/J_i)^(1/3) F_i 修正及 LE 迹 ln(1.2)（U 不作验收判据）。"
        )
        inp = prescribed_inp(
            name,
            mat,
            lambda x, y, z: (0.4 * x * z, 0.0, 0.0),
            extra_comments=(
                "V202: nonuniform volumetric u_x=0.4*X*Z, all 24 DOFs prescribed.",
                "Raw IP J_i=1.084530/1.315470; element volume average Jbar=1.2.",
            ),
        )
        add(name, desc, base_tags + ["v2", "nonuniform", "volumetric", "affine"], inp, mat, True)

        name = f"c3d8_hyper_v205_{tag}_warp_combined"
        desc = (
            f"V205 C3D8 Warp 复合变形（{mlabel}）：节点 7 移至 (1.15,1,1)，"
            "全部节点 u_x=0.4*X*Z+0.5*Y*Z、u_y=-0.1*X*Z、u_z=0；"
            "非正交参考构形与非等权体积平均，按 S/LE/EVOL 校核（U 不作验收判据）。"
        )
        inp = prescribed_inp(
            name,
            mat,
            lambda x, y, z: (0.4 * x * z + 0.5 * y * z, -0.1 * x * z, 0.0),
            warp=True,
            extra_comments=(
                "V205: warped cube (node 7 at 1.15,1,1), combined nonuniform field.",
                "u_x=0.4*X*Z+0.5*Y*Z, u_y=-0.1*X*Z, u_z=0; all 24 DOFs prescribed.",
            ),
        )
        add(name, desc, base_tags + ["v2", "warp", "nonuniform", "affine"], inp, mat, True)

        name = f"c3d8_hyper_v302_{tag}_warp_comp50_free"
        desc = (
            f"V302 C3D8 Warp 压缩 50% 横向自由（{mlabel}）：节点 7 移至 (1.15,1,1)，"
            "x=1 面 u1=-0.5，y/z 横向自由；验证自由求解、体积平均与内力装配，"
            "比较全部节点位移与 8 个积分点 S/LE/EVOL。"
        )
        inp = free_x_inp(
            name,
            mat,
            -0.5,
            warp=True,
            extra_comments=(
                "V302: warped cube (node 7 at 1.15,1,1), x=1 face U1=-0.5, lateral free.",
            ),
        )
        add(name, desc, base_tags + ["v3", "warp", "compression", "free-lateral"], inp, mat, False)

    return cases


def compare_specs(case):
    name = case["name"]
    mat = case["mat"]
    base = f"./{SUITE_REL}/{name}/{name}"
    return [
        {
            "baseline": f"{base}_abaqus_disp.csv",
            "actual": f"{base}_disp.csv",
            "type": "csv",
            "rtol": 0.02,
            "atol": 1e-8,
        },
        {
            "baseline": f"{base}_abaqus_elements.csv",
            "actual": f"{base}_elements.csv",
            "type": "element_fields",
            "rtol": 0.02,
            "atol": mat["s_atol"],
            "channels": {
                "S": {"atol": mat["s_atol"]},
                "LE": {"atol": mat["le_atol"]},
                "EVOL": {"atol": mat["evol_atol"]},
            },
        },
    ]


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
                    "expected": {
                        "return_code": 0,
                        "output_contains": ["Application finished successfully"],
                    },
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
                    "expected": {
                        "return_code": 0,
                        "output_contains": ["Application finished successfully"],
                    },
                },
            ],
        },
        "expected": {"compare_files": compare_specs(case)},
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
        "模型与验收标准同 implicit/element/c3d8/hyperelastic/validation_cases.json。",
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
                    "expected": {
                        "return_code": 0,
                        "output_contains": ["Application finished successfully"],
                    },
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
        print(f"check OK: {len(cases)} 个 c3d8 hyperelastic validation/regression 用例")
    else:
        print(f"已生成 {len(cases)} 个 c3d8 hyperelastic validation/regression 用例 -> {SUITE_REL}")


if __name__ == "__main__":
    main()
