// C3D8RLargeDeformation.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"
#include "element/ElementFailure.h"
#include "element/GeometryStressSource.h"

// -------------------------------------------------------------------
// **C3D8R 大变形 (NLGEOM) 单元内核**
// 移植自 extern/vuel/src/uel_implicit*.for 的 NLGEOM=YES / MAT_MODEL=0
// 生产路径（Puso §5.1 当前构形递推稳定化 + Hughes-Winget 均值场应力更新
// + FD 均值场切线）。与 UEL 的语义映射：
//   UEL rhs    = -f_int
//   UEL amatrx = ke = K_stress(FD) + K_geometry(FD) + K_hg
//                （均值场切线按应力导数与几何导数两条路径分别差分后相加）
//   UEL SVARS  = C3D8LGState（trial 由调用方在增量收敛后提交）
//   UEL pnewdt = eval_ok == false 时由调用方执行 cutback
// -------------------------------------------------------------------

namespace c3d8r_lg {

/**
 * @brief 几何切线 (初始应力刚度) 使用的应力来源
 * @details 公共数值语义见 element::GeometryStressSource; 本内核实现该选择。
 *          依据: abaqus-research 2026-12-11-t05-lbricd-stress-origin 与
 *          2026-12-11-t05-ctrl11c-writer (T05, R2019x)。
 */
using GeometryStressSource = element::GeometryStressSource;

struct C3D8LGElementResult {
    element::ElementFailure evaluation_failure;  // 单元求值失败（几何/运动学/凝聚等）
    bool eval_ok = false;  // false -> 调用方按 evaluation_failure 处置（可缩步或终止）
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    bool mean_split_valid = false;  // 均值场两条导数路径分项已填充
    double ke[24 * 24] = {};     // row-major 切线刚度 K_t
    double f_int[24] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    // ke = ke_mean_stress + ke_mean_geometry + 增强沙漏切线。
    double ke_mean_stress[24 * 24] = {};
    double ke_mean_geometry[24 * 24] = {};
    Component::C3D8LGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/**
 * @brief 计算 C3D8R 单元的大变形 (NLGEOM) 内力、切线与 trial 状态
 * @param coords0  初始坐标，node-major（A*3+i），24 个 double
 * @param u_trial  增量终点试位移（总位移），node-major
 * @param u_n      增量起点总位移（收敛值），node-major
 * @param state_n  增量起点的收敛状态（对应 UEL SVARS）
 * @param E, nu    线弹性材料参数（MAT_MODEL=0）
 * @param invert_method  EAS K_aa 求逆方式：0=全逆，1=对角逆（props(2)）
 * @param need_tangent   是否计算切线（Newton 残差阶段可为 false）
 * @param geometry_stress 几何切线使用的应力来源（见 GeometryStressSource）；
 *                        由分析流程按增量内线性求解计数选择
 * @return 结果结构体；eval_ok=false 时其余输出无意义
 */
C3D8LGElementResult compute_c3d8r_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8LGState& state_n,
    double E, double nu,
    int invert_method,
    bool need_tangent,
    GeometryStressSource geometry_stress = GeometryStressSource::TrialStress);

}  // namespace c3d8r_lg
