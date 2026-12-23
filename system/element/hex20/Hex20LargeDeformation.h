// Hex20LargeDeformation.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"
#include "element/ElementFailure.h"
#include "element/GeometryStressSource.h"

// -------------------------------------------------------------------
// **C3D20 (二阶六面体) 大变形 (NLGEOM) 单元内核 — 27 高斯点 Hughes-Winget
//   中点增量**
//
// 算法约定与 tet10_lg / c3d8_lg / c3d8i_lg 同源:
//   - 27 个高斯点 (3×3×3, 与 Hex20StiffnessMatrix.cpp 同一张表: ζ 外层、η 中层、
//     ξ 内层, ip = iz*9 + iy*3 + ix), 每点独立运动学与 Cauchy 应力历史;
//   - 增量运动学: x_mid = x_n + (u_trial - u_n)/2, H = grad_mid(Δu),
//     de = sym(H) (Voigt 工程剪), W = skew(H),
//     dR = (I - W/2)^-1 (I + W/2) (Cayley 旋转);
//   - Cauchy 应力增量更新: sigma_trial = dR sigma_n dR^T + C : de
//     (sigma_n 取自已提交 state_n.stress[ip], 首增量为零);
//   - 内力为当前构形 Cauchy 应力格式:
//     f_Aa = Σ_ip w·detJ_end·sigma_aj·∂N_A/∂x_j|_end;
//   - 切线: 终点构形逐点积分 BᵀDB 与几何项 (对称空间切线); 几何项的应力由
//     GeometryStressSource 选择（试算应力或旋转后的收敛应力），内力与材料
//     切线始终取完整试算应力；
//   - trial 状态写 Component::C3D20LGState (27 IP Cauchy 应力 S、空间对数
//     应变 LE = 0.5 log(FFᵀ) 且剪分量为工程剪、当前体积 EVOL)。
//
// 几何护栏: 初始/中点/终点构形任一 IP detJ 非有限/非正, 或相对 Hadamard
// 上界近奇异 -> eval_ok=false -> 调用方 cutback (对应 UEL pnewdt 语义)。
//
// 首版限制 (实现取舍, 不是隐含语义):
//   1. 材料为小应变各向同性线弹性 D(E, ν) 的客观增量 (hypoelastic);
//   2. 无 B-bar / 选择性缩减积分 (二阶六面体按 27 点全积分)。
// -------------------------------------------------------------------

namespace hex20_lg {

/**
 * @brief 几何切线 (初始应力刚度) 使用的应力来源
 * @details 公共数值语义见 element::GeometryStressSource; 本内核实现该选择:
 *          本增量尚未做过线性求解时几何切线只用旋转后的收敛应力
 *          σᵣ = dR σₙ dRᵀ，之后的求解才用含弹性增量的完整试算应力。
 *          两种情况下内力与材料切线 (BᵀDB) 相同。
 */
using GeometryStressSource = element::GeometryStressSource;

struct Hex20LGElementResult {
    element::ElementFailure evaluation_failure;  // 单元求值失败（几何/运动学/凝聚等）
    bool eval_ok = false;  // false -> 调用方按 evaluation_failure 处置（可缩步或终止）
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    double ke[60 * 60] = {};     // row-major 切线刚度 K_t
    double f_int[60] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    Component::C3D20LGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/**
 * @brief 计算 C3D20 单元的大变形 (NLGEOM) 内力、切线与逐 IP trial 状态
 * @param coords0  初始坐标，node-major（A*3+i），60 个 double
 * @param u_trial  增量终点试位移（总位移），node-major
 * @param u_n      增量起点总位移（HW 增量运动学的已提交构形），node-major
 * @param state_n  增量起点的收敛状态（sigma_n 取自 state_n.stress[ip]）
 * @param E, nu    线弹性材料参数
 * @param need_tangent   是否计算切线（Newton 残差阶段可为 false）
 * @param geometry_stress 几何切线使用的应力来源（见 GeometryStressSource）；
 *                        由分析流程按增量内线性求解计数选择
 * @return 结果结构体；eval_ok=false 时其余输出无意义
 */
Hex20LGElementResult compute_hex20_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D20LGState& state_n,
    double E, double nu,
    bool need_tangent,
    GeometryStressSource geometry_stress = GeometryStressSource::TrialStress);

}  // namespace hex20_lg
