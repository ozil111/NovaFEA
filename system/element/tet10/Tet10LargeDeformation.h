// Tet10LargeDeformation.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"

// -------------------------------------------------------------------
// **C3D10 (二阶四面体) 大变形 (NLGEOM) 单元内核 — 4 高斯点 Hughes-Winget
//   中点增量**
//
// 首版目标: 让 C3D10 + NLGEOM 能被求解、被输出并进入与 Abaqus 的结果对比
// 阶段, 不追求与 Abaqus 逐点一致 (本轮为红灯阶段)。
//
// 算法约定与 tet4_lg / c3d8_lg / c3d8i_lg 同源:
//   - 4 个高斯点 (与 Tet10StiffnessMatrix.cpp 同一张表: 第 k 个积分点 =
//     第 k 个体积坐标取 b, 权重 w = 1/24), 每点独立运动学与 Cauchy 应力历史;
//   - 增量运动学: x_mid = x_n + (u_trial - u_n)/2, H = grad_mid(Δu),
//     de = sym(H) (Voigt 工程剪), W = skew(H),
//     dR = (I - W/2)^-1 (I + W/2) (Cayley 旋转);
//   - Cauchy 应力增量更新: sigma_trial = dR sigma_n dR^T + C : de
//     (sigma_n 取自已提交 state_n.stress[ip], 首增量为零);
//   - 内力为当前构形 Cauchy 应力格式:
//     f_Aa = Σ_ip w·detJ_end·sigma_aj·∂N_A/∂x_j|_end;
//   - 切线: 对试位移的中心差分 FD + 对称化 (参照 tet4_lg / c3d8i_lg;
//     装配端 LDLT 只读下三角);
//   - trial 状态写 Component::C3D10LGState (4 IP Cauchy 应力 S、空间对数
//     应变 LE = 0.5 log(FFᵀ) 且剪分量为工程剪、当前体积 EVOL)。
//
// 几何护栏: 初始/中点/终点构形任一 IP detJ 非有限/非正, 或相对 Hadamard
// 上界近奇异 -> geom_ok=false -> 调用方 cutback (对应 UEL pnewdt 语义)。
//
// 首版限制 (实现取舍, 不是隐含语义):
//   1. 材料为小应变各向同性线弹性 D(E, ν) 的客观增量 (hypoelastic);
//   2. 无 B-bar / 选择性缩减积分 (二阶四面体按 4 点全积分);
//   3. 切线为 FD 切线, 不实现几何切线应力来源选择
//      (formulation::supports_geometry_stress_source 对本内核返回 false)。
// -------------------------------------------------------------------

namespace tet10_lg {

struct Tet10LGElementResult {
    bool geom_ok = false;        // false -> 调用方触发 cutback (同 UEL pnewdt)
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    double ke[30 * 30] = {};     // row-major 切线刚度 K_t
    double f_int[30] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    Component::C3D10LGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/**
 * @brief 计算 C3D10 单元的大变形 (NLGEOM) 内力、切线与逐 IP trial 状态
 * @param coords0  初始坐标，node-major（A*3+i），30 个 double
 * @param u_trial  增量终点试位移（总位移），node-major
 * @param u_n      增量起点总位移（HW 增量运动学的已提交构形），node-major
 * @param state_n  增量起点的收敛状态（sigma_n 取自 state_n.stress[ip]）
 * @param E, nu    线弹性材料参数
 * @param need_tangent   是否计算切线（Newton 残差阶段可为 false）
 * @return 结果结构体；geom_ok=false 时其余输出无意义
 */
Tet10LGElementResult compute_tet10_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D10LGState& state_n,
    double E, double nu,
    bool need_tangent);

}  // namespace tet10_lg
