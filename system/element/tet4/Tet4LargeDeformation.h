// Tet4LargeDeformation.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"

// -------------------------------------------------------------------
// **Tet4 (C3D4) 大变形 (NLGEOM) 单元内核 — 初版**
//
// 参考线弹性小应变算法 (Tet4StiffnessMatrix / Tet4InternalForce 的常数
// B 矩阵、单点积分、12x12 刚度) 扩展为总 Lagrange 格式的线弹性大变形
// (Saint-Venant-Kirchhoff):
//   - Green-Lagrange 应变 E = 1/2 (F^T F - I), F = I + grad u (grad 相对
//     初始构形, 常数梯度)
//   - 第二 Piola 应力 S = C : E (C 为参考构型线弹性矩阵, 与小应变 D 同
//     一套 Voigt 约定: [11,22,33,12,23,13], 工程剪应变)
//   - 内力 f_int = ∫ P gradN dV0 (第一 Piola P = F S_PK2, tet4 常应变
//     单点积分退化为 V0 * P * gradN_A)
//   - 切线为一致总 Lagrange 切线 δP = δF S + F δS (材料/初始位移/几何
//     刚度齐全), 严格对称
//   - trial 状态复用 Component::C3D8LGState 的输出子集 (stress = 当前构形
//     Cauchy 应力, le_strain = 空间对数应变 0.5 log(FF^T) 且剪分量为
//     工程剪, evol = 当前体积), x0/alpha_eas/hg_force_q 对 tet4 无意义,
//     置零
//
// 接口约定与 c3d8r_lg::compute_c3d8r_lg_element 对齐 (geom_ok=false ->
// 调用方 cutback; trial 由调用方在增量收敛后提交)。
// -------------------------------------------------------------------

namespace tet4_lg {

struct Tet4LGElementResult {
    bool geom_ok = false;        // false -> 调用方触发 cutback (同 UEL pnewdt=0.25)
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    double ke[12 * 12] = {};     // row-major 切线刚度 K_t
    double f_int[12] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    Component::C3D8LGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/**
 * @brief 计算 Tet4 单元的大变形 (NLGEOM) 内力、切线与 trial 状态
 * @param coords0  初始坐标，node-major（A*3+i），12 个 double
 * @param u_trial  增量终点试位移（总位移），node-major
 * @param u_n      增量起点总位移（保留参数，总 Lagrange 格式只依赖总位移）
 * @param state_n  增量起点的收敛状态（当前内核无历史依赖，保留参数对齐接口）
 * @param E, nu    线弹性材料参数
 * @param need_tangent   是否计算切线（Newton 残差阶段可为 false）
 * @return 结果结构体；geom_ok=false 时其余输出无意义
 */
Tet4LGElementResult compute_tet4_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8LGState& state_n,
    double E, double nu,
    bool need_tangent);

}  // namespace tet4_lg
