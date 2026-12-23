// Tet4LargeDeformation.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"
#include "element/ElementFailure.h"

// -------------------------------------------------------------------
// **Tet4 (C3D4) 大变形 (NLGEOM) 单元内核 — Hughes-Winget 中点增量**
//
// 算法复用 C3D8R (hughes_winget_kinematics / update_stress_cauchy_hw)
// 的约定, 数值定位证据见 docs/validation/tet4-lg-algorithm-diff-20261106.md
// (SVK 与 sigma=C:LE 均被 t01/t02 排除):
//   - x_mid = x_n + 0.5 (u_trial - u_n); H = grad_mid(u_trial - u_n)
//     (Tet4 常应变单元, 中点常梯度), de = sym(H) (工程剪 Voigt),
//     W = skew(H), dR = (I - W/2)^-1 (I + W/2) (Cayley 旋转)
//   - Cauchy 增量更新 sigma_trial = dR sigma_n dR^T + C : de
//     (sigma_n 取自已提交 state_n.stress, 首增量为零)
//   - 内力为当前构形 Cauchy 应力格式: f_A = v_end sigma grad_current(N_A)
//     (v_end = |det T_end|/6, 常梯度为 T_end 逆矩阵的列)
//   - 切线为中心差分 FD 切线 + 对称化 (参照 C3D8R
//     compute_meanfield_fd_tangent; 装配端 LDLT 只读下三角)
//   - trial 状态复用 Component::C3D8LGState 的输出子集 (stress = 当前构形
//     Cauchy 应力, le_strain = 空间对数应变 0.5 log(FF^T) 且剪分量为
//     工程剪, evol = 当前体积), x0/alpha_eas/hg_force_q 对 tet4 无意义,
//     置零
//
// 接口约定与 c3d8r_lg::compute_c3d8r_lg_element 对齐 (eval_ok=false ->
// 调用方 cutback; trial 由调用方在增量收敛后提交)。
// -------------------------------------------------------------------

namespace tet4_lg {

struct Tet4LGElementResult {
    element::ElementFailure evaluation_failure;  // 单元求值失败（几何/运动学/凝聚等）
    bool eval_ok = false;  // false -> 调用方按 evaluation_failure 处置（可缩步或终止）
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    double ke[12 * 12] = {};     // row-major 切线刚度 K_t
    double f_int[12] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    Component::C3D8LGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/**
 * @brief 计算 Tet4 单元的大变形 (NLGEOM) 内力、切线与 trial 状态
 * @param coords0  初始坐标，node-major（A*3+i），12 个 double
 * @param u_trial  增量终点试位移（总位移），node-major
 * @param u_n      增量起点总位移（HW 增量运动学的已提交构形）
 * @param state_n  增量起点的收敛状态（sigma_n 取自 state_n.stress）
 * @param E, nu    线弹性材料参数
 * @param need_tangent   是否计算切线（Newton 残差阶段可为 false）
 * @return 结果结构体；eval_ok=false 时其余输出无意义
 */
Tet4LGElementResult compute_tet4_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8LGState& state_n,
    double E, double nu,
    bool need_tangent);

}  // namespace tet4_lg
