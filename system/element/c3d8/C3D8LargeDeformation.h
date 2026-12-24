// C3D8LargeDeformation.h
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
// **C3D8 全积分大变形 (NLGEOM) 单元内核 — 8 高斯点 Hughes-Winget 中点增量**
//
// 消除 LG 套件 gap#1（每单元单积分点状态/输出）：每个单元在 8 个
// 高斯点（2×2×2，IP 编号顺序与 Abaqus 六面体一致，与小应变 C3D8 核
// 共用同一张高斯表）各自维护独立的 Cauchy 应力历史与运动学。
//
// 算法约定对齐 tet4_lg（docs/validation/tet4-lg-algorithm-diff-20261106.md）
// 与 c3d8r_lg 的 Hughes-Winget 路径，扩展到逐积分点：
//   - 每点三构形 Jacobian：J0（初始）、J_mid、J_end；任一点
//     detJ 非有限/非正（或相对初始体积退化）→ eval_ok=false，
//     调用方触发 cutback（对应 UEL pnewdt 语义，覆盖 LG12 行为护栏）；
//   - 每点 HW 增量运动学：H = grad_mid(u_trial - u_n)，
//     de = sym(H)（Voigt 工程剪），W = skew(H)，
//     dR = (I - W/2)^-1 (I + W/2)（Cayley 旋转）；
//   - 有限变形 B-bar（选择性缩减积分，同小应变核 β̄ 技术）：应变增量
//     正分量加中点构形体积平均修正 (⟨tr H⟩_mid − tr H)/3，内力虚功梯度
//     做终点构形体积平均修正，LE 输出用 F̄ = F(J̄/J)^(1/3)（J̄=V_end/V_0）；
//   - 每点 Cauchy 增量更新 sigma_trial = dR sigma_n dR^T + C : dē
//     （sigma_n 取自已提交 state_n.stress[ip]，首增量为零）；
//   - 内力为当前构形 Cauchy 应力格式（含 B̄ 转置体积修正项）：
//     f_A = Σ_ip J̄·detJ0 · (B̄_end^ip)ᵀ · sigma^ip（修正体积权重
//     J̄ = V_end/V_0，lg09 内力候选 A/B；平均梯度按 detJ_end 加权）；
//   - 切线：逐 IP 材料项 w·B̄ᵀDB̄（abtdb，终点构形 B̄）
//     与几何项（lbricd，压力项与偏应力项），权重 w = J̄·detJ0；几何项的
//     应力由 GeometryStressSource 选择（试算应力或旋转后的收敛应力），
//     内力与材料项始终取完整试算应力；
//   - trial 状态逐 IP 写 C3D8FullLGState（stress = 当前构形 Cauchy
//     应力，le_strain = 空间对数应变 0.5 log(F̄F̄ᵀ) 且剪分量为工程剪，
//     evol = Σ w·detJ_end）。
//
// 接口约定与 c3d8r_lg::compute_c3d8r_lg_element / tet4_lg 对齐
// (eval_ok=false -> 调用方 cutback; trial 由调用方在增量收敛后提交)。
// -------------------------------------------------------------------

namespace c3d8_lg {

/**
 * @brief 几何切线 (初始应力刚度) 使用的应力来源
 * @details 公共数值语义见 element::GeometryStressSource; 本内核实现该选择:
 *          本增量尚未做过线性求解时几何切线只用旋转后的收敛应力
 *          σᵣ = dR σₙ dRᵀ，之后的求解才用含弹性增量的完整试算应力。
 *          两种情况下内力与材料切线 (B̄ᵀDB̄) 相同。
 */
using GeometryStressSource = element::GeometryStressSource;

struct C3D8FullLGElementResult {
    element::ElementFailure evaluation_failure;  // 单元求值失败（几何/运动学/凝聚等）
    bool eval_ok = false;  // false -> 调用方按 evaluation_failure 处置（可缩步或终止）
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    double ke[24 * 24] = {};     // row-major 切线刚度 K_t
    double f_int[24] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    Component::C3D8FullLGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/**
 * @brief 计算 C3D8 全积分单元的大变形 (NLGEOM) 内力、切线与逐 IP trial 状态
 * @param coords0  初始坐标，node-major（A*3+i），24 个 double
 * @param u_trial  增量终点试位移（总位移），node-major
 * @param u_n      增量起点总位移（HW 增量运动学的已提交构形），node-major
 * @param state_n  增量起点的收敛状态（sigma_n 取自 state_n.stress[ip]）
 * @param E, nu    线弹性材料参数
 * @param need_tangent   是否计算切线（Newton 残差阶段可为 false）
 * @param geometry_stress 几何切线使用的应力来源（见 GeometryStressSource）；
 *                        由分析流程按增量内线性求解计数选择
 * @return 结果结构体；eval_ok=false 时其余输出无意义
 */
C3D8FullLGElementResult compute_c3d8_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8FullLGState& state_n,
    double E, double nu,
    bool need_tangent,
    GeometryStressSource geometry_stress = GeometryStressSource::TrialStress);

}  // namespace c3d8_lg
