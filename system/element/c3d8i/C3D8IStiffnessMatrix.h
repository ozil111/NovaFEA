// C3D8IStiffnessMatrix.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <entt/entt.hpp>
#include <Eigen/Dense>

// -------------------------------------------------------------------
// **C3D8I 单元刚度矩阵（不可压缩模式 / incompatible modes）**
//
// 8 节点六面体，2×2×2 高斯积分，叠加 Abaqus/Standard C3D8I 的 13 个
// 内部自由度（9 个 α + 4 个 β），逐单元静力凝聚后返回 24×24 刚度。
// 公式来源：Abaqus Theory "Continuum elements with incompatible modes"
// （几何线性表述，Simo & Rifai 1990 / Taylor et al. 1976）：
//   G̃(ξ) = α_i · [j(0)/j(ξ)] · ξ_i·t⁻¹ + β_j · [j(0)/j(ξ)] · ϑ_j · I
//   t = ∂x/∂ξ|ξ=0，j = det(∂x/∂ξ)
// 主模态用单元中心 Jacobian 计算梯度；体积因子 j(0)/j(ξ) 使
// ∫ G̃ dV ≡ 0，因此任意畸变网格上的常应变 patch test 精确通过。
//
// 参考 solver_simdroid 的 Hex8I（几何非线性实现）在同一模式集上的
// 构造，本文件只实现小变形线性部分，不含 Hill/Hughes-Winget 旋转。
// -------------------------------------------------------------------

/**
 * @brief 计算 C3D8I 单元的凝聚刚度矩阵（raw 缓冲区版本）
 * @param registry EnTT registry，包含单元和节点数据
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)，由调用者传入
 * @param Ke_output 输出的 24x24 刚度缓冲区（row-major，576 个 double）
 * @details
 *   - K = Σ_ip B̄ᵀ·D·B̄·detJ，其中 B̄ = [B_u, B_α, B_β]（6×37）
 *   - 静力凝聚：K* = K_uu - K_uq·K_qq⁻¹·K_qu（q 为 13 个内部自由度）
 *   - 几何非法（退化 / 负 Jacobian / 中心 Jacobian 奇异）时抛出异常，
 *     错误信息含单元编号，由上层转换为求解失败（退出码 1）
 * @throws std::runtime_error 单元缺少必要组件，或几何非法
 */
void compute_c3d8i_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    double* Ke_output
);

/**
 * @brief 从当前位移场计算 C3D8I 单元 8 个积分点的应力和应变（后处理用）
 * @param registry EnTT registry
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)
 * @param stress 输出: 应力分量，行=积分点(1..8，Abaqus 编号顺序)，
 *               列=Voigt XX,YY,ZZ,XY,YZ,XZ
 * @param strain 输出: 应变分量（工程剪应变），布局同 stress
 * @param evol 输出: 单元体积（Σ detJ·w）
 * @return true 成功, false 失败（缺少必要组件）
 * @details 内部模态由当前节点位移回代：
 *          q = -K_qq⁻¹·K_qu·u，再按 ε = B_u·u + B_q·q 恢复增强应变。
 */
bool compute_c3d8i_stress_strain_ip(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Matrix<double, 8, 6>& stress,
    Eigen::Matrix<double, 8, 6>& strain,
    double& evol
);
