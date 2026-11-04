// C3D8StiffnessMatrix.h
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
// **C3D8 单元刚度矩阵计算（全积分）**
// 8 节点六面体，2×2×2 高斯积分（每个方向 ±1/√3，权重 1）。
// 参考 NovaFea\docs\reference_abaqus\Solid_isoparametric_quadrilaterals_
// and_hexahedra（一阶砖单元全积分 / 等参插值）。
// -------------------------------------------------------------------

/**
 * @brief 计算 C3D8 单元的刚度矩阵（raw 缓冲区版本，零堆分配）
 * @param registry EnTT registry，包含单元和节点数据
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)，由调用者传入
 * @param Ke_output 输出的刚度矩阵缓冲区（row-major，至少 24x24 = 576 个 double）
 * @details
 *   - 积分：2×2×2 高斯点，Ke = Σ Bᵀ·D·B·detJ
 *   - 几何校验：任一积分点 detJ 非有限 / 非正，或相对奇异（相对 Hadamard
 *     上界 ‖J₀‖‖J₁‖‖J₂‖ 的比值 < 1e-12，量纲无关）时抛出异常
 *     （错误信息含单元编号），由上层转换为求解失败（退出码 1），
 *     不允许静默跳过
 *
 * @throws std::runtime_error 单元缺少必要组件，或几何非法
 *（退化 / 负 Jacobian / 体积非正）
 */
void compute_c3d8_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    double* Ke_output
);

/**
 * @brief 从当前位移场计算 C3D8 单元 8 个积分点的应力和应变（后处理用）
 * @param registry EnTT registry
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)
 * @param stress 输出: 应力分量，行=积分点(1..8，Abaqus 编号顺序)，列=Voigt XX,YY,ZZ,XY,YZ,XZ
 * @param strain 输出: 应变分量（工程剪应变），布局同 stress
 * @param evol 输出: 单元体积（Σ detJ·w）
 * @return true 成功, false 失败（缺少必要组件）
 *
 * @note 积分点编号顺序与 Abaqus 六面体一致（ξ 最内层循环，即 ζ 外层、η 中层、ξ 内层）：
 *   (ξ,η,ζ) = (-,-,-),(+,-,-),(-,+,-),(+,+,-),(-,-,+),(+,-,+),(-,+,+),(+,+,+)
 */
bool compute_c3d8_stress_strain_ip(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Matrix<double, 8, 6>& stress,
    Eigen::Matrix<double, 8, 6>& strain,
    double& evol
);
