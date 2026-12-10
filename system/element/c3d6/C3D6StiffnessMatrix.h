// C3D6StiffnessMatrix.h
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
// **C3D6 单元刚度矩阵计算（6 节点楔形 / penta）**
//
// 节点编号（Abaqus C3D6）：1-2-3 为底面三角形（逆时针），4-5-6 为顶面，
// 4/5/6 分别位于 1/2/3 的正上方（棱柱对应节点）。
// 参数坐标：三角形 L = (1-r-s, r, s)，轴向 t ∈ [-1, 1]；
//   N_i     = L_i (1-t)/2   (i = 1..3)
//   N_{i+3} = L_i (1+t)/2
// 积分规则与 Abaqus 一致：三角形重心 (r,s) = (1/3, 1/3) 乘轴向两点
// Gauss t = ±1/√3；参数域体积 = 三角形面积 1/2 × 轴向长度 2，
// 权重 = 1/2 × 1 = 1/2（积分号含于 detJ）。
// -------------------------------------------------------------------

/**
 * @brief 计算 C3D6 单元的小应变刚度矩阵（raw 缓冲区版本，零堆分配）
 * @param registry EnTT registry，包含单元和节点数据
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)，Voigt 顺序 XX,YY,ZZ,XY,YZ,XZ
 * @param Ke_output 输出的刚度矩阵缓冲区（row-major，至少 18x18 = 324 个 double）
 * @details
 *   - 积分：2 个积分点，Ke = Σ w·detJ·Bᵀ·D·B（w = 1/2）
 *   - 几何校验：任一积分点 detJ 非有限 / 非正，或相对奇异（相对 Hadamard
 *     上界 ‖J₀‖‖J₁‖‖J₂‖ 的比值 < 1e-12，量纲无关）时抛出异常
 *     （错误信息含单元编号），由上层转换为求解失败（退出码 1），
 *     不允许静默跳过
 *
 * @throws std::runtime_error 单元缺少必要组件，或几何非法
 *（退化 / 负 Jacobian / 体积非正）
 */
void compute_c3d6_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    double* Ke_output
);

/**
 * @brief 从当前位移场计算 C3D6 单元 2 个积分点的应力和应变（后处理用）
 * @param registry EnTT registry
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)，Voigt 顺序 XX,YY,ZZ,XY,YZ,XZ
 * @param stress 输出: 应力分量，行=积分点(1..2)，列=Voigt XX,YY,ZZ,XY,YZ,XZ
 * @param strain 输出: 应变分量（工程剪应变），布局同 stress
 * @param evol 输出: 单元体积（Σ w·detJ，与 Abaqus EVOL 同定义）
 * @return true 成功, false 失败（缺少必要组件）
 *
 * @note 积分点顺序与刚度核一致：IP1 对应 t<0（靠近底面 1-2-3），IP2 对应
 *   t>0，与 Abaqus C3D6 积分点编号相同。几何非法时与刚度核一样抛出异常。
 */
bool compute_c3d6_stress_strain_ip(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Matrix<double, 2, 6>& stress,
    Eigen::Matrix<double, 2, 6>& strain,
    double& evol
);
