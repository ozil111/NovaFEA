// Tet10StiffnessMatrix.h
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
// **C3D10 二阶四面体单元（线弹性小变形）**
// 10 节点（4 角点 + 6 边中点），4 点高斯全积分。
// -------------------------------------------------------------------

/**
 * @brief 计算 Tet10 单元的刚度矩阵（raw 缓冲区版本）
 * @param registry EnTT registry，包含单元和节点数据
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6, Voigt: xx,yy,zz,xy,yz,xz)
 * @param Ke_output 输出的刚度矩阵缓冲区（row-major，至少 30x30 = 900 个 double）
 * @details
 *   - 节点编号（与 Abaqus C3D10 / VTK_QUADRATIC_TETRA 一致）：
 *     1..4 角点；5=mid(1,2), 6=mid(2,3), 7=mid(1,3),
 *     8=mid(1,4), 9=mid(2,4), 10=mid(3,4)
 *   - 积分：4 点高斯积分，Ke = Σ w·detJ·Bᵀ·D·B（w = 1/24）
 *   - 几何校验：任一积分点 detJ 非有限 / 非正，或相对奇异（相对
 *     Hadamard 上界比值 < 1e-12，与 C3D8 核同准则）时抛出异常
 *     （错误信息含单元编号），由上层转换为求解失败（退出码 1）
 *
 * @throws std::runtime_error 单元缺少必要组件，或几何非法
 */
void compute_tet10_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    double* Ke_output
);

/**
 * @brief 从当前位移场计算 Tet10 单元 4 个积分点的应力和应变（后处理用）
 * @param registry EnTT registry
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)
 * @param stress 输出: 应力分量，行=积分点(1..4)，列=Voigt XX,YY,ZZ,XY,YZ,XZ
 * @param strain 输出: 应变分量（工程剪应变），布局同 stress
 * @param evol 输出: 单元体积（Σ w·detJ）
 * @return true 成功, false 失败（缺少必要组件）
 *
 * @note 积分点编号顺序暂取“第 k 个积分点 = 第 k 个体积坐标取大值 b”的
 *   对称排列；与 Abaqus C3D10 输出积分点顺序的对应关系待对拍确认。
 */
bool compute_tet10_stress_strain_ip(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Matrix<double, 4, 6>& stress,
    Eigen::Matrix<double, 4, 6>& strain,
    double& evol
);
