// Hex20StiffnessMatrix.h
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
// **C3D20 二阶六面体单元（线弹性小变形）**
// 20 节点（8 角点 + 12 边中点），3×3×3 高斯全积分（27 个积分点）。
// -------------------------------------------------------------------

/**
 * @brief 计算 Hex20 单元的刚度矩阵（raw 缓冲区版本）
 * @param registry EnTT registry，包含单元和节点数据
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6, Voigt: xx,yy,zz,xy,yz,xz)
 * @param Ke_output 输出的刚度矩阵缓冲区（row-major，至少 60x60 = 3600 个 double）
 * @details
 *   - 节点编号（与 Abaqus C3D20 / VTK_QUADRATIC_HEXAHEDRON 一致）：
 *     1..8 角点（与 C3D8 相同）；边中点 9=mid(1,2), 10=mid(2,3),
 *     11=mid(3,4), 12=mid(4,1), 13=mid(5,6), 14=mid(6,7), 15=mid(7,8),
 *     16=mid(8,5), 17=mid(1,5), 18=mid(2,6), 19=mid(3,7), 20=mid(4,8)
 *   - 积分：3×3×3 高斯积分（每方向 ±√(3/5)、0，权重 5/9、8/9、5/9），
 *     Ke = Σ w·detJ·Bᵀ·D·B；积分点编号顺序沿用 C3D8 核已对拍验证的
 *     ζ 外层、η 中层、ξ 内层循环（与 Abaqus C3D20 输出积分点顺序的
 *     对应关系待对拍确认）
 *   - 标准小应变 B 矩阵（无 B-bar / 选择性缩减积分，与 Tet10 同理）
 *   - 几何校验：任一积分点 detJ 非有限 / 非正，或相对奇异（相对
 *     Hadamard 上界比值 < 1e-12，与 C3D8 / C3D10 核同准则）时抛出异常
 *     （错误信息含单元编号），由上层转换为求解失败（退出码 1）
 *
 * @note 解析器将 C3D20R / C3D20H 也映射到 type 320；本版一律按全积分
 *   C3D20 处理（27 点）。C3D20R（14 点缩减积分）的支持留待对拍后补充。
 *
 * @throws std::runtime_error 单元缺少必要组件，或几何非法
 */
void compute_hex20_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    double* Ke_output
);

/**
 * @brief 从当前位移场计算 Hex20 单元 27 个积分点的应力和应变（后处理用）
 * @param registry EnTT registry
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)
 * @param stress 输出: 应力分量，行=积分点(1..27)，列=Voigt XX,YY,ZZ,XY,YZ,XZ
 * @param strain 输出: 应变分量（工程剪应变），布局同 stress
 * @param evol 输出: 单元体积（Σ w·detJ）
 * @return true 成功, false 失败（缺少必要组件）
 *
 * @note 积分点顺序与 compute_hex20_stiffness_matrix 相同（ζ 外层、
 *   η 中层、ξ 内层），与 Abaqus 输出顺序的对应关系待对拍确认。
 */
bool compute_hex20_stress_strain_ip(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Matrix<double, 27, 6>& stress,
    Eigen::Matrix<double, 27, 6>& strain,
    double& evol
);
