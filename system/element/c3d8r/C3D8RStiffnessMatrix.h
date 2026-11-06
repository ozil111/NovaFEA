// C3D8RStiffnessMatrix.h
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
// **C3D8R 单元刚度矩阵计算**
// 这是一个纯计算函数，用于计算 C3D8R（8 节点六面体）单元的刚度矩阵。
// 使用 B-bar 方法和单点积分（简化版本，暂不考虑沙漏控制）。
// -------------------------------------------------------------------

/**
 * @brief 计算 C3D8R 单元的刚度矩阵（raw 缓冲区版本，零堆分配）
 * @param registry EnTT registry，包含单元和节点数据
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)，由调用者传入（避免重复查找）
 * @param Ke_output 输出的刚度矩阵缓冲区（row-major，至少 24x24 = 576 个 double）
 * @details
 *   - 输入：单元实体（必须包含 Connectivity 组件）和 D 矩阵
 *   - 输出：24x24 row-major 刚度矩阵直接写入 Ke_output
 *   - 算法：使用 B-bar 方法，单点积分（参考 FORTRAN 代码）
 *   - 性能：全栈分配，适合在组装热循环中逐单元调用
 *
 * @throws std::runtime_error 如果单元缺少必要的组件
 */
void compute_c3d8r_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    double* Ke_output
);

/**
 * @brief 计算 C3D8R 单元的刚度矩阵（Eigen 动态矩阵版本）
 * @param registry EnTT registry，包含单元和节点数据
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)，由调用者传入（避免重复查找）
 * @param Ke_output 输出的刚度矩阵缓冲区（会被 resize 为 24x24）
 * @details 内部调用 raw 缓冲区版本，会有一次 24x24 的拷贝；
 *          组装等热路径请使用 double* 重载。
 *
 * @throws std::runtime_error 如果单元缺少必要的组件
 */
void compute_c3d8r_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::MatrixXd& Ke_output
);

/**
 * @brief 计算 C3D8R 单元的刚度矩阵（旧版接口，向后兼容）
 * @deprecated 使用输出参数版本以获得更好性能
 */
Eigen::Matrix<double, 24, 24> compute_c3d8r_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity
);

/**
 * @brief 从当前位移场计算 C3D8R 单元的应力和应变（后处理用）
 * @param registry EnTT registry
 * @param element_entity 单元实体句柄
 * @param D 材料的本构矩阵 (6x6)
 * @param stress 输出: 应力分量 S11,S22,S33,S12,S13,S23
 * @param strain 输出: 应变分量 E11,E22,E33,E12,E13,E23
 * @param evol 可选输出: 缩减积分点体积 detJ(中心)*WG（Abaqus EVOL 口径），可为 nullptr
 * @return true 成功, false 失败
 */
bool compute_c3d8r_stress_strain(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Vector<double, 6>& stress,
    Eigen::Vector<double, 6>& strain,
    double* evol = nullptr
);

