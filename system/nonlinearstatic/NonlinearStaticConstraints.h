// NonlinearStaticConstraints.h
// Nonlinear static (NLGEOM) SPC constraints, free-dof reduction and linear solve
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#pragma once

#include <string>
#include <vector>

#include <Eigen/Dense>
#include <entt/entt.hpp>

#include "assemble/AssemblySystem.h"
#include "prepare/SpcConstraints.h"

namespace nonlinearstatic {

/**
 * @brief SPC 指定位移信息与自由 DOF 映射
 * @details The collector itself is shared with linear static and modal
 *          (prepare::SpcInfo); this alias keeps the nonlinear naming used by
 *          the Newton loop. The time-application rule stays here: nonlinear
 *          static evaluates prescribed_displacements() at t_new (RAMP by
 *          t/endtime or the amplitude curve), whereas linear static applies the
 *          declared value at the end time.
 *          mortar tie 消元变换的初始化继续由 runner 完成 (需要
 *          ContactPreprocessor 的标量约束行), 不属于本模块。
 */
using ConstraintInfo = prepare::SpcInfo;

/**
 * @brief t 时刻的外力向量 (节点力按曲线求值缩放; 表面压力无幅值时按 RAMP 缩放)
 * @details u 给定时表面压力在对应位移构形上计算 (跟随载荷), 否则按参考构形
 *          (死载荷); 按需产生外力对位移的导数 triplets。
 * @note 每次调用先 reset 再 apply 节点外力 (节点 ExternalForce 为迭代暂存)。
 */
Eigen::VectorXd build_force_vector_at(entt::registry& registry, int ndof, double t,
                                      const Eigen::VectorXd* u = nullptr,
                                      std::vector<Eigen::Triplet<double>>* force_derivative = nullptr);

/**
 * @brief 求解 K_ff δu = R_free, LDLT 失败回退 SparseLU; 返回 false 表示分解失败
 * @details mortar 接触和跟随压力切线可非对称; LDLT 只读下三角会静默对称化,
 *          必须直接走 SparseLU (nonsymmetric=true)。
 */
bool solve_reduced(const AssemblySystem::SparseMatrix& Kff,
                   const Eigen::VectorXd& rhs, Eigen::VectorXd& uf,
                   bool nonsymmetric = false);

/** @brief 从全量稀疏矩阵缩减出自由-自由块 K_ff */
AssemblySystem::SparseMatrix reduce_to_free(
    const AssemblySystem::SparseMatrix& K,
    const std::vector<int>& old_to_free, int nfree);

}  // namespace nonlinearstatic
