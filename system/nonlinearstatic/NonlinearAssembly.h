// NonlinearAssembly.h
// Nonlinear static (NLGEOM) element/tie/contact assembly
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#pragma once

#include <string>

#include <Eigen/Dense>
#include <entt/entt.hpp>

#include "assemble/AssemblySystem.h"
#include "element/ElementFailure.h"
#include "element/GeometryStressSource.h"

namespace state {
struct AcceptedState;
}

namespace nonlinearstatic {

struct AssembleResult {
    bool ok = true;        // 装配本身是否成功 (材料/连接等)
    bool eval_ok = true;   // 所有单元求值是否成功 (几何/运动学/凝聚等)
    std::string first_error;
    int fail_uid = -1;   // 优先报告的首个 fatal 求值失败单元 uid (诊断用)
    int fail_count = 0;  // 求值失败单元总数 (诊断用)
    bool fail_fatal = false;  // 任一失败属于参考/已接受构形 (终止失败)
    element::ElementFailureKind fail_kind = element::ElementFailureKind::Geometry;
    std::string fail_detail;  // 优先报告 fatal；否则首个可缩步失败的可复现诊断样例
    // 空间平均力统计 (Abaqus 收敛判据的分母): 单元施加到其节点自由度上的
    // 力分量绝对值之和, 以及参与统计的单元自由度条目数。接触/罚 tie 贡献
    // 不计入 (它们按约束反力处理, 不属于单元通量)。
    double element_flux_abs_sum = 0.0;
    int element_flux_count = 0;
};

/**
 * @brief 组装非线性系统的内力向量与(可选)切线刚度
 *
 * 两阶段并行:
 *   阶段1 (OpenMP): 逐单元纯计算 (compute_c3d8r_lg_element 为纯函数,
 *                   仅读 registry, 单元间无依赖); triplet 写入固定分块的
 *                   私有缓冲, 无数据竞争。
 *   阶段2 (串行):   失败统计/装配/trial 写回。固定分块保证 triplet 与
 *                   F_int 累加顺序和串行版本逐位一致 (可复现)。
 *
 * @param accepted 已接受状态 (单元历史与接触历史的权威来源)
 * @param trial    当前试算状态; write_trial 时写回单元候选历史。
 *                 null 表示该路径没有试算对象 (只读装配)。
 * @param u_n      增量起点总位移 (收敛值)
 * @param u_trial  当前试位移
 * @param need_tangent 是否计算并组装切线刚度
 * @param write_trial  是否记录单元 trial 状态 (收敛判定阶段为 true)
 * @param geometry_stress 几何切线的应力来源请求 (element::GeometryStressSource);
 *                        由分析流程按增量内线性求解计数决定。装配层只把它
 *                        传给准备阶段声明支持该选择的内核
 *                        (ElementBinding::geometry_stress_source_supported),
 *                        其余内核沿用自身的切线规则。
 *
 * @note 接触/罚 tie 贡献仅在 K_global != nullptr && need_tangent 时装配
 *       (沿用 runner 拆分前的分支语义); 无切线时本函数不是完整的
 *       "仅内力评估接口"。
 */
AssembleResult assemble_nonlinear(
    entt::registry& registry,
    const state::AcceptedState& accepted,
    state::AcceptedState* trial,
    const Eigen::VectorXd& u_n,
    const Eigen::VectorXd& u_trial,
    bool need_tangent,
    bool write_trial,
    Eigen::VectorXd& F_int,
    AssemblySystem::SparseMatrix* K_global,
    element::GeometryStressSource geometry_stress =
        element::GeometryStressSource::TrialStress
);

}  // namespace nonlinearstatic
