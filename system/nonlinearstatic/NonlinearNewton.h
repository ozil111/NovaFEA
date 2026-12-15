// NonlinearNewton.h
// Nonlinear static (NLGEOM) single Newton attempt
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#pragma once

#include <Eigen/Dense>
#include <entt/entt.hpp>

#include <vector>

#include "NonlinearStaticConstraints.h"

namespace tiemortar {
struct TieEliminationTransform;  // mortar tie 消元变换 (contact/TieMortar.h)
struct TieRow;
}

namespace tiegap {
struct Data;  // 非线性保留间隙行 (contact/TieGapRuntime.h)
}

namespace state {
struct AcceptedState;  // 状态层 (state/StateManager.h)
}

namespace nonlinearstatic {

// Newton 迭代上限 (增量不收敛的日志在 runner 中引用同一常量)
constexpr int kMaxNewtonIterations = 30;

enum class NewtonStatus {
    kConverged,     // 收敛 (已提交候选 trial 历史与试位移一致, 见 assemble_nonlinear)
    kCutback,       // 几何翻转或线性求解失败: 步长折减重试 (日志在模块内)
    kNotConverged,  // 达到迭代上限: runner 记录日志后折减步长
    kFatal          // 装配失败 (材料/连接等): 直接终止求解
};

/**
 * @brief Abaqus/Standard 公开收敛判据参数与控制器输入
 * @details 由 runner 从模型组件 (Component::ConvergenceControl) 填充, 并持有
 *          无法由模型或离散问题重建的增量间历史 (已完成增量的空间平均力)。
 *          传入该结构时, 平衡检查按 Abaqus 语义在**应用本次修正之后**的试算
 *          构形上取值:
 *            - r_max   : 自由自由度上最大节点残差;
 *            - c_max   : 本次迭代的最大位移修正;
 *            - du_max  : 本增量节点变量最大变化 |u_trial - u_n|;
 *            - q_bar   : 空间平均力 (单元节点力分量与外力分量的绝对值平均);
 *            - q_tilde : 时间平均力 (已完成增量与本次迭代 q_bar 的平均)。
 *          判据: r_max <= residual_ratio * q_tilde, 且
 *          c_max <= correction_ratio * du_max 或估计修正
 *          c_est = (r_i / min(r_{i-1}, r_{i-2})) * c_max <= correction_ratio * du_max。
 *          另有线性增量判据: r_max <= linear_residual_ratio * q_tilde 时本增量
 *          响应视为线性, 不再检查位移修正即接受 (与 residual_ratio 相互独立)。
 */
struct ConvergenceCriteria {
    double residual_ratio = 5.0e-3;
    double correction_ratio = 1.0e-2;
    double initial_avg_flux = 1.0e-2;
    double user_avg_flux = 0.0;
    double flux_epsilon = 1.0e-5;
    double zero_flux_residual = 1.0e-5;
    double zero_flux_correction = 1.0e-3;
    double linear_residual_ratio = 1.0e-8;
    /// 已完成增量各自最后一次迭代的空间平均力 (只读; 由 runner 维护)
    std::vector<double> avg_flux_history;
};

/**
 * @brief 增量初值外推输入 (*STEP, EXTRAPOLATION=LINEAR 默认 100% 线性外推)
 * @details u_prev 为上一已接受增量的起点位移; dt_prev 为上一成功增量步长;
 *          dt_current 为本次尝试步长。dt_current <= min_increment_ratio * dt_prev
 *          时放弃外推 (Abaqus D_E 默认 0.1)。u_prev 为空或 dt_prev <= 0 时
 *          (首增量) 不外推, 沿用求解器原有初值构造。
 */
struct PredictorControl {
    const Eigen::VectorXd* u_prev = nullptr;
    double dt_prev = 0.0;
    double dt_current = 0.0;
    bool extrapolate = false;
    double min_increment_ratio = 0.1;
};

struct NewtonAttemptResult {
    NewtonStatus status = NewtonStatus::kFatal;
    Eigen::VectorXd u_trial;  // 试位移 (kConverged: 收敛试算, 未应用最后一次校正)
    Eigen::VectorXd F_ext;    // 收敛试算的外力向量 (ALM 检查取力尺度)
    int iterations = 0;
    /// 收敛迭代上的空间平均力 q_bar (runner 记入时间平均力历史)
    double average_flux = 0.0;
};

/**
 * @brief 执行单次 Newton 尝试 (一个步长尝试内的完整迭代序列)
 * @details 输入已接受位移 u_n、目标时间 t_new、约束与配置; 初值构造:
 *          消元路径 (无 mortar tie 且存在自由 dof) 首轮装配前不把规定分量
 *          覆盖为目标值, 规定与自由分量同样取「上一接受总位移 + 外推增量」
 *          (不外推时即 u_n), 先在该构形上计算刚度与内力; 规定自由度的修正量
 *          (目标总位移 − 上一接受总位移 − 外推增量) 由线性求解施加: 自由方程
 *          右端扣除 K_fc × 规定修正量, 求解后规定与自由修正一起更新到试算
 *          位移, 不重复施加。没有可求解未知量时与 mortar tie 路径保持原有
 *          直接取目标值并 enforce_rows 的行为。
 *          随后迭代至收敛或触发 cutback/fatal。
 *
 *          语义约定 (拆分前行为, 不得改变):
 *          - 收敛以当前 u_trial 的残差为准, 收敛时不应用最后一次校正,
 *            因此 assemble_nonlinear 写入的 trial 历史与接受位移相对应;
 *          - kCutback / kFatal 时试算对象中的候选历史可能残留, 由 runner 调用
 *            discard_trial() 整体丢弃; 已接受状态在任何失败路径上都不变;
 *          - 提交 (trial -> 正式历史、u_n/t 推进) 只由 runner 的接受分支
 *            触发, 本函数不提交任何状态。
 *
 * @param accepted 已接受状态 (单元与接触历史的权威来源, 只读)
 * @param trial    当前试算状态 (候选历史写回目标); 接受/丢弃由 runner 决定
 * @param tie_transform mortar tie 消元变换; null 表示无 mortar tie
 * @param tie_gap 非线性保留间隙行 (NLGEOM + ADJUST=NO 初始间隙); null/空
 *                表示无此约束, mortar tie 保持固定线性消元
 * @param has_general_contact 启用宽松收敛容差与残差滞留接受
 * @param has_mortar_contact 触发非对称 LU 求解 (与跟随压力切线一同)
 * @param criteria Abaqus 公开收敛判据; null 表示沿用求解器原有紧容差判据
 *                 (此时收敛判定仍在应用修正之前, 收敛时不应用最后一次校正)
 * @param predictor 增量初值外推输入; null 表示不外推
 */
NewtonAttemptResult run_newton_attempt(
    entt::registry& registry,
    const ConstraintInfo& cons,
    const state::AcceptedState& accepted,
    state::AcceptedState& trial,
    tiemortar::TieEliminationTransform* tie_transform,
    const tiegap::Data* tie_gap,
    bool has_general_contact,
    bool has_mortar_contact,
    const Eigen::VectorXd& u_n,
    double t_new,
    double endtime,
    const ConvergenceCriteria* criteria = nullptr,
    const PredictorControl* predictor = nullptr);

}  // namespace nonlinearstatic
