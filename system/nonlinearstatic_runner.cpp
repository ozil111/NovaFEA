// nonlinearstatic_runner.cpp
// Nonlinear static (NLGEOM) solver driver
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * 求解流程（对应 Abaqus/Standard *STATIC, NLGEOM=YES 的最小实现）:
 *   1. 载荷增量: 已接受时间按 fixed_time_step 前进, 末端截断到 endtime
 *   2. 每增量内 Newton-Raphson: R = F_ext(t, u_trial) - F_int(u_trial),
 *      K_t 每迭代重组装; 表面压力为跟随载荷, F_ext 每迭代按试位移构形重算
 *   3. 收敛判据: 残差力相对量 + 位移增量相对量双判据
 *   4. cutback: 单元几何翻转(单元 detJ 失效) 或迭代不收敛时步长 x0.25 重试
 *      (对应 UEL pnewdt=0.25 语义); 步长低于下限 1e-5 则报错终止。
 *      丢弃整个试算对象, 下一次尝试从同一已接受状态重建 (docs/state.md)
 *   5. 涨步 (自动增量): 连续两个已接受增量各用不超过 I_G 次平衡迭代收敛时,
 *      下一增量的候选步长 x1.5 (Abaqus 默认 I_G=4, D_D=1.5), 并受最大增量约束;
 *      条件持续满足时每个增量都涨, 无需重新等待两个增量。DIRECT 不涨步
 *   6. 增量收敛后一次性提交 (位移、时间、增量、单元与接触历史),
 *      对应 UEL NEED_STATE_UPDATE
 *
 * 边界条件缩放: 指定位移 (SPC) 按 Abaqus 默认 RAMP 幅值随 lambda=t/endtime
 * 线性缩放 (jsonc 的 boundary 无幅值关联, 统一线性 ramp); 节点力沿用
 * LoadSystem 曲线求值。
 */

#include "nonlinearstatic_runner.h"

#include <spdlog/spdlog.h>
#include "DataContext.h"
#include "assemble/AssemblySystem.h"
#include "components/mesh_components.h"
#include "components/analysis_component.h"
#include "components/load_components.h"
#include "components/material_components.h"
#include "components/element_state_components.h"
#include "components/contact_components.h"
#include "dof/DofNumberingSystem.h"
#include "material/dmatMain.h"
#include "contact/ContactPreprocessor.h"
#include "contact/ContactState.h"
#include "contact/ContactSystem.h"
#include "contact/ImplicitMortarContact.h"
#include "contact/ImplicitContact.h"
#include "contact/TieMortar.h"
#include "contact/TieGapRuntime.h"
#include "mesh/TopologySystems.h"
#include "prepare/PrepareAnalysis.h"
#include "nonlinearstatic/NonlinearAssembly.h"
#include "nonlinearstatic/NonlinearStaticOutput.h"
#include "nonlinearstatic/NonlinearStaticConstraints.h"
#include "nonlinearstatic/NonlinearNewton.h"
#include "state/StateManager.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

// ---- 求解控制参数 ----
// ALM 外层增广循环上限 (augmented_lagrange 接触; 线性问题通常 1-2 次收敛)
constexpr int kMaxAlmOuter = 30;
constexpr double kCutbackFactor = 0.25;       // 对应 UEL pnewdt = 0.25
// 自动增量的涨步控制 (Abaqus *CONTROLS, PARAMETERS=TIME INCREMENTATION):
// 连续两个已接受增量各用不超过 kIncreaseIterations 次平衡迭代收敛时,
// 下一增量的候选步长乘以 kIncreaseFactor (默认 I_G=4, D_D=1.5)。
constexpr int kIncreaseIterations = 4;
constexpr double kIncreaseFactor = 1.5;
// Newton 迭代上限与收敛容差在 nonlinearstatic/NonlinearNewton.h/.cpp

}  // namespace

analysis::Outcome run_nonlinearstatic_solver(DataContext& data_context) {
    spdlog::info("Starting nonlinear static (NLGEOM) solver...");
    auto& registry = data_context.registry;

    // 1) 材料 D 矩阵 (输出与诊断依赖; LG 单元直接读 LinearElasticParams)
    {
        auto material_view = registry.view<Component::MaterialModel>();
        for (auto material_entity : material_view) {
            dmat_main(registry, material_entity);
        }
    }

    // 2) 已准备的离散问题: 自由度映射、接触/Tie 集合、SPC 与约束行都在其中。
    const prepare::SolvePlan* plan = prepare::plan(registry);
    if (plan == nullptr) {
        spdlog::error("NonlinearStatic: no prepared discrete problem.");
        return analysis::Outcome::failure(
            "NonlinearStatic: no prepared discrete problem; call prepare() first.");
    }
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("NonlinearStatic: prepared problem has no DOF map.");
        return analysis::Outcome::failure(
            "NonlinearStatic: prepared problem has no DOF map.");
    }
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        TopologySystems::extract_topology(registry);
    }

    // 2.5) 接触/绑定: 准备阶段已按固定顺序物化 (Tie ADJUST 先于所有按参考
    //      几何冻结的绑定), 本 runner 只消费。
    bool has_mortar_tie = false;
    {
        auto tie_view = registry.view<Component::ContactTie>();
        for (auto e : tie_view) {
            const auto& tie = registry.get<Component::ContactTie>(e);
            // Node-to-surface elimination is rejected at preparation for this
            // analysis, so only the surface-to-surface rows can appear here.
            if (tie.method == Component::TieMethod::Elimination &&
                tie.type == Component::TieType::SurfaceToSurface) {
                has_mortar_tie = true;
                break;
            }
        }
    }
    const bool has_mortar_contact =
        registry.ctx().contains<MortarSurfaceCollection>() &&
        !registry.ctx().get<MortarSurfaceCollection>().contacts.empty();
    const bool has_alm_mortar = [ &registry ]() {
        if (!registry.ctx().contains<MortarSurfaceCollection>()) return false;
        for (const auto& msd : registry.ctx().get<MortarSurfaceCollection>().contacts) {
            if (msd.augmented_lagrange) return true;
        }
        return false;
    }();
    const bool has_general_contact =
        registry.ctx().contains<ContactSurfaceCollection>() &&
        !registry.ctx().get<ContactSurfaceCollection>().contacts.empty();
    // ALM 法向行为: 任一接触定义启用 augmented_lagrange 时, 收敛的 Newton
    // 解上做乘子更新并重解 (外层增广循环), 直到约束修正量低于容差。
    const bool has_alm_contact = [ &registry ]() {
        if (!registry.ctx().contains<ContactSurfaceCollection>()) return false;
        const auto& contacts = registry.ctx().get<ContactSurfaceCollection>().contacts;
        for (const auto& csd : contacts) {
            if (csd.augmented_lagrange) return true;
        }
        return false;
    }();
    if (has_general_contact || has_mortar_contact) {
        if (!registry.ctx().contains<ContactHistory>()) {
            registry.ctx().emplace<ContactHistory>();
        }
        // 接触力诊断需要节点上的 ContactForce 分量作为暂存, 预分配。
        // 求解历史 (锚点/牵引/滑移/ALM 乘子) 不在这里: 它们属于状态层
        // (docs/state.md), 试算副本随 discard_trial() 整体丢弃。
        auto node_view = registry.view<Component::Position>();
        for (auto node_entity : node_view) {
            if (!registry.all_of<Component::ContactForce>(node_entity)) {
                registry.emplace<Component::ContactForce>(node_entity, 0.0, 0.0, 0.0);
            }
        }
    }

    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;
    if (ndof <= 0) {
        spdlog::warn("NonlinearStatic: Zero DOFs. Nothing to solve.");
        return analysis::Outcome::success();
    }

    // 2.9) 状态层: 本次分析唯一的已接受状态与试算副本 (docs/state.md)。
    //      位移、时间、增量、单元历史、接触历史、ALM 乘子与增量控制器历史
    //      都由它持有; runner 不再用局部变量承载接受量。
    state::StateManager& solver_state = state::StateManager::register_in(registry);
    solver_state.reset();
    solver_state.bind(
        ndof,
        has_general_contact
            ? registry.ctx().get<ContactSurfaceCollection>().contacts.size() : 0,
        has_mortar_contact
            ? registry.ctx().get<MortarSurfaceCollection>().contacts.size() : 0);

    // 3) 分析控制: 全部来自准备阶段 (prepare::NonlinearStaticControl)。
    //    runner 不再遍历模型自行解释声明, 也不再在此处校验或归一化参数。
    if (!plan->nonlinear_static_bound) {
        spdlog::error("NonlinearStatic: the prepared plan carries no nonlinear "
                      "static analysis control.");
        return analysis::Outcome::failure(
            "NonlinearStatic: the prepared plan carries no nonlinear static "
            "analysis control; re-run preparation for this analysis.");
    }
    const prepare::NonlinearStaticControl& control = plan->nonlinear_static;
    const double endtime = control.increment.endtime;
    const double dt_min = control.increment.min_dt;
    const double dt_max = control.increment.max_dt;
    const bool direct_mode = control.increment.direct;
    const std::vector<double>& output_intervals = control.output_times.intervals;

    nonlinearstatic::ConvergenceCriteria criteria;
    const bool has_criteria = control.convergence.declared;
    if (has_criteria) {
        criteria.residual_ratio = control.convergence.residual_ratio;
        criteria.correction_ratio = control.convergence.correction_ratio;
        criteria.initial_avg_flux = control.convergence.initial_avg_flux;
        criteria.user_avg_flux = control.convergence.user_avg_flux;
        criteria.flux_epsilon = control.convergence.flux_epsilon;
        criteria.zero_flux_residual = control.convergence.zero_flux_residual;
        criteria.zero_flux_correction = control.convergence.zero_flux_correction;
        criteria.linear_residual_ratio = control.convergence.linear_residual_ratio;
        spdlog::info("NonlinearStatic: Abaqus convergence criteria "
                     "(residual ratio {}, correction ratio {}, "
                     "linear increment residual ratio {}).",
                     criteria.residual_ratio, criteria.correction_ratio,
                     criteria.linear_residual_ratio);
    }
    nonlinearstatic::PredictorControl predictor;
    predictor.extrapolate = control.extrapolation.enabled;
    predictor.min_increment_ratio = control.extrapolation.min_increment_ratio;
    if (direct_mode) {
        spdlog::info("NonlinearStatic: DIRECT fixed incrementation "
                     "(no automatic cutback).");
    }

    // 控制器初值属于已接受状态: 首个候选步长由准备阶段确定, 之后由
    // accept_trial() 推进 (docs/state.md)。
    {
        state::AcceptedState initial = solver_state.accepted();
        initial.nonlinear.next_dt = control.increment.initial_dt;
        solver_state.seed(std::move(initial));
    }

    // 4) 约束: 准备阶段的 SPC 绑定。
    const nonlinearstatic::ConstraintInfo& cons = plan->spc_binding;
    const std::vector<int>& old_to_free = cons.old_to_free;
    const std::vector<int>& free_to_old = cons.free_to_old;
    const int nfree = cons.nfree;

    // 4.2) Dual mortar tie elimination transform: the constraint rows are
    //      linear in the TOTAL displacement with weights frozen in the
    //      reference configuration (Puso 2004), so every Newton iteration
    //      operates on the same constant transform:
    //        rhs = T^T R, K' = T^T K T, du = T dq
    //      with the retained unknowns being the non-slave free dofs.
    //      Ties with a retained normal gap (ADJUST=NO) additionally get the
    //      nonlinear deformed-normal gap rows: the constraint becomes
    //      u_s = W u_m + h(u_m) with the gap vector following the deformed
    //      master surface normal, enforced/linearized per Newton iteration.
    tiemortar::TieEliminationTransform tie_transform;
    tiegap::Data tie_gap_data;
    if (has_mortar_tie) {
        // 固定行与保留间隙行由准备阶段绑定 (Puso 2004; ADJUST=NO 的间隙行
        // 随变形主面法向转动, 每轮迭代重投影)。
        const std::vector<tiemortar::TieRow>& tie_rows = plan->tie_mortar_rows;
        std::vector<int> prescribed_dofs;
        prescribed_dofs.reserve(static_cast<size_t>(ndof));
        for (int i = 0; i < ndof; ++i) {
            if (cons.is_constrained[static_cast<size_t>(i)]) {
                prescribed_dofs.push_back(i);
            }
        }
        if (!tie_transform.init(ndof, tie_rows, prescribed_dofs)) {
            spdlog::error("NonlinearStatic: mortar tie rows invalid "
                          "(cyclic tie chain, duplicate slave or "
                          "out-of-range dof).");
            return analysis::Outcome::failure(
                "NonlinearStatic: mortar tie rows invalid (cyclic tie chain, "
                "duplicate slave or out-of-range dof).");
        }
        spdlog::info("NonlinearStatic: {} mortar tie constraint row(s); "
                     "{} retained dof(s) after elimination.",
                     tie_rows.size(), tie_transform.nretained());
        tie_gap_data = plan->tie_gap;
        if (!tie_gap_data.empty()) {
            spdlog::info("NonlinearStatic: {} retained-gap tie row(s) use the "
                         "nonlinear deformed-normal constraint.",
                         tie_gap_data.rows.size());
            // 已展开的 fixed 行只写 terminal master; 间隙行则在每轮迭代后
            // 用 h(u_m) 覆盖 gap 从节点, 且只重投影 gap 行。若某约束行以某个
            // gap 从节点为 master, 该行在非线性投影后仍是旧值 (残差为
            // O(|u|^2) 的间隙旋转项), fixed 约束无法精确满足。此处拒绝,
            // 而不是接受一个不满足约束的求解。
            std::vector<char> is_gap_slave(static_cast<size_t>(ndof), 0);
            for (const auto& row : tie_gap_data.rows) {
                for (int c = 0; c < 3; ++c) {
                    const int s = row.slave_dofs[static_cast<size_t>(c)];
                    if (s >= 0 && s < ndof &&
                        !cons.is_constrained[static_cast<size_t>(s)]) {
                        is_gap_slave[static_cast<size_t>(s)] = 1;
                    }
                }
            }
            const auto depends_on_gap_slave = [&](int dof) {
                return dof >= 0 && dof < ndof &&
                       is_gap_slave[static_cast<size_t>(dof)] != 0;
            };
            bool nonlinear_chain = false;
            for (const auto& r : tie_rows) {
                if (r.slave < 0 || r.slave >= ndof ||
                    cons.is_constrained[static_cast<size_t>(r.slave)]) {
                    continue;  // SPC-dropped by tie_transform.init
                }
                for (const auto& master : r.masters) {
                    if (depends_on_gap_slave(master.first)) {
                        nonlinear_chain = true;
                        break;
                    }
                }
                if (nonlinear_chain) break;
            }
            // 间隙样本的主面节点也可能以 gap 从节点为 master (非线性行
            // 直接读取该节点位移), 同样需要按依赖顺序投影。
            for (const auto& row : tie_gap_data.rows) {
                if (nonlinear_chain) break;
                for (const auto& entry : row.node_dofs) {
                    for (int c = 0; c < 3; ++c) {
                        if (depends_on_gap_slave(
                                entry.second[static_cast<size_t>(c)])) {
                            nonlinear_chain = true;
                            break;
                        }
                    }
                    if (nonlinear_chain) break;
                }
            }
            if (nonlinear_chain) {
                spdlog::error(
                    "NonlinearStatic: a tie row depends on the slave of a "
                    "retained-gap (ADJUST=NO) tie; the nonlinear gap "
                    "enforcement is not dependency-ordered and would leave the "
                    "upstream fixed tie violated. Use ADJUST=YES on the gap tie "
                    "or remove the chain.");
                return analysis::Outcome::failure(
                    "NonlinearStatic: a tie row depends on the slave of a retained-gap "
                    "(ADJUST=NO) tie; the nonlinear gap enforcement is not "
                    "dependency-ordered and would leave the upstream fixed tie violated.");
            }
        }
    }

    // 端点完成判定: t 距 endtime 的剩余量低于相对容差 1e-9 视为完成。
    // 旧的绝对容差 1e-14 小于多次增量浮点累加的残差 (lg09_mesh50 实测
    // 2.6e-14): 已走完载荷路径的分析会被误判为"步长低于下限"失败;
    // 1e-9 相对量级远小于 dt_min (默认 1e-5) 的可行步长, 不会吞掉真实增量。
    const double time_done_tol = 1.0e-9 * std::abs(endtime);

    // 4.5) 帧输出设置 (与显式求解器一致: CLI 输出时写 .vtu 序列 + .pvd 集合,
    //      否则写 result/ 下的 legacy .vtk 帧序列)
    nonlinearstatic::NonlinearStaticOutput output(
        data_context, registry, dof_map, ndof, endtime);
    // 用户声明的精确输出时刻: 求解器按它截断增量, 输出模块必须实际写出该帧。
    output.request_exact_output_times(output_intervals, time_done_tol);
    // 输出失败: 物理计算可能已完成, 但用户请求的结果文件没有完整生成; 必须让
    // 调用方知道, 且不得把失败帧留在结果索引里 (docs/design.md P5)。
    const auto output_failure = [](const char* what) {
        return analysis::Outcome::failure(
            std::string("NonlinearStatic: result output failed: ") + what);
    };
    if (!output.begin_frame_series()) {
        return output_failure("the initial result frame could not be written");
    }

    // 5) 载荷增量 + Newton 循环
    //    已接受状态由状态层持有: 增量起点、时间、增量号与增量控制器历史都从
    //    accepted() 读, 不再用 runner 局部变量作为权威来源。
    int alm_outer = 0;  // 当前增量尝试内的 ALM 外层增广次数

    // 下一个精确输出时刻: 各请求间隔的整数倍中严格大于当前时间的最小值。
    // 已到达的时刻 (差值低于 time_done_tol) 视为已写出, 取其后的时刻, 避免
    // 浮点累加残差产生零长度增量。
    const auto next_output_time = [&](double t) {
        double next = std::numeric_limits<double>::infinity();
        for (double interval : output_intervals) {
            const double k = std::floor((t + time_done_tol) / interval) + 1.0;
            next = std::min(next, k * interval);
        }
        return next;
    };
    while (solver_state.accepted().time < endtime - time_done_tol) {
        const double t = solver_state.accepted().time;
        if (solver_state.accepted().increment == std::numeric_limits<int>::max()) {
            return analysis::Outcome::failure("NonlinearStatic: increment limit reached.");
        }
        const int increment = solver_state.accepted().increment + 1;
        const double dt_candidate = solver_state.accepted().nonlinear.next_dt;
        double dt_try = std::min(dt_candidate, endtime - t);
        bool increment_done = false;
        // 本增量起点位移: 提交后成为下一增量的外推历史 (写入试算状态)
        const Eigen::VectorXd u_increment_start = solver_state.accepted().u;

        // 每个增量从同一已接受状态开始。trial 引用绑定到状态层的试算对象,
        // discard/begin 只替换其内容, 引用保持有效。
        solver_state.discard_trial();
        state::AcceptedState& trial = solver_state.begin_trial();

        while (!increment_done) {
            if (dt_try < dt_min) {
                spdlog::error("NonlinearStatic: time step {} below minimum {} in increment {}. Aborting.",
                              dt_try, dt_min, increment);
                // 终止出口不得留下活动试算 (docs/state.md 第 3 节)。
                solver_state.discard_trial();
                return analysis::Outcome::failure(
                    "NonlinearStatic: time step fell below the minimum before the "
                    "analysis reached its end time.");
            }
            // 精确输出时刻: 本次尝试的步长不得越过下一个输出时刻 。
            // 截断只作用于本次尝试, 不改写控制器候选步长 dt_try; 命中输出时刻
            // 的步长允许低于最小增量。
            double dt_step = dt_try;
            double t_new = std::min(t + dt_try, endtime);
            bool limited_by_output = false;
            if (!output_intervals.empty()) {
                const double t_output = std::min(next_output_time(t), endtime);
                if (t_output < t_new - time_done_tol) {
                    t_new = t_output;
                    dt_step = t_new - t;
                    limited_by_output = true;
                    spdlog::info("  Time increment reduced to {} to meet next output time point {}",
                                 dt_step, t_new);
                }
            }
            if (!std::isfinite(t_new) || t_new <= t) {
                solver_state.discard_trial();
                return analysis::Outcome::failure("NonlinearStatic: time cannot advance.");
            }
            if (limited_by_output && dt_step < dt_min) {
                spdlog::warn("NonlinearStatic: increment {} uses time step {} below minimum {} "
                             "to meet the next output time point; Abaqus/Standard allows this "
                             "in the increment directly before an exact output time point.",
                             increment, dt_step, dt_min);
            }
            spdlog::info("Increment {}: t = {} (dt = {})", increment, t_new, t_new - t);

            // Newton-Raphson 单次尝试 (试位移构造、迭代、收敛判定与
            // cutback/fatal 判定; 接受与提交仍由本 runner 负责)
            predictor.dt_current = t_new - t;
            auto attempt = nonlinearstatic::run_newton_attempt(
                registry, cons, solver_state.accepted(), trial,
                has_mortar_tie ? &tie_transform : nullptr,
                has_mortar_tie ? &tie_gap_data : nullptr,
                has_general_contact, has_mortar_contact,
                solver_state.accepted().u, t_new, endtime,
                has_criteria ? &criteria : nullptr, &predictor,
                control.unsymm.use_full_pressure_tangent);
            if (attempt.status == nonlinearstatic::NewtonStatus::kFatal) {
                solver_state.discard_trial();
                return analysis::Outcome::failure(
                    "NonlinearStatic: Newton attempt reported a fatal failure.");
            }
            if (attempt.status == nonlinearstatic::NewtonStatus::kCutback) {
                if (direct_mode) {
                    spdlog::error("NonlinearStatic: DIRECT mode: increment {} requires a "
                                  "cutback (element geometry / linear solve failure); "
                                  "analysis terminated.", increment);
                    solver_state.discard_trial();
                    return analysis::Outcome::failure(
                        "NonlinearStatic: DIRECT mode requires a cutback (element "
                        "geometry / linear solve failure).");
                }
                // 丢弃整个试算: 候选位移、候选单元历史与暂存 ALM 乘子一起消失,
                // 下一次尝试从同一已接受状态重建 (docs/state.md)。
                solver_state.discard_trial();
                solver_state.begin_trial();
                // 从本次实际尝试的步长折减 (可能已被输出时刻截断)。
                dt_try = dt_step * kCutbackFactor;
                alm_outer = 0;  // 新的步长尝试重新计外层
                continue;
            }
            if (attempt.status == nonlinearstatic::NewtonStatus::kNotConverged) {
                if (direct_mode) {
                    spdlog::error("NonlinearStatic: DIRECT mode: increment {} did not converge "
                                  "in {} iterations; analysis terminated.",
                                  increment, nonlinearstatic::kMaxNewtonIterations);
                    solver_state.discard_trial();
                    return analysis::Outcome::failure(
                        "NonlinearStatic: DIRECT mode increment did not converge.");
                }
                spdlog::warn("NonlinearStatic: increment {} did not converge in {} iterations, cutting back.",
                             increment, nonlinearstatic::kMaxNewtonIterations);
                solver_state.discard_trial();
                solver_state.begin_trial();
                // 从本次实际尝试的步长折减 (可能已被输出时刻截断)。
                dt_try = dt_step * kCutbackFactor;
                alm_outer = 0;
                continue;
            }

            trial.u = std::move(attempt.u_trial);
            const Eigen::VectorXd& u_trial = trial.u;
            const Eigen::VectorXd& F_ext = attempt.F_ext;
            const int iter = attempt.iterations;
            // ---- ALM 外层增广检查 (augmented_lagrange 法向行为) ----
            // 在收敛的试算状态上评估乘子修正量 k*|g_n|: 超过容差时乘子已在
            // 试算对象中更新, 不提交本增量, 以更新后的乘子重跑同一增量
            // 的 Newton。同一目标内不丢弃试算, 暂存乘子继续有效 (P5)。
            // 容差内的修正随候选一起提交; 外层次数用尽仍超差则拒绝本次尝试。
            if (has_alm_contact || has_alm_mortar) {
                const auto reject_evaluation = [&solver_state]() {
                    solver_state.discard_trial();
                    return analysis::Outcome::failure(
                        "NonlinearStatic: ALM multiplier correction evaluation failed.");
                };
                double corr = 0.0;
                if (has_alm_contact) {
                    const auto value = ImplicitContact::alm_augment_if_needed(
                        registry, trial.contact, u_trial);
                    if (!value || !std::isfinite(*value)) return reject_evaluation();
                    corr = *value;
                }
                if (has_alm_mortar) {
                    const auto value = ImplicitMortarContact::alm_augment_mortar(
                        registry, trial.mortar, u_trial);
                    if (!value || !std::isfinite(*value)) return reject_evaluation();
                    corr = std::max(corr, *value);
                }
                const double alm_force_scale = F_ext.cwiseAbs().maxCoeff();
                const double alm_tol = 1.0e-6 * alm_force_scale + 1.0e-9;
                if (!std::isfinite(alm_tol)) return reject_evaluation();
                if (corr > alm_tol) {
                    if (alm_outer + 1 < kMaxAlmOuter) {
                        ++alm_outer;
                        spdlog::info("  ALM outer {}: multiplier correction {:.3e} > tol {:.3e}; re-solving.",
                                     alm_outer, corr, alm_tol);
                        continue;  // 不提交: 同一增量以更新后的乘子重解
                    }
                    // 外层次数用尽仍超差: 拒绝本次尝试 (docs/state.md 第 3 节)。
                    // 候选连同暂存乘子整体丢弃; 自动模式按实际尝试步长缩步后
                    // 从同一已接受状态重建候选, DIRECT 模式终止。
                    spdlog::error("  ALM did not converge within {} outer iterations "
                                  "(correction {:.3e} > tol {:.3e}); rejecting the increment.",
                                  kMaxAlmOuter, corr, alm_tol);
                    solver_state.discard_trial();
                    if (direct_mode) {
                        return analysis::Outcome::failure(
                            "NonlinearStatic: ALM multiplier correction did not converge "
                            "within the outer iteration limit (DIRECT mode).");
                    }
                    solver_state.begin_trial();
                    dt_try = dt_step * kCutbackFactor;
                    alm_outer = 0;
                    continue;
                }
            }
            alm_outer = 0;

            // 接触历史提交: 写入试算对象, 失败则整个增量不被接受。
            // Newton 试算本身不写任何历史 (P5)。
            if (!ImplicitContact::commit_contact_state(registry, trial.contact, u_trial)) {
                spdlog::error("NonlinearStatic: contact history commit failed in "
                              "increment {}; increment rejected.", increment);
                solver_state.discard_trial();
                return analysis::Outcome::failure(
                    "NonlinearStatic: contact history commit failed.");
            }
            if (!ImplicitMortarContact::commit_mortar_state(registry, trial.mortar, u_trial)) {
                spdlog::error("NonlinearStatic: mortar history commit failed in "
                              "increment {}; increment rejected.", increment);
                solver_state.discard_trial();
                return analysis::Outcome::failure(
                    "NonlinearStatic: mortar contact history commit failed.");
            }

            // 提交边界: 位移、时间、增量、全部历史与增量控制器历史在同一逻辑
            // 边界生效。控制器候选值先写入试算对象, 接受时随状态一起生效;
            // 被拒绝的试算不会留下任何控制器历史 (docs/state.md)。
            trial.time = t_new;
            trial.increment = increment;
            state::NonlinearIncrementState& next_control = trial.nonlinear;
            // 下一增量沿用当前(可能折减后的)候选步长; 输出时刻截断不改写它
            next_control.next_dt = dt_try;
            // 时间平均力的增量统计 (收敛迭代上的 q_bar)
            if (has_criteria) {
                nonlinearstatic::accumulate_average_flux(
                    criteria, attempt.average_flux, next_control.flux_sum,
                    next_control.flux_count);
            }
            // 下一增量外推所需的上一增量起点位移与步长
            next_control.previous_u = u_increment_start;
            next_control.previous_dt = t_new - t;
            next_control.has_previous_increment = true;
            // 自动增量涨步: 连续两个已接受增量各用不超过 I_G 次平衡迭代收敛时,
            // 下一增量的候选步长乘以 D_D, 并受最大增量约束。条件持续满足时
            // 每个增量都涨 (计数器不清零)。DIRECT 固定增量, 不涨步。
            if (iter <= kIncreaseIterations) {
                ++next_control.consecutive_fast_increments;
            } else {
                next_control.consecutive_fast_increments = 0;
            }
            if (!direct_mode && next_control.consecutive_fast_increments >= 2) {
                const double dt_grown =
                    std::min(next_control.next_dt * kIncreaseFactor, dt_max);
                if (dt_grown > next_control.next_dt) {
                    spdlog::info("  Time increment may now increase to {}", dt_grown);
                    next_control.next_dt = dt_grown;
                }
            }
            const state::CommitResult committed = solver_state.accept_trial();
            if (!committed.ok) {
                spdlog::error("NonlinearStatic: state commit failed: {}",
                              committed.error);
                solver_state.discard_trial();
                return analysis::Outcome::failure(
                    "NonlinearStatic: state commit failed: " + committed.error);
            }
            increment_done = true;
            spdlog::info("Increment {} converged in {} iteration(s).", increment, iter);

            // 以下读取已接受状态: 诊断与输出只描述已生效的增量。
            const state::AcceptedState& accepted_now = solver_state.accepted();

            // 收敛增量的接触诊断 (供 <prefix>_contact.csv / contact_physics 检查)
            if (has_general_contact || has_mortar_contact) {
                ContactDiagnostics diag;
                bool diag_ok = true;
                if (has_general_contact) {
                    diag_ok = ImplicitContact::evaluate_contact_diagnostics(
                        registry, accepted_now.contact, accepted_now.u, diag);
                }
                if (diag_ok && has_mortar_contact) {
                    const int surface_offset =
                        static_cast<int>(diag.surface_force.size()) / 3;
                    diag_ok = ImplicitMortarContact::evaluate_mortar_diagnostics(
                        registry, accepted_now.mortar, accepted_now.u,
                        surface_offset, diag);
                }
                if (diag_ok) {
                    auto& history = registry.ctx().get<ContactHistory>();
                    ContactHistoryRow row;
                    row.time = accepted_now.time;
                    row.active_pairs = diag.active_pairs;
                    row.max_penetration = diag.max_penetration;
                    row.surface_force = diag.surface_force;
                    history.rows.push_back(std::move(row));
                    spdlog::info("  Contact: {} active pair(s), max penetration {:.3e}",
                                 diag.active_pairs, diag.max_penetration);
                }
            }

            // 帧输出: 收敛增量到达输出时刻时保存一帧 (与显式求解器一致)
            if (!output.output_frame_if_due(accepted_now.time, accepted_now.u)) {
                return output_failure("a result frame could not be written");
            }
        }
    }

    // 兜底: endtime 未落在输出网格上时补一帧最终状态
    if (!output.write_final_frame_if_needed(solver_state.accepted().time,
                                            solver_state.accepted().u)) {
        return output_failure("the final result frame could not be written");
    }

    // PVD 时间序列集合 (有 CLI 输出时), 与显式求解器一致
    if (!output.write_pvd()) {
        return output_failure("the PVD time series collection could not be written");
    }

    // 6) 接触诊断 CSV (命令行指定 --output-csv 且存在接触时)
    if (!output.write_contact_csv(has_general_contact || has_mortar_contact)) {
        return output_failure("the contact diagnostics CSV could not be written");
    }

    // 7) 位移写回 Component::Displacement (供 main 后续输出; Position 保持参考构形)
    output.write_final_displacements(solver_state.accepted().u);

    spdlog::info("Nonlinear static solver completed.");
    return analysis::Outcome::success();
}
