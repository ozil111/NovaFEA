// nonlinearstatic_runner.cpp
// Nonlinear static (NLGEOM) solver driver
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * 求解流程（对应 Abaqus/Standard *STATIC, NLGEOM=YES 的最小实现）:
 *   1. 载荷增量: t 按 fixed_time_step 前进, 末端截断到 endtime
 *   2. 每增量内 Newton-Raphson: R = F_ext(t, u_trial) - F_int(u_trial),
 *      K_t 每迭代重组装; 表面压力为跟随载荷, F_ext 每迭代按试位移构形重算
 *   3. 收敛判据: 残差力相对量 + 位移增量相对量双判据
 *   4. cutback: 单元几何翻转(单元 detJ 失效) 或迭代不收敛时步长 x0.25 重试
 *      (对应 UEL pnewdt=0.25 语义); 步长低于下限 1e-5 则报错终止
 *   5. 增量收敛后提交单元历史状态 (C3D8LGTrialState -> C3D8LGState,
 *      对应 UEL NEED_STATE_UPDATE)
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
#include "nonlinearstatic/NonlinearAssembly.h"
#include "nonlinearstatic/NonlinearStaticOutput.h"
#include "nonlinearstatic/NonlinearStaticConstraints.h"
#include "nonlinearstatic/NonlinearNewton.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>
#include <vector>

namespace {

// ---- 求解控制参数 ----
// ALM 外层增广循环上限 (augmented_lagrange 接触; 线性问题通常 1-2 次收敛)
constexpr int kMaxAlmOuter = 30;
constexpr double kMinTimeStep = 1.0e-5;       // 最小增量步长默认值 (未提供 *STATIC 数据行第 3 项时)
constexpr double kCutbackFactor = 0.25;       // 对应 UEL pnewdt = 0.25
// Newton 迭代上限与收敛容差在 nonlinearstatic/NonlinearNewton.h/.cpp

}  // namespace

bool run_nonlinearstatic_solver(DataContext& data_context) {
    spdlog::info("Starting nonlinear static (NLGEOM) solver...");

    auto& registry = data_context.registry;

    // 1) 材料 D 矩阵 (输出与诊断依赖; LG 单元直接读 LinearElasticParams)
    {
        auto material_view = registry.view<Component::MaterialModel>();
        for (auto material_entity : material_view) {
            dmat_main(registry, material_entity);
        }
    }

    // 2) DOF map / topology
    DofNumberingSystem::build_dof_map(registry);
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("NonlinearStatic: Failed to build DofMap.");
        return false;
    }
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        TopologySystems::extract_topology(registry);
    }

    // 2.5) 接触/绑定预处理 (物化派生数据; 无定义时为 no-op)
    if (!ContactPreprocessor::build_tie_pairs(registry)) {
        spdlog::error("NonlinearStatic: tie preprocessing failed.");
        return false;
    }
    // Dual mortar S2S ties (method "mortar"): materialize the fixed
    // constraint rows (Puso 2004). With ADJUST (Eq. 26, alpha=1) the tied
    // slave node coordinates are relocated — a reference-geometry change —
    // so this must run before any geometry-dependent computation below
    // (loads, element stiffness, contact candidate search).
    bool has_mortar_tie = false;
    {
        auto tie_view = registry.view<Component::ContactTie>();
        for (auto e : tie_view) {
            if (registry.get<Component::ContactTie>(e).mortar_elimination) {
                has_mortar_tie = true;
                break;
            }
        }
    }
    if (has_mortar_tie) {
        if (!ContactPreprocessor::build_tie_mortar(registry)) {
            spdlog::error("NonlinearStatic: mortar tie preprocessing failed; "
                          "analysis aborted.");
            return false;
        }
    }
    if (!ContactPreprocessor::build_contact_surfaces(registry)) {
        spdlog::error("NonlinearStatic: contact preprocessing failed.");
        return false;
    }
    if (!ContactPreprocessor::build_mortar_surfaces(registry)) {
        spdlog::error("NonlinearStatic: mortar contact preprocessing failed.");
        return false;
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
    if (has_mortar_contact) {
        if (!registry.ctx().contains<MortarStateCollection>()) {
            auto& mstates = registry.ctx().emplace<MortarStateCollection>();
            mstates.resize_for(
                registry.ctx().get<MortarSurfaceCollection>().contacts.size());
        }
    }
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
        // Per-pair contact history (friction anchor/traction, ALM lambda).
        // Trial evaluations are pure functions of the accepted state; the
        // accepted state is only mutated by commit_contact_state at an
        // accepted increment (P5), so cutbacks need no restore hook.
        if (has_general_contact &&
            !registry.ctx().contains<ContactStateCollection>()) {
            auto& states = registry.ctx().emplace<ContactStateCollection>();
            states.resize_for(
                registry.ctx().get<ContactSurfaceCollection>().contacts.size());
        }
        // 接触力诊断需要节点上的 ContactForce 分量作为暂存, 预分配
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
        return true;
    }

    // 3) 分析时间参数
    double endtime = 1.0;
    double dt_fixed = 0.1;
    double dt_min = kMinTimeStep;   // *STATIC 数据行第 3 项, 默认 1e-5
    double dt_max = endtime;        // *STATIC 数据行第 4 项, 默认为总时长
    bool direct_mode = false;       // *STATIC, DIRECT: 固定增量, 无自动 cutback
    {
        auto analysis_view = registry.view<Component::AnalysisType, Component::EndTime>();
        for (auto e : analysis_view) {
            endtime = registry.get<Component::EndTime>(e).value;
            dt_max = endtime;
            if (registry.all_of<Component::FixedTimeStep>(e)) {
                dt_fixed = registry.get<Component::FixedTimeStep>(e).value;
            }
            if (registry.all_of<Component::MinTimeStep>(e)) {
                dt_min = registry.get<Component::MinTimeStep>(e).value;
            }
            if (registry.all_of<Component::MaxTimeStep>(e)) {
                dt_max = registry.get<Component::MaxTimeStep>(e).value;
            }
            if (registry.all_of<Component::DirectIncrement>(e)) {
                direct_mode = registry.get<Component::DirectIncrement>(e).value;
            }
            break;
        }
    }
    if (direct_mode) {
        spdlog::info("NonlinearStatic: DIRECT fixed incrementation "
                     "(no automatic cutback).");
    }
    if (dt_fixed <= 0.0 || dt_fixed > endtime) {
        dt_fixed = endtime;
    }
    if (dt_max > 0.0) {
        dt_fixed = std::min(dt_fixed, dt_max);
    }

    // 4) 约束
    const nonlinearstatic::ConstraintInfo cons =
        nonlinearstatic::ConstraintInfo::build(registry, ndof);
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
        const std::vector<tiemortar::TieRow> tie_rows =
            ContactPreprocessor::build_tie_mortar_scalar_rows(registry, dof_map);
        std::vector<int> prescribed_dofs;
        prescribed_dofs.reserve(static_cast<size_t>(ndof));
        for (int i = 0; i < ndof; ++i) {
            if (cons.is_constrained[static_cast<size_t>(i)]) {
                prescribed_dofs.push_back(i);
            }
        }
        if (!tie_transform.init(ndof, tie_rows, prescribed_dofs)) {
            spdlog::error("NonlinearStatic: mortar tie rows invalid "
                          "(chained tie or out-of-range dof).");
            return false;
        }
        spdlog::info("NonlinearStatic: {} mortar tie constraint row(s); "
                     "{} retained dof(s) after elimination.",
                     tie_rows.size(), tie_transform.nretained());
        tie_gap_data = tiegap::build(registry, dof_map, prescribed_dofs);
        if (!tie_gap_data.empty()) {
            spdlog::info("NonlinearStatic: {} retained-gap tie row(s) use the "
                         "nonlinear deformed-normal constraint.",
                         tie_gap_data.rows.size());
        }
    }

    // 4.5) 帧输出设置 (与显式求解器一致: CLI 输出时写 .vtu 序列 + .pvd 集合,
    //      否则写 result/ 下的 legacy .vtk 帧序列)
    nonlinearstatic::NonlinearStaticOutput output(
        data_context, registry, dof_map, ndof, endtime);
    output.begin_frame_series();

    // 5) 载荷增量 + Newton 循环
    Eigen::VectorXd u_n = Eigen::VectorXd::Zero(ndof);      // 增量起点总位移
    double t = 0.0;
    double dt = dt_fixed;
    int increment = 0;
    int alm_outer = 0;  // 当前增量尝试内的 ALM 外层增广次数

    // 端点完成判定: t 距 endtime 的剩余量低于相对容差 1e-9 视为完成。
    // 旧的绝对容差 1e-14 小于多次增量浮点累加的残差 (lg09_mesh50 实测
    // 2.6e-14): 已走完载荷路径的分析会被误判为"步长低于下限"失败;
    // 1e-9 相对量级远小于 dt_min (默认 1e-5) 的可行步长, 不会吞掉真实增量。
    const double time_done_tol = 1.0e-9 * std::abs(endtime);
    while (t < endtime - time_done_tol) {
        ++increment;
        double dt_try = std::min(dt, endtime - t);
        bool increment_done = false;

        while (!increment_done) {
            if (dt_try < dt_min) {
                spdlog::error("NonlinearStatic: time step {} below minimum {} in increment {}. Aborting.",
                              dt_try, dt_min, increment);
                return false;
            }
            const double t_new = std::min(t + dt_try, endtime);
            spdlog::info("Increment {}: t = {} (dt = {})", increment, t_new, t_new - t);

            // Newton-Raphson 单次尝试 (试位移构造、迭代、收敛判定与
            // cutback/fatal 判定; 接受与提交仍由本 runner 负责)
            auto attempt = nonlinearstatic::run_newton_attempt(
                registry, cons,
                has_mortar_tie ? &tie_transform : nullptr,
                has_mortar_tie ? &tie_gap_data : nullptr,
                has_general_contact, has_mortar_contact,
                u_n, t_new, endtime);
            if (attempt.status == nonlinearstatic::NewtonStatus::kFatal) {
                return false;
            }
            if (attempt.status == nonlinearstatic::NewtonStatus::kCutback) {
                if (direct_mode) {
                    spdlog::error("NonlinearStatic: DIRECT mode: increment {} requires a "
                                  "cutback (element geometry / linear solve failure); "
                                  "analysis terminated.", increment);
                    return false;
                }
                dt_try *= kCutbackFactor;
                alm_outer = 0;  // 新的步长尝试重新计外层
                continue;
            }
            if (attempt.status == nonlinearstatic::NewtonStatus::kNotConverged) {
                if (direct_mode) {
                    spdlog::error("NonlinearStatic: DIRECT mode: increment {} did not converge "
                                  "in {} iterations; analysis terminated.",
                                  increment, nonlinearstatic::kMaxNewtonIterations);
                    return false;
                }
                spdlog::warn("NonlinearStatic: increment {} did not converge in {} iterations, cutting back.",
                             increment, nonlinearstatic::kMaxNewtonIterations);
                dt_try *= kCutbackFactor;
                alm_outer = 0;
                continue;
            }

            Eigen::VectorXd u_trial = std::move(attempt.u_trial);
            const Eigen::VectorXd& F_ext = attempt.F_ext;
            const int iter = attempt.iterations;
            // ---- ALM 外层增广检查 (augmented_lagrange 法向行为) ----
            // 在收敛的试算状态上评估乘子修正量 k*|g_n|: 超过容差时乘子已在
            // 试算状态中更新 (alm_augment_if_needed), 不提交本增量, 以更新后
            // 的乘子重跑同一增量的 Newton (u_trial 从 u_n 重新出发)。
            if (has_alm_contact || has_alm_mortar) {
                double corr = 0.0;
                if (has_alm_contact) {
                    corr = ImplicitContact::alm_augment_if_needed(registry, u_trial);
                }
                if (has_alm_mortar) {
                    corr = std::max(corr, ImplicitMortarContact::alm_augment_mortar(registry, u_trial));
                }
                const double alm_force_scale = F_ext.cwiseAbs().maxCoeff();
                const double alm_tol = 1.0e-6 * alm_force_scale + 1.0e-9;
                if (corr > alm_tol) {
                    if (alm_outer + 1 < kMaxAlmOuter) {
                        ++alm_outer;
                        spdlog::info("  ALM outer {}: multiplier correction {:.3e} > tol {:.3e}; re-solving.",
                                     alm_outer, corr, alm_tol);
                        continue;  // 不提交: 同一增量以更新后的乘子重解
                    }
                    spdlog::warn("  ALM did not converge within {} outer iterations "
                                 "(correction {:.3e} > tol {:.3e}); accepting state.",
                                 kMaxAlmOuter, corr, alm_tol);
                }
            }
            alm_outer = 0;
            auto trial_view = registry.view<Component::C3D8LGTrialState>();
            for (auto entity : trial_view) {
                const auto& ts = trial_view.get<Component::C3D8LGTrialState>(entity);
                if (ts.valid) {
                    registry.emplace_or_replace<Component::C3D8LGState>(entity, ts.state);
                }
            }
            // 清除 trial 缓存, 避免陈旧状态参与后续判定
            registry.clear<Component::C3D8LGTrialState>();

            // C3D8 全积分内核的逐 IP 状态提交 (同 NEED_STATE_UPDATE 语义)
            auto full_trial_view = registry.view<Component::C3D8FullLGTrialState>();
            for (auto entity : full_trial_view) {
                const auto& ts =
                    full_trial_view.get<Component::C3D8FullLGTrialState>(entity);
                if (ts.valid) {
                    registry.emplace_or_replace<Component::C3D8FullLGState>(entity, ts.state);
                }
            }
            registry.clear<Component::C3D8FullLGTrialState>();

            u_n = u_trial;
            dt = dt_try;  // 下一增量沿用当前(可能折减后的)步长
            t = t_new;
            increment_done = true;
            spdlog::info("Increment {} converged in {} iteration(s).", increment, iter);

            // 接触历史提交 (摩擦锚点/牵引、ALM 乘子): 仅在接受的增量边界
            // 写入接受状态; Newton 试算不写状态, cutback 无需恢复钩子 (P5)。
            ImplicitContact::commit_contact_state(registry, u_n);
            ImplicitMortarContact::commit_mortar_state(registry, u_n);

            // 收敛增量的接触诊断 (供 <prefix>_contact.csv / contact_physics 检查)
            if (has_general_contact || has_mortar_contact) {
                ContactDiagnostics diag;
                bool diag_ok = true;
                if (has_general_contact) {
                    diag_ok = ImplicitContact::evaluate_contact_diagnostics(registry, u_n, diag);
                }
                if (diag_ok && has_mortar_contact) {
                    const int surface_offset =
                        static_cast<int>(diag.surface_force.size()) / 3;
                    diag_ok = ImplicitMortarContact::evaluate_mortar_diagnostics(
                        registry, u_n, surface_offset, diag);
                }
                if (diag_ok) {
                    auto& history = registry.ctx().get<ContactHistory>();
                    ContactHistoryRow row;
                    row.time = t_new;
                    row.active_pairs = diag.active_pairs;
                    row.max_penetration = diag.max_penetration;
                    row.surface_force = diag.surface_force;
                    history.rows.push_back(std::move(row));
                    spdlog::info("  Contact: {} active pair(s), max penetration {:.3e}",
                                 diag.active_pairs, diag.max_penetration);
                }
            }

            // 帧输出: 收敛增量到达输出时刻时保存一帧 (与显式求解器一致)
            output.output_frame_if_due(t, u_n);
        }
    }

    // 兜底: endtime 未落在输出网格上时补一帧最终状态
    output.write_final_frame_if_needed(t, u_n);

    // PVD 时间序列集合 (有 CLI 输出时), 与显式求解器一致
    output.write_pvd();

    // 6) 接触诊断 CSV (命令行指定 --output-csv 且存在接触时)
    output.write_contact_csv(has_general_contact || has_mortar_contact);

    // 7) 位移写回 (保留变形坐标, 供 main 后续输出)
    output.write_final_displacements(u_n);

    spdlog::info("Nonlinear static solver completed.");
    return true;
}
