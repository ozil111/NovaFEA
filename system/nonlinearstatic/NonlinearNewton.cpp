// NonlinearNewton.cpp
// Nonlinear static (NLGEOM) single Newton attempt
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#include "NonlinearNewton.h"

#include <spdlog/spdlog.h>
#include "NonlinearAssembly.h"
#include "components/mesh_components.h"
#include "dof/DofNumberingSystem.h"
#include "contact/TieMortar.h"
#include "contact/TieGapRuntime.h"
#include "contact/ContactPreprocessor.h"
#include "prepare/PrepareAnalysis.h"
#include "element/GeometryStressSource.h"
#include "state/StateManager.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace nonlinearstatic {

namespace {

constexpr double kForceTolerance = 1.0e-10;   // 残差力相对容差
// 超弹 (HYPER53) 校核要求: 单元应力是均值场应力与沙漏稳定化对消后的
// 微小平衡量 (T01c 横向应力 sigma11 ~ 41.9 出自 p 与 s_dev 各 ~3e6 的
// 对消, d(sigma11)/d(lambda1) ~ 6e7), Newton 停机过早会在应力输出上
// 放大为 O(10) 偏差。UEL 参考结果 (Abaqus/Standard 内) 收敛到
// delta_lambda ~ 1e-9 量级, 因此容差收紧到对应的水平。
constexpr double kAbsoluteForceTolerance = 1.0e-8; // 近零载荷下的残差力绝对容差
constexpr double kDispTolerance = 1.0e-9;     // 位移增量相对容差

/// 时间平均力 q_tilde 与"是否已建立非零通量"。
struct TimeAverageFlux {
    double value = 0.0;
    bool established = false;
};

/// 当前时间平均力 (未建立非零通量时为初值)。
double running_average_flux(double flux_sum, int flux_count,
                            const ConvergenceCriteria& c) {
    return flux_count > 0 ? flux_sum / static_cast<double>(flux_count)
                          : c.initial_avg_flux;
}

/**
 * @brief Abaqus 时间平均力: 已完成增量各自最后一次迭代的空间平均力与本次
 *        迭代空间平均力的算术平均; q_bar <= eps * q_tilde 的增量视为零通量,
 *        不参与统计; 全部为零通量时保留初值 (首步 1e-2)。
 * @details 已完成增量的统计量来自已接受状态 (state::NonlinearIncrementState);
 *          本次迭代的 q_bar 只在本地副本上并入, 不写状态。
 */
TimeAverageFlux time_average_flux(double flux_sum, int flux_count, double q_bar,
                                  const ConvergenceCriteria& c) {
    TimeAverageFlux out;
    if (c.user_avg_flux > 0.0) {
        out.value = c.user_avg_flux;
        out.established = true;
        return out;
    }
    double sum = flux_sum;
    int n = flux_count;
    double running = running_average_flux(sum, n, c);
    if (!(q_bar <= c.flux_epsilon * running)) {
        sum += q_bar;
        ++n;
        running = sum / static_cast<double>(n);
    }
    out.established = (n > 0);
    out.value = out.established ? running : c.initial_avg_flux;
    return out;
}

}  // namespace

void accumulate_average_flux(const ConvergenceCriteria& criteria, double q_bar,
                             double& flux_sum, int& flux_count) {
    if (criteria.user_avg_flux > 0.0) return;  // 用户指定平均力时统计无意义
    const double running = running_average_flux(flux_sum, flux_count, criteria);
    if (q_bar <= criteria.flux_epsilon * running) return;  // 零通量不参与统计
    flux_sum += q_bar;
    ++flux_count;
}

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
    const ConvergenceCriteria* criteria,
    const PredictorControl* predictor,
    bool use_full_pressure_tangent) {
    NewtonAttemptResult result;
    const bool use_abaqus_criteria = (criteria != nullptr);
    const bool has_mortar_tie = (tie_transform != nullptr);
    const bool has_gap_tie = (tie_gap != nullptr && !tie_gap->empty());
    const int ndof = static_cast<int>(u_n.size());
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int nfree = cons.nfree;
    const std::vector<int>& old_to_free = cons.old_to_free;
    const std::vector<int>& free_to_old = cons.free_to_old;

    const double lambda = (endtime > 0.0) ? (t_new / endtime) : 1.0;
    // 指定位移 (RAMP: 线性缩放; 有幅值曲线的约束按曲线求值)
    const Eigen::VectorXd u_presc =
        cons.prescribed_displacements(registry, t_new, lambda);

    Eigen::VectorXd& u_trial = result.u_trial;
    u_trial = u_n;
    // 全部自由度被约束时 (位移控制全给定) 无需求解, 也不需要切线
    // (mortar tie 路径的未知量为消元后的保留 dof)
    const bool need_tangent =
        has_mortar_tie ? (tie_transform->nretained() > 0) : (nfree > 0);
    // 规定位移的首轮处理顺序 (修正 = 目标总位移 − 上一接受总位移
    // − 外推增量):
    //   消元路径 (无 mortar tie 且存在自由 dof) 首轮装配前不把规定分量覆盖为
    //   目标值, 试算位移对规定与自由分量同样取「上一接受总位移 + 外推增量」,
    //   规定修正量由线性求解施加 (自由方程右端扣除 K_fc × 规定修正量, 求解后与
    //   自由修正一起更新到试算位移, 不重复施加)。
    //   没有可求解未知量时没有方程承载该修正, mortar tie 路径的约束投影需要
    //   规定值先到位 (enforce_rows), 两者保持原有直接取目标值的行为。
    const bool defer_prescribed = !has_mortar_tie && need_tangent;
    for (int i = 0; i < ndof; ++i) {
        if (cons.is_constrained[static_cast<size_t>(i)] && !defer_prescribed) {
            u_trial[i] = u_presc[i];
        }
    }

    // ---- Abaqus 增量内线性求解计数 ----
    // count[+0x68] 由 inc 在每个增量初始化时置 1, 由 execs 在每次线性求解
    // 返回后 (进入下一轮平衡检查前) 加 1, 包括增量被接受前的最后一次求解。
    // 材料阶段控制 ctrl[+0x11c] ← count[+0x68] <= 1 ? 2 : 1: 计数仍为 1 时
    // 几何切线只用旋转后的收敛应力, 之后的装配用完整试算应力。
    // 依据: abaqus-research 2026-12-11-t05-count68-writer / -ctrl11c-writer。
    // 这里只表达"本次迭代需要哪种线性化"; 是否实现该选择由准备阶段的绑定决定,
    // 装配层只向声明支持的内核传递 (element::GeometryStressSource)。
    int solve_count = 1;
    const auto geometry_stress_source = [&solve_count]() {
        return solve_count <= 1
                   ? element::GeometryStressSource::RotatedCommittedStress
                   : element::GeometryStressSource::TrialStress;
    };

    // ---- 增量初值 ----
    // Abaqus 默认对首增量之后的每个增量做 100% 线性外推 (时间外推):
    //   u = u_n + (dt / dt_prev) (u_n - u_prev)
    // 建议步长与上次成功步长之比不超过 D_E (默认 0.1) 时放弃外推。
    // 延迟施加路径下规定自由度同样外推 (试算位移 = 上一接受总位移 + 外推增量);
    // 直接取目标值的路径保持规定分量不外推。
    // 不再单设平衡预测器: 规定修正量由本次试算的首轮线性求解施加。
    // 外推历史 (上一增量起点位移与步长) 属于已接受状态, 从 accepted 读取。
    const state::NonlinearIncrementState& history = accepted.nonlinear;
    const bool extrapolated =
        predictor != nullptr && predictor->extrapolate &&
        history.has_previous_increment &&
        history.previous_u.size() == u_n.size() && history.previous_dt > 0.0 &&
        predictor->dt_current >
            predictor->min_increment_ratio * history.previous_dt;
    if (extrapolated) {
        const double ratio = predictor->dt_current / history.previous_dt;
        double max_du_prev = 0.0;
        for (int i = 0; i < ndof; ++i) {
            if (!defer_prescribed &&
                cons.is_constrained[static_cast<size_t>(i)]) continue;
            const double du_prev = u_n[i] - history.previous_u[i];
            max_du_prev = std::max(max_du_prev, std::abs(du_prev));
            u_trial[i] = u_n[i] + ratio * du_prev;
        }
        spdlog::info("  Newton predictor: linear extrapolation (dt ratio {:.4g}, "
                     "|u_n - u_prev|max = {:.3e})",
                     ratio, max_du_prev);
    }
    if (has_mortar_tie) {
        // 约束线性于总位移且权重固定: prescribed 值随增量 RAMP 变化,
        // 重置后重施 slave 行, 保证 u_trial 精确位于约束流形上。
        // 含保留间隙时, 非线性行在固定行之后覆盖同一批 slave dof
        // (u_s = W u_m + h(u_m), 保留间隙向量随变形主面法向转动)。
        tie_transform->enforce_rows(u_trial);
        if (has_gap_tie) {
            tiegap::enforce_rows(*tie_gap, u_trial);
        }
    }

    // 非线性保留间隙: 固定行 (W+H) 仅作 SPC/拓扑书; 每次迭代以
    // W + dh/du(u_trial) 重建消元行, 并在切线中扣掉约束曲率项。
    std::vector<tiemortar::TieRow> gap_base_rows;
    std::vector<int> gap_prescribed;
    if (has_gap_tie) {
        // 固定行由准备阶段绑定; 没有计划就没有离散问题。
        const prepare::SolvePlan* plan = prepare::plan(registry);
        if (plan == nullptr) {
            throw std::runtime_error(
                "NonlinearNewton: no prepared discrete problem.");
        }
        gap_base_rows = plan->tie_mortar_rows;
        gap_prescribed.reserve(static_cast<size_t>(ndof));
        for (int i = 0; i < ndof; ++i) {
            if (cons.is_constrained[static_cast<size_t>(i)]) {
                gap_prescribed.push_back(i);
            }
        }
    }

    // ---- 试算构形评估: 外力、内力、切线、残差与空间平均力 ----
    struct TrialState {
        Eigen::VectorXd F_ext;
        Eigen::VectorXd F_int;
        AssemblySystem::SparseMatrix K;
        std::vector<Eigen::Triplet<double>> force_derivative;
        Eigen::VectorXd rhs;  // 缩减后的残差 (mortar tie: T^T(F_ext - F_int))
        tiemortar::TieEliminationTransform gap_transform;
        const tiemortar::TieEliminationTransform* transform = nullptr;
        double residual_norm = 0.0;  // 平衡方程上最大节点残差 |r|
        double force_scale = 0.0;    // |F_ext| 与 |F_int| 的最大分量 (原判据用)
        double avg_flux = 0.0;       // 空间平均力 q_bar
    };

    // 失败时返回 false, failure 给出终止/折减状态
    const auto evaluate = [&](TrialState& s, NewtonStatus& failure) -> bool {
        s.force_derivative.clear();
        s.F_ext = build_force_vector_at(registry, ndof, t_new, &u_trial,
                                        need_tangent ? &s.force_derivative : nullptr);
        const AssembleResult asm_result = assemble_nonlinear(
            registry, accepted, &trial, u_n, u_trial, need_tangent,
            /*write_trial=*/true, s.F_int, need_tangent ? &s.K : nullptr,
            geometry_stress_source());
        if (!asm_result.ok) {
            spdlog::error("NonlinearStatic: assembly failed: {}", asm_result.first_error);
            failure = NewtonStatus::kFatal;
            return false;
        }
        if (!asm_result.eval_ok) {
            // 注意: 此处只报告单元求值失败事实, 步长折减或 DIRECT 终止由
            // runner 的增量控制语义决定, 避免误导性 "cutting back" 文案
            spdlog::warn("NonlinearStatic: element evaluation failure ({}).",
                         element::element_failure_kind_text(asm_result.fail_kind));
            spdlog::warn("  eval diag: {} element(s) failed, sample uid = {}, "
                         "fatal = {}, |u_trial|max = {:.3e}, increment t = {:.4e}",
                         asm_result.fail_count, asm_result.fail_uid,
                         asm_result.fail_fatal ? "true" : "false",
                         u_trial.cwiseAbs().maxCoeff(), t_new);
            if (!asm_result.fail_detail.empty()) {
                spdlog::warn("  eval sample: {}", asm_result.fail_detail);
            }
            spdlog::warn("  force diag: |F_ext|max = {:.3e}, |F_int|max = {:.3e}",
                         s.F_ext.cwiseAbs().maxCoeff(), s.F_int.cwiseAbs().maxCoeff());
            // 定位最大位移节点 (区分整体机构 vs 局部病态)
            {
                auto node_view = registry.view<Component::Position>();
                double best2 = -1.0;
                entt::entity best_e = entt::null;
                for (auto e : node_view) {
                    if (!dof_map.has_node(e)) continue;
                    double u2 = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        const int gi = dof_map.get_dof_index(e, d);
                        const double uv = (gi >= 0 && gi < ndof) ? u_trial[gi] : 0.0;
                        u2 += uv * uv;
                    }
                    if (u2 > best2) { best2 = u2; best_e = e; }
                }
                if (best_e != entt::null) {
                    const auto& x0 = registry.get<Component::Position>(best_e);
                    const int nu = registry.all_of<Component::NodeUid>(best_e)
                        ? registry.get<Component::NodeUid>(best_e).value : -1;
                    double ux = 0, uy = 0, uz = 0;
                    for (int d = 0; d < 3; ++d) {
                        const int gi = dof_map.get_dof_index(best_e, d);
                        const double uv = (gi >= 0 && gi < ndof) ? u_trial[gi] : 0.0;
                        if (d == 0) ux = uv; else if (d == 1) uy = uv; else uz = uv;
                    }
                    spdlog::warn("  max-disp node uid={} at ({:.3f},{:.3f},{:.3f}) "
                                 "u=({:.4e},{:.4e},{:.4e})",
                                 nu, x0.x, x0.y, x0.z, ux, uy, uz);
                }
            }
            failure = asm_result.fail_fatal ? NewtonStatus::kFatal
                                            : NewtonStatus::kCutback;
            return false;
        }

        // 残差与缩减。位移控制时，约束自由度上的反力给出物理力尺度；
        // 若只看自由自由度，无外加节点力时会把 R=-F_int 除以自身。
        s.force_scale = 0.0;
        for (int gi = 0; gi < ndof; ++gi) {
            s.force_scale = std::max(s.force_scale, std::abs(s.F_ext[gi]));
            s.force_scale = std::max(s.force_scale, std::abs(s.F_int[gi]));
        }
        // 非线性保留间隙: 以当前 u_trial 的 W ⊕ dh/du 重建消元变换
        // (固定行只提供 SPC/拓扑书, 权重随构形变化)。
        s.transform = tie_transform;
        if (has_gap_tie) {
            const std::vector<tiemortar::TieRow> iter_rows =
                tiegap::scalar_rows(*tie_gap, u_trial, gap_base_rows);
            if (!s.gap_transform.init(ndof, iter_rows, gap_prescribed)) {
                spdlog::warn("NonlinearStatic: nonlinear tie rows invalid, cutting back.");
                failure = NewtonStatus::kCutback;
                return false;
            }
            s.transform = &s.gap_transform;
        }
        if (has_mortar_tie) {
            // 变换后残差 rhs = T^T (F_ext - F_int): slave 行残差按约束
            // Jacobian 权重折入 master 行 (约束变分形式)。F_int 已在完整
            // u_trial (含约束位移与 slave 位移) 下算出, 约束列的贡献
            // 天然包含在残差里。
            s.rhs = s.transform->apply_residual(s.F_ext - s.F_int);
        } else {
            s.rhs.resize(nfree);
            for (int fi = 0; fi < nfree; ++fi) {
                const int gi = free_to_old[static_cast<size_t>(fi)];
                s.rhs[fi] = s.F_ext[gi] - s.F_int[gi];
            }
        }
        s.residual_norm = 0.0;
        for (int i = 0; i < s.rhs.size(); ++i) {
            s.residual_norm = std::max(s.residual_norm, std::abs(s.rhs[i]));
        }

        // 空间平均力 q_bar: 单元施加到节点自由度上的力分量与外力分量的
        // 绝对值平均 (外力按装配后的非零分量计数)。
        double ext_sum = 0.0;
        int ext_count = 0;
        for (int gi = 0; gi < ndof; ++gi) {
            const double v = s.F_ext[gi];
            if (v != 0.0) {
                ext_sum += std::abs(v);
                ++ext_count;
            }
        }
        const int flux_count = asm_result.element_flux_count + ext_count;
        s.avg_flux = flux_count > 0
                         ? (asm_result.element_flux_abs_sum + ext_sum) /
                               static_cast<double>(flux_count)
                         : 0.0;
        return true;
    };

    // ---- 规定自由度的待施加修正量 ----
    // 目标总位移 − 当前试算位移 (首轮即 目标总位移 − 上一接受总位移 − 外推增量;
    // 更新到试算位移后为零)。每次线性求解前按当前 u_trial 重新取值, 因此首轮
    // 之后不再产生修正, 不会重复施加。
    Eigen::VectorXd du_c = Eigen::VectorXd::Zero(ndof);
    bool prescribed_pending = false;
    const auto refresh_prescribed_correction = [&]() {
        prescribed_pending = false;
        if (!defer_prescribed) return;
        for (int i = 0; i < ndof; ++i) {
            if (!cons.is_constrained[static_cast<size_t>(i)]) continue;
            du_c[i] = u_presc[i] - u_trial[i];
            if (du_c[i] != 0.0) prescribed_pending = true;
        }
    };

    // ---- 本次修正的线性求解 (切线取自当前试算构形) ----
    const auto solve = [&](TrialState& s, Eigen::VectorXd& du_free) -> bool {
        if (!s.force_derivative.empty()) {
            AssemblySystem::SparseMatrix D(ndof, ndof);
            D.setFromTriplets(s.force_derivative.begin(), s.force_derivative.end());
            if (use_full_pressure_tangent) {
                s.K -= D;
            } else {
                AssemblySystem::SparseMatrix Dt = D.transpose();
                AssemblySystem::SparseMatrix Dsym = 0.5 * (D + Dt);
                s.K -= Dsym;
            }
        }
        bool linear_solve_ok = false;
        if (has_mortar_tie) {
            // Dual mortar tie (Puso 2004):
            //   (T^T K T) dq = T^T R, du = T dq (slave 随动)
            // 对称 K 经 T^T K T 仍对称。此处 K 可能非对称，使用 SparseLU。含非线性保留间隙
            // 时, 减去约束曲率项 G = sum_i R_i d2u_i/du/du (约束反力
            // 对应的切线贡献): K' = T^T (K - G) T。
            AssemblySystem::SparseMatrix Kmod = s.K;
            if (has_gap_tie) {
                const std::vector<Eigen::Triplet<double>> gt =
                    tiegap::curvature_triplets(*tie_gap, u_trial, s.F_ext - s.F_int);
                if (!gt.empty()) {
                    AssemblySystem::SparseMatrix G(ndof, ndof);
                    G.setFromTriplets(gt.begin(), gt.end());
                    Kmod -= G;
                }
            }
            const AssemblySystem::SparseMatrix Kt = s.transform->apply_tangent(Kmod);
            Eigen::VectorXd du_q;
            linear_solve_ok = solve_reduced(Kt, s.rhs, du_q, true);
            if (linear_solve_ok) {
                du_free = s.transform->recover_update(du_q);
            }
        } else {
            // 自由度缩减: 自由行平衡方程为
            //   R_f = F_ext_f - F_int_f(u_trial) = 0
            // 其中 F_int 已由单元在完整 u_trial 下算出, 因此约束列的贡献
            // 天然包含在残差里, Newton 线性化只需 K_ff。
            // 规定自由度修正量 du_c 与自由修正一起求解:
            //   K_ff Δu_f = R_f − K_fc Δu_c
            Eigen::VectorXd rhs = s.rhs;
            refresh_prescribed_correction();
            if (prescribed_pending) {
                const Eigen::VectorXd kfc = s.K * du_c;
                for (int fi = 0; fi < nfree; ++fi) {
                    rhs[fi] -= kfc[free_to_old[static_cast<size_t>(fi)]];
                }
            }
            const AssemblySystem::SparseMatrix Kff =
                reduce_to_free(s.K, old_to_free, nfree);
            linear_solve_ok = solve_reduced(Kff, rhs, du_free,
                                            has_mortar_contact ||
                                                (!s.force_derivative.empty() &&
                                                 use_full_pressure_tangent));
        }
        if (!linear_solve_ok) {
            spdlog::warn("NonlinearStatic: linear solve failed.");
            return false;
        }
        return true;
    };

    const auto apply_update = [&](const Eigen::VectorXd& du_free) {
        if (has_mortar_tie) {
            // du_free = T dq 已含 slave 分量 (du_s = sum (W+dh/du) du_m),
            // prescribed dof 上为零; 非线性保留间隙在更新后精确重投影,
            // 保证 u_trial 位于约束流形上 (du = T dq 只到一阶)。
            for (int gi = 0; gi < ndof; ++gi) {
                u_trial[gi] += du_free[gi];
            }
            if (has_gap_tie) {
                tiegap::enforce_rows(*tie_gap, u_trial);
            }
        } else {
            for (int fi = 0; fi < nfree; ++fi) {
                u_trial[free_to_old[static_cast<size_t>(fi)]] += du_free[fi];
            }
            // 规定修正量与自由修正一起更新 (直接取目标值, 即 u_trial + du_c,
            // 避免舍入残留导致后续迭代重复施加)。
            if (prescribed_pending) {
                for (int i = 0; i < ndof; ++i) {
                    if (cons.is_constrained[static_cast<size_t>(i)]) {
                        u_trial[i] = u_presc[i];
                    }
                }
            }
        }
    };

    // ---- 原收敛判据 (无 ConvergenceCriteria 时): 以当前 u_trial 的残差为准,
    //      收敛时不应用本次校正 ----
    double prev_residual = 1.0e300;  // 滞留检测用 (接触路径)
    const auto legacy_converged = [&](const TrialState& s,
                                      const Eigen::VectorXd& du_free) -> bool {
        double du_norm = 0.0;
        double u_scale = 0.0;
        if (has_mortar_tie) {
            // 变换后残差按保留行取范数; du 与 u 的尺度含随动 slave dof
            for (int gi = 0; gi < ndof; ++gi) {
                if (cons.is_constrained[static_cast<size_t>(gi)]) {
                    continue;
                }
                du_norm = std::max(du_norm, std::abs(du_free[gi]));
                u_scale = std::max(u_scale, std::abs(u_trial[gi]));
            }
        } else {
            for (int fi = 0; fi < nfree; ++fi) {
                du_norm = std::max(du_norm, std::abs(du_free[fi]));
                const double uv = std::abs(u_trial[free_to_old[static_cast<size_t>(fi)]]);
                u_scale = std::max(u_scale, uv);
            }
        }
        // 收敛判据: 接触问题 (激活集线性化 + FD 均值场切线) 的残差
        // 无法达到无接触路径的 1e-10 相对水平 (解尺度微米级、非均匀
        // 载荷激发的沙漏稳定化力引入切线近似), 采用工程惯例的宽松
        // 判据 (力 1e-4 相对 + 1e-6 绝对, 位移 1e-6 相对), 与验收
        // 测试的平衡量容差 (1e-3) 一致; 无接触路径保持原判据不变。
        const double force_threshold =
            has_general_contact
                ? 1.0e-6 + 1.0e-4 * s.force_scale
                : kAbsoluteForceTolerance + kForceTolerance * s.force_scale;
        const double force_ratio =
            s.force_scale > 0.0 ? s.residual_norm / s.force_scale : 0.0;
        const double disp_ratio = du_norm / std::max(u_scale, 1.0e-8);
        spdlog::debug("  Newton iter {}: |R|/|F| = {:.3e}, |du|/|u| = {:.3e}",
                      result.iterations, force_ratio, disp_ratio);

        const double disp_tolerance =
            has_general_contact ? 1.0e-6 : kDispTolerance;
        // 滞留检测 (仅接触路径): 切线在沙漏主导模态上的近似使 Newton
        // 进入等幅振荡而非收敛; 残差已低于判据且不再下降 (≥90% 上次
        // 值) 时接受当前状态 (残差水平 ~1e-5 相对, 远低于验收容差)。
        const bool residual_stagnated =
            has_general_contact && s.residual_norm > 0.9 * prev_residual;
        prev_residual = s.residual_norm;
        if (s.residual_norm <= force_threshold &&
            (disp_ratio < disp_tolerance || residual_stagnated)) {
            if (disp_ratio >= disp_tolerance) {
                spdlog::info("  Newton stagnated at contact residual floor "
                             "(|R|/|F| = {:.3e}); accepting state.",
                             force_ratio);
            }
            return true;
        }
        return false;
    };

    // ---- Abaqus 公开判据: 在应用本次修正之后的试算构形上取值 ----
    // 估计修正 c_est = c_max * r_i / min(r_{i-1}, r_{i-2}) 中的 r_0 是本次
    // 增量试算第一次线性求解前 (首次装配) 的残差, 由下方首次 evaluate 写入;
    // 第 1 轮没有 r_{-1}, 分母只取 r_0。
    double prev_residual_1 = 0.0;  // 上一迭代的最大节点残差
    double prev_residual_2 = 0.0;  // 上上迭代的最大节点残差
    // 自由度 -> (节点 uid, 分量) 反向表, 仅用于定位最大位移修正
    std::vector<int> dof_to_node_uid;
    std::vector<int> dof_to_dir;
    bool dof_owner_ready = false;
    const auto ensure_dof_owner = [&]() {
        if (dof_owner_ready) return;
        dof_to_node_uid.assign(static_cast<size_t>(ndof), -1);
        dof_to_dir.assign(static_cast<size_t>(ndof), -1);
        for (auto e : registry.view<Component::Position>()) {
            if (!dof_map.has_node(e)) continue;
            const int uid = registry.all_of<Component::NodeUid>(e)
                ? registry.get<Component::NodeUid>(e).value : -1;
            for (int d = 0; d < 3; ++d) {
                const int gi = dof_map.get_dof_index(e, d);
                if (gi < 0 || gi >= ndof) continue;
                dof_to_node_uid[static_cast<size_t>(gi)] = uid;
                dof_to_dir[static_cast<size_t>(gi)] = d;
            }
        }
        dof_owner_ready = true;
    };
    const auto abaqus_converged = [&](const TrialState& s,
                                      const Eigen::VectorXd& du_free) -> bool {
        const ConvergenceCriteria& c = *criteria;
        // 本次迭代的最大位移修正: 自由分量修正与规定分量修正一起归约。
        // du_c 保留的是本轮线性求解前 (apply_update 之前) 的规定修正量。
        double c_max = 0.0;
        int c_max_dof = -1;
        int c_tie_count = 0;
        std::vector<int> c_tie_dofs;
        const auto consider_correction = [&](int gi, double value) {
            const double a = std::abs(value);
            if (a > c_max) {
                c_max = a;
                c_max_dof = gi;
                c_tie_count = 1;
                c_tie_dofs.assign(1, gi);
            } else if (a == c_max && a > 0.0) {
                ++c_tie_count;
                c_tie_dofs.push_back(gi);
            }
        };
        if (has_mortar_tie) {
            for (int gi = 0; gi < ndof; ++gi) {
                if (cons.is_constrained[static_cast<size_t>(gi)]) continue;
                consider_correction(gi, du_free[gi]);
            }
        } else {
            for (int fi = 0; fi < nfree; ++fi) {
                consider_correction(free_to_old[static_cast<size_t>(fi)],
                                    du_free[fi]);
            }
            if (prescribed_pending) {
                for (int gi = 0; gi < ndof; ++gi) {
                    if (!cons.is_constrained[static_cast<size_t>(gi)]) continue;
                    consider_correction(gi, du_c[gi]);
                }
            }
        }
        double du_max = 0.0;  // 本增量节点变量最大变化
        for (int gi = 0; gi < ndof; ++gi) {
            du_max = std::max(du_max, std::abs(u_trial[gi] - u_n[gi]));
        }

        const TimeAverageFlux q = time_average_flux(
            accepted.nonlinear.flux_sum, accepted.nonlinear.flux_count,
            s.avg_flux, c);
        const double r_max = s.residual_norm;
        const bool residual_ok = q.established
                                     ? (r_max <= c.residual_ratio * q.value)
                                     : (r_max <= c.zero_flux_residual);
        // 线性增量判据 (R_l, *CONTROLS, PARAMETERS=FIELD 数据行第 8 项):
        // 归一化残差 r_max / q_tilde <= R_l 时本增量响应视为线性, 不再检查位移
        // 修正即接受。该判据与 R_n 相互独立: R_n 比 R_l 更严时, 满足 R_l 同样
        // 接受。
        // 零通量 (时间平均力未建立) 时归一化残差无定义, 该判据不参与。
        const bool linear_ok =
            q.established && (r_max <= c.linear_residual_ratio * q.value);
        const double correction_ratio =
            q.established ? c.correction_ratio : c.zero_flux_correction;
        const double correction_tol = correction_ratio * du_max;

        bool converged = false;
        bool via_estimate = false;
        bool via_linear = false;
        if (linear_ok) {
            converged = true;
            via_linear = true;
        } else if (residual_ok) {
            if (c_max <= correction_tol) {
                converged = true;
            } else {
                // 估计再做一次迭代的修正量 (残差下降趋势外推); r_0 为首次装配残差。
                // 第 1 轮只有 r_0 可用作分母 (Abaqus 首轮即给出估计修正),
                // 第 2 轮起取 min(r_{i-1}, r_{i-2})。
                const double denom = result.iterations >= 2
                                         ? std::min(prev_residual_1, prev_residual_2)
                                         : prev_residual_1;
                // 分母非正时无法给出有效估计修正量 (如无外力位移控制首增量
                // r_0 = 0), 不做估计修正接受, 继续 Newton。
                if (denom > 0.0) {
                    const double c_est = (r_max / denom) * c_max;
                    if (c_est <= correction_tol) {
                        converged = true;
                        via_estimate = true;
                    }
                }
            }
        }

        spdlog::info("  CONVERGENCE CHECKS FOR EQUILIBRIUM ITERATION {}",
                     result.iterations);
        spdlog::info("    AVERAGE FORCE {:.3E}   TIME AVG. FORCE {:.3E}{}",
                     s.avg_flux, q.value, q.established ? "" : " (zero flux)");
        spdlog::info("    LARGEST RESIDUAL FORCE {:.3E}", r_max);
        spdlog::info("    LARGEST INCREMENT OF DISP. {:.3E}", du_max);
        spdlog::info("    LARGEST CORRECTION TO DISP. {:.3E}", c_max);
        if (c_max_dof >= 0) {
            ensure_dof_owner();
            const size_t ci = static_cast<size_t>(c_max_dof);
            const bool prescribed_dof = cons.is_constrained[ci];
            spdlog::info("      max correction at node {}/U{} (dof {}, {})",
                         dof_to_node_uid[ci], dof_to_dir[ci] + 1, c_max_dof,
                         prescribed_dof ? "prescribed" : "free");
            if (c_tie_count > 1) {
                std::string ties;
                for (int gi : c_tie_dofs) {
                    const size_t ti = static_cast<size_t>(gi);
                    if (!ties.empty()) ties += ", ";
                    ties += "node " + std::to_string(dof_to_node_uid[ti]) +
                            "/U" + std::to_string(dof_to_dir[ti] + 1);
                }
                spdlog::info("      {} tied maxima: {}", c_tie_count, ties);
            }
        }
        if (via_linear) {
            spdlog::info("    LINEAR INCREMENT CRITERION SATISFIED (R_l {:.3E}); "
                         "DISP. CORRECTION CHECK SKIPPED",
                         c.linear_residual_ratio);
        }

        spdlog::info("    {}",
                     converged ? (via_estimate
                                      ? "EQUILIBRIUM ACHIEVED WITH ESTIMATED CORRECTION"
                                      : (via_linear && result.iterations == 1
                                             ? "THE FORCE EQUILIBRIUM RESPONSE WAS "
                                               "LINEAR IN THIS INCREMENT"
                                             : "THE FORCE EQUILIBRIUM EQUATIONS HAVE "
                                               "CONVERGED"))
                               : "FORCE EQUILIBRIUM NOT ACHIEVED WITHIN TOLERANCE.");

        prev_residual_2 = prev_residual_1;
        prev_residual_1 = r_max;
        return converged;
    };

    // ---- 迭代 ----
    TrialState st;
    NewtonStatus failure = NewtonStatus::kConverged;
    if (!evaluate(st, failure)) {
        result.status = failure;
        return result;
    }
    result.F_ext = st.F_ext;
    result.average_flux = st.avg_flux;
    // 估计修正判据的 r_0: 本次试算第一次线性求解前的残差 (首次装配)。
    // 第 1 轮即以它作分母估计下一轮修正; 第 1 轮检查结束时 prev_residual_2
    // 取到该值, 第 2 轮即可以 min(r_1, r_0) 作分母。
    prev_residual_1 = st.residual_norm;
    spdlog::info("  LARGEST RESIDUAL FORCE BEFORE FIRST SOLVE {:.3E}",
                 st.residual_norm);
    if (!need_tangent) {
        // 全部自由度被约束: 几何有效且状态更新完成即视为收敛
        result.status = NewtonStatus::kConverged;
        result.iterations = 1;
        return result;
    }

    for (result.iterations = 1; result.iterations <= kMaxNewtonIterations;
         ++result.iterations) {
        Eigen::VectorXd du_free;
        if (!solve(st, du_free)) {
            result.status = NewtonStatus::kCutback;
            return result;
        }
        // 线性求解已返回: 下一次装配与平衡检查看到递增后的计数
        ++solve_count;
        // 原判据在应用修正之前判定, 收敛时不应用本次校正。规定修正量尚未施加
        // 时不能在此返回: 试算位移的规定分量还停在上一接受总位移 + 外推增量,
        // 且 trial 历史对应当前 u_trial, 直接提交会丢失边界条件。
        if (!use_abaqus_criteria && !prescribed_pending &&
            legacy_converged(st, du_free)) {
            result.status = NewtonStatus::kConverged;
            return result;
        }

        apply_update(du_free);
        if (!use_abaqus_criteria && result.iterations == kMaxNewtonIterations) {
            break;  // 原判据不在最后一次迭代后再装配
        }
        if (!evaluate(st, failure)) {
            result.status = failure;
            return result;
        }
        result.F_ext = st.F_ext;
        result.average_flux = st.avg_flux;
        if (use_abaqus_criteria && abaqus_converged(st, du_free)) {
            result.status = NewtonStatus::kConverged;
            return result;
        }
    }

    result.status = NewtonStatus::kNotConverged;
    return result;
}

}  // namespace nonlinearstatic
