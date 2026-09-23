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
 *   2. 每增量内 Newton-Raphson: R = F_ext(t) - F_int(u_trial), K_t 每迭代重组装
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
#include "dof/DofNumberingSystem.h"
#include "load/LoadSystem.h"
#include "material/dmatMain.h"
#include "mesh/TopologySystems.h"
#include "output/VtkExporter.h"
#include "element/c3d8r/C3D8RLargeDeformation.h"

#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---- 求解控制参数 ----
constexpr int kMaxNewtonIterations = 30;
constexpr double kForceTolerance = 1.0e-6;    // 残差力相对容差 (远严于 Abaqus 默认, 保证精度)
constexpr double kAbsoluteForceTolerance = 1.0e-8; // 近零载荷下的残差力绝对容差
constexpr double kDispTolerance = 1.0e-5;     // 位移增量相对容差
constexpr double kMinTimeStep = 1.0e-5;       // 最小增量步长默认值 (未提供 *STATIC 数据行第 3 项时)
constexpr double kCutbackFactor = 0.25;       // 对应 UEL pnewdt = 0.25

struct ConstraintInfo {
    std::vector<char> is_constrained;  // 0/1 flags, size = ndof
    std::vector<double> value;         // SPC end-of-step prescribed value
};

static inline void mark_dofs_from_string(
    const std::string& dof_str_raw,
    std::array<char, 3>& mask_xyz
) {
    const unsigned char mask = Component::parse_dof_mask(dof_str_raw);
    mask_xyz = {
        static_cast<char>((mask & Component::DOF_MASK_X) ? 1 : 0),
        static_cast<char>((mask & Component::DOF_MASK_Y) ? 1 : 0),
        static_cast<char>((mask & Component::DOF_MASK_Z) ? 1 : 0)
    };
}

static ConstraintInfo build_constraints(entt::registry& registry, int ndof) {
    ConstraintInfo info;
    info.is_constrained.assign(static_cast<size_t>(ndof), 0);
    info.value.assign(static_cast<size_t>(ndof), 0.0);

    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("NonlinearStatic: DofMap not found in Context. Build DOF map first.");
        return info;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();

    auto boundary_view = registry.view<Component::AppliedBoundaryRef>();
    for (auto node_entity : boundary_view) {
        const auto& boundary_ref = registry.get<Component::AppliedBoundaryRef>(node_entity);
        if (!dof_map.has_node(node_entity)) {
            continue;
        }

        for (const auto boundary_entity : boundary_ref.boundary_entities) {
            if (!registry.valid(boundary_entity) || !registry.all_of<Component::BoundarySPC>(boundary_entity)) {
                continue;
            }
            const auto& spc = registry.get<Component::BoundarySPC>(boundary_entity);
            std::array<char, 3> mask{};
            mark_dofs_from_string(spc.dof, mask);

            for (int d = 0; d < 3; ++d) {
                if (!mask[static_cast<size_t>(d)]) continue;
                int gi = dof_map.get_dof_index(node_entity, d);
                if (gi >= 0 && gi < ndof) {
                    info.is_constrained[static_cast<size_t>(gi)] = 1;
                    info.value[static_cast<size_t>(gi)] = spc.value;
                }
            }
        }
    }

    return info;
}

// t 时刻的外力向量 (节点力按曲线求值缩放)
static Eigen::VectorXd build_force_vector_at(entt::registry& registry, int ndof, double t) {
    LoadSystem::reset_external_forces(registry);
    LoadSystem::apply_nodal_loads(registry, t);

    Eigen::VectorXd F = Eigen::VectorXd::Zero(ndof);
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("NonlinearStatic: DofMap not found in Context.");
        return F;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();

    auto node_view = registry.view<Component::Position>();
    for (auto node_entity : node_view) {
        if (!dof_map.has_node(node_entity)) continue;
        if (!registry.all_of<Component::ExternalForce>(node_entity)) continue;

        const auto& f = registry.get<Component::ExternalForce>(node_entity);
        int ix = dof_map.get_dof_index(node_entity, 0);
        int iy = dof_map.get_dof_index(node_entity, 1);
        int iz = dof_map.get_dof_index(node_entity, 2);
        if (ix >= 0 && ix < ndof) F[ix] += f.fx;
        if (iy >= 0 && iy < ndof) F[iy] += f.fy;
        if (iz >= 0 && iz < ndof) F[iz] += f.fz;
    }
    return F;
}

// ---- 非线性装配 ----

struct AssembleResult {
    bool ok = true;        // 装配本身是否成功 (材料/连接等)
    bool geom_ok = true;   // 所有单元几何是否有效
    std::string first_error;
};

/**
 * @brief 组装非线性系统的内力向量与(可选)切线刚度
 * @param u_n      增量起点总位移 (收敛值)
 * @param u_trial  当前试位移
 * @param need_tangent 是否计算并组装切线刚度
 * @param write_trial  是否记录单元 trial 状态 (收敛判定阶段为 true)
 */
static AssembleResult assemble_nonlinear(
    entt::registry& registry,
    const Eigen::VectorXd& u_n,
    const Eigen::VectorXd& u_trial,
    bool need_tangent,
    bool write_trial,
    Eigen::VectorXd& F_int,
    AssemblySystem::SparseMatrix* K_global
) {
    AssembleResult result;
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();
    const int* dof_ptr = dof_map.get_dof_array_ptr();

    F_int.setZero(ndof);
    std::vector<AssemblySystem::Triplet> triplets;
    if (K_global && need_tangent) {
        triplets.reserve(static_cast<size_t>(ndof) * 60);
    }

    double E_mat = 0.0, nu_mat = 0.0;
    size_t element_count = 0;
    size_t skipped_count = 0;

    auto view = registry.view<Component::Connectivity, Component::ElementType>();
    for (auto entity : view) {
        ++element_count;
        const int type_id = registry.get<Component::ElementType>(entity).type_id;
        if (type_id != 308) {
            ++skipped_count;
            if (result.first_error.empty()) {
                result.first_error = "NonlinearStatic: unsupported element type " +
                                     std::to_string(type_id) + " (nlgeom supports C3D8R/etype 308 only)";
            }
            result.ok = false;
            continue;
        }

        // 材料 E/nu
        const int eid = registry.get<Component::ElementUid>(entity).value;
        if (eid < 0 || static_cast<size_t>(eid) >= topology.element_uid_to_material_map.size()) {
            ++skipped_count;
            if (result.first_error.empty()) result.first_error = "Element ID out of range";
            result.ok = false;
            continue;
        }
        const entt::entity mat_entity = topology.element_uid_to_material_map[static_cast<size_t>(eid)];
        if (mat_entity == entt::null || !registry.all_of<Component::LinearElasticParams>(mat_entity)) {
            ++skipped_count;
            if (result.first_error.empty()) {
                result.first_error = "Element " + std::to_string(eid) + " has no LinearElasticParams material";
            }
            result.ok = false;
            continue;
        }
        const auto& params = registry.get<Component::LinearElasticParams>(mat_entity);
        E_mat = params.E;
        nu_mat = params.nu;

        // 单元数据
        const auto& conn = registry.get<Component::Connectivity>(entity);
        if (conn.nodes.size() != 8) {
            ++skipped_count;
            if (result.first_error.empty()) result.first_error = "C3D8R connectivity is not 8 nodes";
            result.ok = false;
            continue;
        }
        std::array<double, 24> coords0{};
        std::array<double, 24> u_e{};
        std::array<double, 24> u_n_e{};
        bool node_error = false;
        for (int a = 0; a < 8; ++a) {
            const entt::entity n = conn.nodes[static_cast<size_t>(a)];
            if (!registry.all_of<Component::Position>(n) || !dof_map.has_node(n)) {
                node_error = true;
                break;
            }
            const auto& p = registry.get<Component::Position>(n);
            // 求解期间 Position 保持初始构形; 若存在 InitialPosition 以其为准
            double x0 = p.x, y0 = p.y, z0 = p.z;
            if (registry.all_of<Component::InitialPosition>(n)) {
                const auto& ip = registry.get<Component::InitialPosition>(n);
                x0 = ip.x0; y0 = ip.y0; z0 = ip.z0;
            }
            coords0[3 * a + 0] = x0;
            coords0[3 * a + 1] = y0;
            coords0[3 * a + 2] = z0;
            const uint32_t nid = static_cast<uint32_t>(n);
            const int base = dof_ptr[nid];
            for (int d = 0; d < 3; ++d) {
                const int g = base + d;
                u_e[3 * a + d] = (g >= 0 && g < ndof) ? u_trial[g] : 0.0;
                u_n_e[3 * a + d] = (g >= 0 && g < ndof) ? u_n[g] : 0.0;
            }
        }
        if (node_error) {
            ++skipped_count;
            if (result.first_error.empty()) result.first_error = "Element node missing Position/DofMap entry";
            result.ok = false;
            continue;
        }

        // 单元状态 (无状态组件 = 首增量零状态)
        Component::C3D8LGState state_n;
        if (registry.all_of<Component::C3D8LGState>(entity)) {
            state_n = registry.get<Component::C3D8LGState>(entity);
        }

        const auto lg_result = c3d8r_lg::compute_c3d8r_lg_element(
            coords0.data(), u_e.data(), u_n_e.data(), state_n,
            E_mat, nu_mat, /*invert_method=*/1, need_tangent);

        if (!lg_result.geom_ok) {
            result.geom_ok = false;
            return result;  // 立即返回触发 cutback, 无需继续装配
        }
        if (!result.ok) {
            continue;
        }

        // 组装
        for (int i = 0; i < 24; ++i) {
            const int gi = dof_ptr[static_cast<uint32_t>(conn.nodes[static_cast<size_t>(i / 3)])] + (i % 3);
            if (gi >= 0 && gi < ndof) F_int[gi] += lg_result.f_int[i];
            if (K_global && need_tangent) {
                for (int j = 0; j < 24; ++j) {
                    const double v = lg_result.ke[i * 24 + j];
                    if (std::abs(v) > 1.0e-15) {
                        const int gj = dof_ptr[static_cast<uint32_t>(conn.nodes[static_cast<size_t>(j / 3)])] + (j % 3);
                        if (gj >= 0 && gj < ndof) {
                            triplets.emplace_back(gi, gj, v);
                        }
                    }
                }
            }
        }

        // 记录 trial 状态 (提交候选)
        if (write_trial) {
            registry.emplace_or_replace<Component::C3D8LGTrialState>(
                entity, Component::C3D8LGTrialState{lg_result.trial, true});
        }
    }

    if (skipped_count > 0) {
        spdlog::warn("NonlinearStatic: skipped {} of {} elements. First failure: {}",
                     skipped_count, element_count, result.first_error);
    }

    if (K_global && need_tangent) {
        K_global->resize(ndof, ndof);
        K_global->setFromTriplets(triplets.begin(), triplets.end());
        K_global->makeCompressed();
    }
    return result;
}

// 求解 K_ff δu = R_free, LDLT 失败回退 SparseLU; 返回 false 表示分解失败
static bool solve_reduced(const AssemblySystem::SparseMatrix& Kff,
                          const Eigen::VectorXd& rhs, Eigen::VectorXd& uf) {
    Eigen::SimplicialLDLT<AssemblySystem::SparseMatrix> ldlt;
    ldlt.compute(Kff);
    if (ldlt.info() == Eigen::Success) {
        uf = ldlt.solve(rhs);
        if (ldlt.info() == Eigen::Success) return true;
    }
    Eigen::SparseLU<AssemblySystem::SparseMatrix> lu;
    lu.analyzePattern(Kff);
    lu.factorize(Kff);
    if (lu.info() == Eigen::Success) {
        uf = lu.solve(rhs);
        return lu.info() == Eigen::Success;
    }
    return false;
}

// 从全量稀疏矩阵缩减出自由-自由块 K_ff
static AssemblySystem::SparseMatrix reduce_to_free(
    const AssemblySystem::SparseMatrix& K,
    const std::vector<int>& old_to_free, int nfree) {
    std::vector<AssemblySystem::Triplet> triplets;
    triplets.reserve(static_cast<size_t>(K.nonZeros()));
    for (int i = 0; i < K.outerSize(); ++i) {
        const int fi = old_to_free[static_cast<size_t>(i)];
        if (fi < 0) continue;
        for (AssemblySystem::SparseMatrix::InnerIterator it(K, i); it; ++it) {
            const int fj = old_to_free[static_cast<size_t>(it.col())];
            if (fj >= 0) {
                triplets.emplace_back(fi, fj, it.value());
            }
        }
    }
    AssemblySystem::SparseMatrix Kff(nfree, nfree);
    Kff.setFromTriplets(triplets.begin(), triplets.end());
    Kff.makeCompressed();
    return Kff;
}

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
            break;
        }
    }
    if (dt_fixed <= 0.0 || dt_fixed > endtime) {
        dt_fixed = endtime;
    }
    if (dt_max > 0.0) {
        dt_fixed = std::min(dt_fixed, dt_max);
    }

    // 4) 约束
    const ConstraintInfo cons = build_constraints(registry, ndof);
    std::vector<int> old_to_free(ndof, -1);
    std::vector<int> free_to_old;
    free_to_old.reserve(static_cast<size_t>(ndof));
    for (int i = 0; i < ndof; ++i) {
        if (!cons.is_constrained[static_cast<size_t>(i)]) {
            old_to_free[i] = static_cast<int>(free_to_old.size());
            free_to_old.push_back(i);
        }
    }
    const int nfree = static_cast<int>(free_to_old.size());

    // 5) 载荷增量 + Newton 循环
    Eigen::VectorXd u_n = Eigen::VectorXd::Zero(ndof);      // 增量起点总位移
    double t = 0.0;
    double dt = dt_fixed;
    int increment = 0;

    while (t < endtime - 1.0e-14) {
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
            const double lambda = (endtime > 0.0) ? (t_new / endtime) : 1.0;
            spdlog::info("Increment {}: t = {} (dt = {})", increment, t_new, t_new - t);

            // 外力与指定位移 (RAMP: 线性缩放)
            const Eigen::VectorXd F_ext = build_force_vector_at(registry, ndof, t_new);
            Eigen::VectorXd u_presc = Eigen::VectorXd::Zero(ndof);
            for (int i = 0; i < ndof; ++i) {
                if (cons.is_constrained[static_cast<size_t>(i)]) {
                    u_presc[i] = cons.value[static_cast<size_t>(i)] * lambda;
                }
            }

            // Newton-Raphson
            Eigen::VectorXd u_trial = u_n;
            for (int i = 0; i < ndof; ++i) {
                if (cons.is_constrained[static_cast<size_t>(i)]) {
                    u_trial[i] = u_presc[i];
                }
            }

            bool converged = false;
            bool need_cutback = false;
            int iter = 0;
            // 全部自由度被约束时 (位移控制全给定) 无需求解, 也不需要切线
            const bool need_tangent = nfree > 0;
            for (iter = 1; iter <= kMaxNewtonIterations; ++iter) {
                Eigen::VectorXd F_int;
                AssemblySystem::SparseMatrix K;
                const AssembleResult asm_result = assemble_nonlinear(
                    registry, u_n, u_trial, need_tangent, /*write_trial=*/true,
                    F_int, need_tangent ? &K : nullptr);
                if (!asm_result.ok) {
                    spdlog::error("NonlinearStatic: assembly failed: {}", asm_result.first_error);
                    return false;
                }
                if (!asm_result.geom_ok) {
                    spdlog::warn("NonlinearStatic: element geometry failure (inverted element), cutting back.");
                    need_cutback = true;
                    break;
                }

                // 残差与缩减。位移控制时，约束自由度上的反力给出物理力尺度；
                // 若只看自由自由度，无外加节点力时会把 R=-F_int 除以自身。
                Eigen::VectorXd rhs(nfree);
                double force_scale = 0.0;
                for (int gi = 0; gi < ndof; ++gi) {
                    force_scale = std::max(force_scale, std::abs(F_ext[gi]));
                    force_scale = std::max(force_scale, std::abs(F_int[gi]));
                }
                for (int fi = 0; fi < nfree; ++fi) {
                    const int gi = free_to_old[static_cast<size_t>(fi)];
                    rhs[fi] = F_ext[gi] - F_int[gi];
                }

                // 位移约束行贡献: u_trial 的约束值已在 u_presc 中, 直接取自由行
                // (K 只在自由行上有意义; 约束行的反力不参与收敛判定)
                Eigen::VectorXd du_free;
                if (nfree > 0) {
                    // 自由度缩减: 自由行平衡方程为
                    //   R_f = F_ext_f - F_int_f(u_trial) = 0
                    // 其中 F_int 已由单元在完整 u_trial (含约束位移) 下算出,
                    // 因此约束列的贡献天然包含在残差里, Newton 线性化只需 K_ff.
                    const AssemblySystem::SparseMatrix Kff = reduce_to_free(K, old_to_free, nfree);
                    if (!solve_reduced(Kff, rhs, du_free)) {
                        spdlog::warn("NonlinearStatic: linear solve failed, cutting back.");
                        need_cutback = true;
                        break;
                    }
                } else {
                    du_free.resize(0);
                    // 全部自由度被约束: 几何有效且状态更新完成即视为收敛
                    converged = true;
                    break;
                }

                // 收敛判定 (以当前 u_trial 的残差为准, 收敛则不应用本次校正)
                double residual_norm = 0.0;
                double du_norm = 0.0;
                double u_scale = 0.0;
                for (int fi = 0; fi < nfree; ++fi) {
                    residual_norm = std::max(residual_norm, std::abs(rhs[fi]));
                    du_norm = std::max(du_norm, std::abs(du_free[fi]));
                    const double uv = std::abs(u_trial[free_to_old[static_cast<size_t>(fi)]]);
                    u_scale = std::max(u_scale, uv);
                }
                const double force_threshold = kAbsoluteForceTolerance + kForceTolerance * force_scale;
                const double force_ratio = force_scale > 0.0 ? residual_norm / force_scale : 0.0;
                const double disp_ratio = du_norm / std::max(u_scale, 1.0e-8);
                spdlog::debug("  Newton iter {}: |R|/|F| = {:.3e}, |du|/|u| = {:.3e}",
                              iter, force_ratio, disp_ratio);

                if (iter >= 1 && residual_norm <= force_threshold && disp_ratio < kDispTolerance) {
                    converged = true;
                    break;
                }

                // 未收敛: 应用位移增量进入下一迭代
                for (int fi = 0; fi < nfree; ++fi) {
                    u_trial[free_to_old[static_cast<size_t>(fi)]] += du_free[fi];
                }
            }

            if (need_cutback) {
                dt_try *= kCutbackFactor;
                continue;
            }
            if (!converged) {
                spdlog::warn("NonlinearStatic: increment {} did not converge in {} iterations, cutting back.",
                             increment, kMaxNewtonIterations);
                dt_try *= kCutbackFactor;
                continue;
            }

            // ---- 提交: 状态提交 + 时间推进 ----
            auto trial_view = registry.view<Component::C3D8LGTrialState>();
            for (auto entity : trial_view) {
                const auto& ts = trial_view.get<Component::C3D8LGTrialState>(entity);
                if (ts.valid) {
                    registry.emplace_or_replace<Component::C3D8LGState>(entity, ts.state);
                }
            }
            // 清除 trial 缓存, 避免陈旧状态参与后续判定
            registry.clear<Component::C3D8LGTrialState>();

            u_n = u_trial;
            dt = dt_try;  // 下一增量沿用当前(可能折减后的)步长
            t = t_new;
            increment_done = true;
            spdlog::info("Increment {} converged in {} iteration(s).", increment, iter);
        }
    }

    // 6) 位移写回
    spdlog::info("Writing displacements back to registry...");
    auto node_view = registry.view<Component::Position>();
    for (auto node_entity : node_view) {
        if (!dof_map.has_node(node_entity)) continue;

        auto& pos = registry.get<Component::Position>(node_entity);
        if (!registry.all_of<Component::InitialPosition>(node_entity)) {
            registry.emplace<Component::InitialPosition>(node_entity, pos.x, pos.y, pos.z);
        }
        const auto& x0 = registry.get<Component::InitialPosition>(node_entity);

        const int ix = dof_map.get_dof_index(node_entity, 0);
        const int iy = dof_map.get_dof_index(node_entity, 1);
        const int iz = dof_map.get_dof_index(node_entity, 2);

        const double dx = (ix >= 0 && ix < ndof) ? u_n[ix] : 0.0;
        const double dy = (iy >= 0 && iy < ndof) ? u_n[iy] : 0.0;
        const double dz = (iz >= 0 && iz < ndof) ? u_n[iz] : 0.0;

        if (!registry.all_of<Component::Displacement>(node_entity)) {
            registry.emplace<Component::Displacement>(node_entity, dx, dy, dz);
        } else {
            auto& disp = registry.get<Component::Displacement>(node_entity);
            disp.dx = dx;
            disp.dy = dy;
            disp.dz = dz;
        }

        pos.x = x0.x0 + dx;
        pos.y = x0.y0 + dy;
        pos.z = x0.z0 + dz;
    }

    // 7) 可选输出
    const bool has_cli_output = !data_context.cli_output_path.empty();
    const bool do_output = (!has_cli_output &&
                            data_context.output_entity != entt::null &&
                            registry.valid(data_context.output_entity));
    if (do_output) {
        std::filesystem::create_directories("result");
        std::ostringstream oss;
        oss << "result/static_" << std::setfill('0') << std::setw(4) << 0 << ".vtk";
        VtkExporter::save(oss.str(), data_context, data_context.output_entity);
        spdlog::info("NonlinearStatic: Wrote output to {}", oss.str());
    }

    spdlog::info("Nonlinear static solver completed.");
    return true;
}
