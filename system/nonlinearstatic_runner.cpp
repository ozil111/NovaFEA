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
#include "curve/CurveSystem.h"
#include "load/LoadSystem.h"
#include "material/dmatMain.h"
#include "contact/ContactPreprocessor.h"
#include "contact/ContactState.h"
#include "contact/ContactSystem.h"
#include "contact/ImplicitMortarContact.h"
#include "contact/ImplicitContact.h"
#include "contact/TieMortar.h"
#include "mesh/TopologySystems.h"
#include "output/CsvExporter.h"
#include "output/VtkExporter.h"
#include "element/c3d8r/C3D8RLargeDeformation.h"
#include "element/c3d8r/C3D8RHyper53.h"
#include "element/tet4/Tet4LargeDeformation.h"

#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---- 求解控制参数 ----
constexpr int kMaxNewtonIterations = 30;
// ALM 外层增广循环上限 (augmented_lagrange 接触; 线性问题通常 1-2 次收敛)
constexpr int kMaxAlmOuter = 30;
constexpr double kForceTolerance = 1.0e-10;   // 残差力相对容差
// 超弹 (HYPER53) 校核要求: 单元应力是均值场应力与沙漏稳定化对消后的
// 微小平衡量 (T01c 横向应力 sigma11 ~ 41.9 出自 p 与 s_dev 各 ~3e6 的
// 对消, d(sigma11)/d(lambda1) ~ 6e7), Newton 停机过早会在应力输出上
// 放大为 O(10) 偏差。UEL 参考结果 (Abaqus/Standard 内) 收敛到
// delta_lambda ~ 1e-9 量级, 因此容差收紧到对应的水平。
constexpr double kAbsoluteForceTolerance = 1.0e-8; // 近零载荷下的残差力绝对容差
constexpr double kDispTolerance = 1.0e-9;     // 位移增量相对容差
constexpr double kMinTimeStep = 1.0e-5;       // 最小增量步长默认值 (未提供 *STATIC 数据行第 3 项时)
constexpr double kCutbackFactor = 0.25;       // 对应 UEL pnewdt = 0.25

struct ConstraintInfo {
    std::vector<char> is_constrained;  // 0/1 flags, size = ndof
    std::vector<double> value;         // SPC end-of-step prescribed value
    std::vector<entt::entity> curve;   // per-dof amplitude curve (null = linear ramp)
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
    info.curve.assign(static_cast<size_t>(ndof), entt::null);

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
                    info.curve[static_cast<size_t>(gi)] = spc.curve_entity;
                }
            }
        }
    }

    return info;
}

// t 时刻的外力向量 (节点力按曲线求值缩放; 表面压力无幅值时按 RAMP 缩放)
// u 给定时表面压力在对应位移构形上计算 (跟随载荷), 否则按参考构形 (死载荷)
static Eigen::VectorXd build_force_vector_at(entt::registry& registry, int ndof, double t,
                                             const Eigen::VectorXd* u = nullptr,
                                             std::vector<Eigen::Triplet<double>>* force_derivative = nullptr) {
    // step 末时间 (RAMP 幅值基准); 取首个带 EndTime 的分析实体
    double ramp_endtime = 0.0;
    for (auto [e, et] : registry.view<Component::EndTime>().each()) {
        ramp_endtime = et.value;
        break;
    }
    LoadSystem::reset_external_forces(registry);
    LoadSystem::apply_nodal_loads(registry, t);
    LoadSystem::apply_surface_pressures(registry, t, u != nullptr ? u->data() : nullptr,
                                        ramp_endtime, force_derivative);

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
    int geom_fail_uid = -1;   // 首个几何失败单元的 uid (诊断用)
    int geom_fail_count = 0;  // 几何失败单元总数 (诊断用)
};

/**
 * @brief 单元级并行计算结果 (阶段1输出, 阶段2串行装配)
 */
struct ElementCompute {
    bool valid = false;              // 该单元成功完成计算 (可装配/写 trial)
    bool geom_ok = true;             // 单元几何有效 (false -> cutback)
    bool elem_ok = true;             // 类型/材料/连接等检查通过
    std::string error;               // elem_ok=false 时的失败原因
    entt::entity entity{};
    Component::C3D8LGState trial_state{};
    std::array<double, 24> f_int{};
    std::array<int, 24> dof{};       // 全局 dof 索引; <0 表示该分量不计入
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
    const bool want_K = (K_global != nullptr && need_tangent);

    auto view = registry.view<Component::Connectivity, Component::ElementType>();

    // 收集单元实体 (view 迭代器不适合并行分块)
    std::vector<entt::entity> entities;
    entities.reserve(view.size_hint());
    for (auto entity : view) {
        entities.push_back(entity);
    }
    const int n_elem = static_cast<int>(entities.size());
    std::vector<ElementCompute> results(static_cast<size_t>(n_elem));

    // ---- 阶段1: 并行单元计算 ----
    // 固定分块: 块内容只取决于单元序号, 与线程调度无关 -> 结果可复现
    int nthreads = 1;
#if defined(_OPENMP)
    nthreads = omp_get_max_threads();
#endif
    const int nchunks = std::max(1, std::min(n_elem, nthreads * 4));
    const int chunk_size = (n_elem + nchunks - 1) / nchunks;
    std::vector<std::vector<AssemblySystem::Triplet>> chunk_triplets(
        static_cast<size_t>(nchunks));
    if (want_K) {
        const size_t per_chunk = (static_cast<size_t>(ndof) * 60) /
                                 static_cast<size_t>(nchunks) + 1;
        for (auto& buf : chunk_triplets) buf.reserve(per_chunk);
    }

#if defined(_OPENMP)
#pragma omp parallel num_threads(nthreads)
#endif
    {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int c = 0; c < nchunks; ++c) {
            auto& my_triplets = chunk_triplets[static_cast<size_t>(c)];
            const int begin = c * chunk_size;
            const int end = std::min(begin + chunk_size, n_elem);
            for (int idx = begin; idx < end; ++idx) {
                ElementCompute& out = results[static_cast<size_t>(idx)];
                const entt::entity entity = entities[static_cast<size_t>(idx)];

                // 单元类型
                const int type_id = registry.get<Component::ElementType>(entity).type_id;
                const bool is_tet4 = (type_id == 304);
                if (type_id != 308 && !is_tet4) {
                    out.elem_ok = false;
                    out.error = "NonlinearStatic: unsupported element type " +
                                std::to_string(type_id) +
                                " (nlgeom supports C3D8R/etype 308 and "
                                "C3D4/etype 304 only)";
                    continue;
                }

                // 材料 E/nu
                const int eid = registry.get<Component::ElementUid>(entity).value;
                if (eid < 0 || static_cast<size_t>(eid) >= topology.element_uid_to_material_map.size()) {
                    out.elem_ok = false;
                    out.error = "Element ID out of range";
                    continue;
                }
                const entt::entity mat_entity =
                    topology.element_uid_to_material_map[static_cast<size_t>(eid)];
                const bool is_hyper =
                    mat_entity != entt::null &&
                    registry.all_of<Component::ReducedPolynomialParams>(mat_entity);
                if (mat_entity == entt::null ||
                    (!is_hyper &&
                     !registry.all_of<Component::LinearElasticParams>(mat_entity))) {
                    out.elem_ok = false;
                    out.error = "Element " + std::to_string(eid) +
                                " has no LinearElasticParams/ReducedPolynomialParams material";
                    continue;
                }
                if (is_tet4 && is_hyper) {
                    out.elem_ok = false;
                    out.error = "Element " + std::to_string(eid) +
                                ": tet4 nlgeom supports LinearElasticParams only";
                    continue;
                }

                // 单元数据
                const auto& conn = registry.get<Component::Connectivity>(entity);
                const int nnode = is_tet4 ? 4 : 8;
                if (static_cast<int>(conn.nodes.size()) != nnode) {
                    out.elem_ok = false;
                    out.error = is_tet4
                        ? "C3D4 connectivity is not 4 nodes"
                        : "C3D8R connectivity is not 8 nodes";
                    continue;
                }
                std::array<double, 24> coords0{};
                std::array<double, 24> u_e{};
                std::array<double, 24> u_n_e{};
                std::array<int, 24> dof_g{};
                bool node_error = false;
                for (int a = 0; a < nnode; ++a) {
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
                        dof_g[3 * a + d] = g;
                        u_e[3 * a + d] = (g >= 0 && g < ndof) ? u_trial[g] : 0.0;
                        u_n_e[3 * a + d] = (g >= 0 && g < ndof) ? u_n[g] : 0.0;
                    }
                }
                if (node_error) {
                    out.elem_ok = false;
                    out.error = "Element node missing Position/DofMap entry";
                    continue;
                }
                if (is_tet4) {
                    // tet4 只用前 12 个 dof 槽位; 置 -1 防止相位2把零槽位
                    // 装配到全局 dof 0
                    for (int i = 12; i < 24; ++i) {
                        dof_g[static_cast<size_t>(i)] = -1;
                    }
                }

                // 单元状态 (无状态组件 = 首增量零状态)
                Component::C3D8LGState state_n;
                if (registry.all_of<Component::C3D8LGState>(entity)) {
                    state_n = registry.get<Component::C3D8LGState>(entity);
                }

                if (is_tet4) {
                    // Tet4 (C3D4) 大变形: 总 Lagrange + SVK 线弹性内核 (初版)
                    out.entity = entity;  // geom 失败也要携带 entity (诊断取 uid 用)
                    const auto& params =
                        registry.get<Component::LinearElasticParams>(mat_entity);
                    const auto tet_result = tet4_lg::compute_tet4_lg_element(
                        coords0.data(), u_e.data(), u_n_e.data(), state_n,
                        params.E, params.nu, need_tangent);
                    if (!tet_result.geom_ok) {
                        out.geom_ok = false;
                        continue;
                    }
                    std::copy(tet_result.f_int, tet_result.f_int + 12,
                              out.f_int.begin());
                    out.dof = dof_g;
                    out.trial_state = tet_result.trial;

                    if (want_K) {
                        for (int i = 0; i < 12; ++i) {
                            const int gi = dof_g[static_cast<size_t>(i)];
                            if (gi < 0 || gi >= ndof) continue;
                            for (int j = 0; j < 12; ++j) {
                                const double v = tet_result.ke[i * 12 + j];
                                if (std::abs(v) > 1.0e-15) {
                                    const int gj = dof_g[static_cast<size_t>(j)];
                                    if (gj >= 0 && gj < ndof) {
                                        my_triplets.emplace_back(gi, gj, v);
                                    }
                                }
                            }
                        }
                    }
                    out.valid = true;
                    continue;
                }

                if (is_hyper) {
                    // 超弹 (Reduced Polynomial N=1..3) 内核分支
                    // 参数标量化由独立材料内核 mat102_rpoly 负责
                    out.entity = entity;  // geom 失败也要携带 entity (诊断取 uid 用)
                    const auto& hp =
                        registry.get<Component::ReducedPolynomialParams>(mat_entity);
                    const auto mat = mat102_rpoly::make_scalars(hp);
                    const auto hyper_result = c3d8r_hyper53::compute_c3d8r_hyper53_element(
                        coords0.data(), u_e.data(), u_n_e.data(), state_n,
                        mat, /*invert_method=*/1, need_tangent);
                    if (!hyper_result.geom_ok) {
                        out.geom_ok = false;
                        continue;
                    }
                    std::copy(hyper_result.f_int, hyper_result.f_int + 24,
                              out.f_int.begin());
                    out.dof = dof_g;
                    out.trial_state = hyper_result.trial;
                    if (want_K) {
                        for (int i = 0; i < 24; ++i) {
                            const int gi = dof_g[static_cast<size_t>(i)];
                            if (gi < 0 || gi >= ndof) continue;
                            for (int j = 0; j < 24; ++j) {
                                const double v = hyper_result.ke[i * 24 + j];
                                if (std::abs(v) > 1.0e-15) {
                                    const int gj = dof_g[static_cast<size_t>(j)];
                                    if (gj >= 0 && gj < ndof) {
                                        my_triplets.emplace_back(gi, gj, v);
                                    }
                                }
                            }
                        }
                    }
                    out.valid = true;
                    continue;
                }

                const auto& params = registry.get<Component::LinearElasticParams>(mat_entity);
                const double E_mat = params.E;
                const double nu_mat = params.nu;
                out.entity = entity;  // geom 失败也要携带 entity (诊断取 uid 用)

                const auto lg_result = c3d8r_lg::compute_c3d8r_lg_element(
                    coords0.data(), u_e.data(), u_n_e.data(), state_n,
                    E_mat, nu_mat, /*invert_method=*/1, need_tangent);

                if (!lg_result.geom_ok) {
                    out.geom_ok = false;
                    continue;
                }

                std::copy(lg_result.f_int, lg_result.f_int + 24, out.f_int.begin());
                out.dof = dof_g;
                out.trial_state = lg_result.trial;

                // triplet 收集到本块私有缓冲 (无竞争)
                if (want_K) {
                    for (int i = 0; i < 24; ++i) {
                        const int gi = dof_g[static_cast<size_t>(i)];
                        if (gi < 0 || gi >= ndof) continue;
                        for (int j = 0; j < 24; ++j) {
                            const double v = lg_result.ke[i * 24 + j];
                            if (std::abs(v) > 1.0e-15) {
                                const int gj = dof_g[static_cast<size_t>(j)];
                                if (gj >= 0 && gj < ndof) {
                                    my_triplets.emplace_back(gi, gj, v);
                                }
                            }
                        }
                    }
                }
                out.valid = true;
            }
        }
    }

    // ---- 阶段2: 串行收尾 (保持与串行版本相同语义) ----
    // 失败统计与首错 (按单元序扫描, "首个失败"语义与串行版本一致)
    size_t skipped_count = 0;
    int first_elem_fail = -1;
    int first_geom_fail = -1;
    int geom_fail_count = 0;
    for (int idx = 0; idx < n_elem; ++idx) {
        const ElementCompute& r = results[static_cast<size_t>(idx)];
        if (!r.elem_ok) {
            ++skipped_count;
            if (first_elem_fail < 0) first_elem_fail = idx;
        } else if (!r.geom_ok) {
            ++geom_fail_count;
            if (first_geom_fail < 0) first_geom_fail = idx;
        }
    }
    if (first_elem_fail >= 0) {
        result.ok = false;
        result.first_error = results[static_cast<size_t>(first_elem_fail)].error;
    }
    if (first_geom_fail >= 0) {
        result.geom_ok = false;
        result.geom_fail_count = geom_fail_count;
        const auto uid_view = registry.view<Component::ElementUid>();
        result.geom_fail_uid = uid_view.get<Component::ElementUid>(
            results[static_cast<size_t>(first_geom_fail)].entity).value;
        return result;  // 触发 cutback (与串行版本一致, 不做装配)
    }
    if (skipped_count > 0) {
        spdlog::warn("NonlinearStatic: skipped {} of {} elements. First failure: {}",
                     skipped_count, n_elem, result.first_error);
    }

    // F_int 装配: 按单元顺序累加, 与串行版本求和顺序逐位一致
    for (int idx = 0; idx < n_elem; ++idx) {
        const ElementCompute& r = results[static_cast<size_t>(idx)];
        if (!r.valid) continue;
        for (int i = 0; i < 24; ++i) {
            const int gi = r.dof[static_cast<size_t>(i)];
            if (gi >= 0 && gi < ndof) F_int[gi] += r.f_int[static_cast<size_t>(i)];
        }
    }

    // 接触/绑定罚贡献: 残差计入内力 (约束反力), 切线为对称罚块。
    // 串行、按物化顺序迭代 -> 确定性 (P7)。
    if (K_global && need_tangent) {
        // 按块序合并 triplet (块内单元连续) -> 顺序与串行版本一致
        size_t total = 0;
        for (const auto& buf : chunk_triplets) total += buf.size();
        std::vector<AssemblySystem::Triplet> triplets;
        triplets.reserve(total);
        for (const auto& buf : chunk_triplets) {
            triplets.insert(triplets.end(), buf.begin(), buf.end());
        }
        if (!ImplicitContact::assemble_tie(registry, u_trial, &F_int, &triplets)) {
            result.ok = false;
            result.first_error = "Tie penalty assembly failed (missing TiePairCollection/DofMap)";
            return result;
        }
        if (!ImplicitContact::assemble_contact(registry, u_trial, &F_int, &triplets)) {
            result.ok = false;
            result.first_error = "Contact penalty assembly failed (missing ContactSurfaceCollection/DofMap)";
            return result;
        }
        if (!ImplicitMortarContact::assemble_mortar(registry, u_trial, &F_int, &triplets)) {
            result.ok = false;
            result.first_error = "Mortar contact assembly failed (missing MortarSurfaceCollection/DofMap)";
            return result;
        }
        K_global->resize(ndof, ndof);
        K_global->setFromTriplets(triplets.begin(), triplets.end());
        K_global->makeCompressed();
    }

    // 记录 trial 状态 (提交候选)
    if (write_trial) {
        for (int idx = 0; idx < n_elem; ++idx) {
            const ElementCompute& r = results[static_cast<size_t>(idx)];
            if (!r.valid) continue;
            registry.emplace_or_replace<Component::C3D8LGTrialState>(
                r.entity, Component::C3D8LGTrialState{r.trial_state, true});
        }
    }
    return result;
}

// 求解 K_ff δu = R_free, LDLT 失败回退 SparseLU; 返回 false 表示分解失败。
// mortar 接触和跟随压力切线可非对称; LDLT 只读下三角会静默对称化,
// 必须直接走 SparseLU。
static bool solve_reduced(const AssemblySystem::SparseMatrix& Kff,
                          const Eigen::VectorXd& rhs, Eigen::VectorXd& uf,
                          bool nonsymmetric = false) {
    if (!nonsymmetric) {
        Eigen::SimplicialLDLT<AssemblySystem::SparseMatrix> ldlt;
        ldlt.compute(Kff);
        if (ldlt.info() == Eigen::Success) {
            uf = ldlt.solve(rhs);
            if (ldlt.info() == Eigen::Success) return true;
        }
        // 诊断: LDLT 失败或解失败时输出对角统计 (零/负对角指示奇异源)
        {
            const auto diag = Kff.diagonal();
            long zero_diag = (diag.cwiseAbs().array() <= 1.0e-14).count();
            long neg_diag = (diag.array() < -1.0e-14).count();
            spdlog::warn("  solve diag: LDLT failed (info={}), Kff size={}, "
                         "zero/near-zero diag={}, negative diag={}, "
                         "diag min={:.3e}, max={:.3e}; falling back to LU",
                         static_cast<int>(ldlt.info()), Kff.rows(),
                         zero_diag, neg_diag,
                         diag.size() ? diag.minCoeff() : 0.0,
                         diag.size() ? diag.maxCoeff() : 0.0);
        }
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
        // Fixed total-displacement rows are objective only when the reference
        // slave position equals its weighted master position. Retained-gap
        // offset coefficients describe infinitesimal normal rotation, not the
        // finite change of the gap vector. Reject until the constraint and its
        // tangent use the current orientation. Check the reference geometry:
        // the overlap integration branch does not assemble offset coefficients.
        for (const auto& tie : registry.ctx().get<TieMortarCollection>().ties) {
            if (tie.rows.empty()) continue;
            const auto& origin = registry.get<Component::Position>(tie.rows.front().slave_node);
            double scale = 0.0;
            for (const auto& row : tie.rows) {
                for (auto node : row.master_nodes) {
                    const auto& p = registry.get<Component::Position>(node);
                    scale = std::max(scale, Eigen::Vector3d(
                        p.x - origin.x, p.y - origin.y, p.z - origin.z).norm());
                }
            }
            for (const auto& row : tie.rows) {
                const auto& s = registry.get<Component::Position>(row.slave_node);
                Eigen::Vector3d gap = Eigen::Vector3d::Zero();
                for (size_t i = 0; i < row.master_nodes.size(); ++i) {
                    const auto& m = registry.get<Component::Position>(row.master_nodes[i]);
                    const Eigen::Vector3d delta(m.x - s.x, m.y - s.y, m.z - s.z);
                    gap += row.weights[i] * delta;
                }
                // Relative to local interface size, allowing integration and
                // relocation roundoff for zero-gap / ADJUST=YES interfaces.
                if (gap.norm() > 1e-10 * scale) {
                    spdlog::error("NonlinearStatic: mortar tie {} retains a "
                                  "nonzero initial gap ({:.6g}); retained-gap "
                                  "NLGEOM ties (ADJUST=NO) are unsupported. "
                                  "Finite rotation requires a current-orientation "
                                  "gap constraint and consistent linearization. "
                                  "Use ADJUST=YES or coincident interfaces.",
                                  tie.ctid, gap.norm());
                    return false;
                }
            }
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

    // 4.2) Dual mortar tie elimination transform: the constraint rows are
    //      linear in the TOTAL displacement with weights frozen in the
    //      reference configuration (retained gaps rejected above), so every
    //      Newton iteration operates on the same constant transform:
    //        rhs = T^T R, K' = T^T K T, du = T dq
    //      with the retained unknowns being the non-slave free dofs.
    tiemortar::TieEliminationTransform tie_transform;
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
    }

    // 4.5) 帧输出设置 (与显式求解器一致: CLI 输出时写 .vtu 序列 + .pvd 集合,
    //      否则写 result/ 下的 legacy .vtk 帧序列)
    const bool has_cli_output = !data_context.cli_output_path.empty();
    const bool do_output = (data_context.output_entity != entt::null &&
                            registry.valid(data_context.output_entity));
    double output_interval = (endtime > 0.0 ? endtime / 10.0 : 1.0);
    if (do_output && registry.all_of<Component::OutputIntervalTime>(data_context.output_entity)) {
        output_interval = registry.get<Component::OutputIntervalTime>(data_context.output_entity).interval_time;
    }

    std::filesystem::path frame_dir = "result";
    std::string frame_stem = "static";
    const char* frame_ext = has_cli_output ? ".vtu" : ".vtk";
    std::filesystem::path cli_output_path;
    if (has_cli_output) {
        cli_output_path = data_context.cli_output_path;
        frame_dir = cli_output_path.parent_path().empty()
                        ? std::filesystem::path(".")
                        : cli_output_path.parent_path();
        frame_stem = cli_output_path.stem().string();
    }
    auto frame_path = [&frame_dir, &frame_stem, &frame_ext](int index) -> std::filesystem::path {
        std::ostringstream oss;
        oss << frame_stem << '_' << std::setfill('0') << std::setw(4) << index << frame_ext;
        return frame_dir / oss.str();
    };
    auto save_frame = [has_cli_output, &data_context](const std::filesystem::path& path, entt::entity output_entity) {
        if (has_cli_output)
            VtkExporter::save_xml(path.string(), data_context, output_entity);
        else
            VtkExporter::save(path.string(), data_context, output_entity);
    };

    // 帧导出后恢复 Position 到初始构型: 隐式求解以 "Position=x0 + 位移向量"
    // 为几何基准 (如 ImplicitContact 的试扰坐标 x0 + u), 循环内更新 Position
    // 仅用于导出, 不能污染后续增量的接触/载荷几何。
    auto restore_positions = [&]() {
        auto node_view = registry.view<Component::Position, Component::InitialPosition>();
        for (auto node_entity : node_view) {
            const auto& x0 = registry.get<Component::InitialPosition>(node_entity);
            auto& pos = registry.get<Component::Position>(node_entity);
            pos.x = x0.x0;
            pos.y = x0.y0;
            pos.z = x0.z0;
        }
    };

    // 位移写回 (帧输出与求解结束时共用)
    auto write_back_displacements = [&](const Eigen::VectorXd& u) {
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

            const double dx = (ix >= 0 && ix < ndof) ? u[ix] : 0.0;
            const double dy = (iy >= 0 && iy < ndof) ? u[iy] : 0.0;
            const double dz = (iz >= 0 && iz < ndof) ? u[iz] : 0.0;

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
    };

    int output_index = 0;
    double next_output_time = 0.0;
    std::vector<std::pair<double, std::string>> frame_records;
    if (do_output) {
        std::filesystem::create_directories(frame_dir);
        // 初始帧前写回零位移, 保证第 0 帧也输出 Displacement 字段 (与显式路径一致)
        write_back_displacements(Eigen::VectorXd::Zero(ndof));
        save_frame(frame_path(0), data_context.output_entity);
        next_output_time = output_interval;
        frame_records.emplace_back(0.0, frame_path(0).filename().string());
    }

    // 5) 载荷增量 + Newton 循环
    Eigen::VectorXd u_n = Eigen::VectorXd::Zero(ndof);      // 增量起点总位移
    double t = 0.0;
    double dt = dt_fixed;
    int increment = 0;
    int alm_outer = 0;  // 当前增量尝试内的 ALM 外层增广次数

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

            // 指定位移 (RAMP: 线性缩放; 有幅值曲线的约束按曲线求值)
            Eigen::VectorXd u_presc = Eigen::VectorXd::Zero(ndof);
            for (int i = 0; i < ndof; ++i) {
                if (cons.is_constrained[static_cast<size_t>(i)]) {
                    const entt::entity curve_e = cons.curve[static_cast<size_t>(i)];
                    const double scale = (curve_e != entt::null)
                        ? CurveSystem::evaluate_curve(registry, curve_e, t_new)
                        : lambda;
                    u_presc[i] = cons.value[static_cast<size_t>(i)] * scale;
                }
            }

            // Newton-Raphson
            Eigen::VectorXd u_trial = u_n;
            for (int i = 0; i < ndof; ++i) {
                if (cons.is_constrained[static_cast<size_t>(i)]) {
                    u_trial[i] = u_presc[i];
                }
            }
            if (has_mortar_tie) {
                // 约束线性于总位移且权重固定: prescribed 值随增量 RAMP 变化,
                // 重置后重施 slave 行, 保证 u_trial 精确位于约束流形上。
                tie_transform.enforce_rows(u_trial);
            }

            Eigen::VectorXd F_ext;

            bool converged = false;
            bool need_cutback = false;
            int iter = 0;
            double prev_residual = 1.0e300;  // 滞留检测用 (接触路径)
            // 全部自由度被约束时 (位移控制全给定) 无需求解, 也不需要切线
            // (mortar tie 路径的未知量为消元后的保留 dof)
            const bool need_tangent =
                has_mortar_tie ? (tie_transform.nretained() > 0) : (nfree > 0);
            for (iter = 1; iter <= kMaxNewtonIterations; ++iter) {
                std::vector<Eigen::Triplet<double>> force_derivative;
                F_ext = build_force_vector_at(registry, ndof, t_new, &u_trial,
                                              need_tangent ? &force_derivative : nullptr);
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
                    spdlog::warn("  geom diag: {} element(s) failed, first uid = {}, "
                                 "|u_trial|max = {:.3e}, increment t = {:.4e}",
                                 asm_result.geom_fail_count, asm_result.geom_fail_uid,
                                 u_trial.cwiseAbs().maxCoeff(), t_new);
                    spdlog::warn("  force diag: |F_ext|max = {:.3e}, |F_int|max = {:.3e}",
                                 F_ext.cwiseAbs().maxCoeff(), F_int.cwiseAbs().maxCoeff());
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
                    need_cutback = true;
                    break;
                }

                // 残差与缩减。位移控制时，约束自由度上的反力给出物理力尺度；
                // 若只看自由自由度，无外加节点力时会把 R=-F_int 除以自身。
                Eigen::VectorXd rhs(
                    has_mortar_tie ? tie_transform.nretained() : nfree);
                double force_scale = 0.0;
                for (int gi = 0; gi < ndof; ++gi) {
                    force_scale = std::max(force_scale, std::abs(F_ext[gi]));
                    force_scale = std::max(force_scale, std::abs(F_int[gi]));
                }
                if (has_mortar_tie) {
                    // 变换后残差 rhs = T^T (F_ext - F_int): slave 行残差按固定
                    // 权重折入 master 行 (约束变分形式)。F_int 已在完整
                    // u_trial (含约束位移与 slave 位移) 下算出, 约束列的贡献
                    // 天然包含在残差里。
                    rhs = tie_transform.apply_residual(F_ext - F_int);
                } else {
                    for (int fi = 0; fi < nfree; ++fi) {
                        const int gi = free_to_old[static_cast<size_t>(fi)];
                        rhs[fi] = F_ext[gi] - F_int[gi];
                    }
                }

                // 位移约束行贡献: u_trial 的约束值已在 u_presc 中, 直接取自由行
                // (K 只在自由行上有意义; 约束行的反力不参与收敛判定)
                Eigen::VectorXd du_free;
                if (need_tangent) {
                    // 自由度缩减: 自由行平衡方程为
                    //   R_f = F_ext_f - F_int_f(u_trial) = 0
                    // 其中 F_int 已由单元在完整 u_trial (含约束位移) 下算出,
                    // 因此约束列的贡献天然包含在残差里, Newton 线性化只需 K_ff.
                    if (!force_derivative.empty()) {
                        AssemblySystem::SparseMatrix D(ndof, ndof);
                        D.setFromTriplets(force_derivative.begin(), force_derivative.end());
                        K -= D;
                    }
                    bool linear_solve_ok = false;
                    if (has_mortar_tie) {
                        // Dual mortar tie (固定权线性约束, Puso 2004):
                        //   (T^T K T) dq = T^T R, du = T dq (slave 随动)
                        // T^T K T 一般非对称, 直接走 SparseLU。
                        const AssemblySystem::SparseMatrix Kt =
                            tie_transform.apply_tangent(K);
                        Eigen::VectorXd du_q;
                        linear_solve_ok = solve_reduced(Kt, rhs, du_q, true);
                        if (linear_solve_ok) {
                            du_free = tie_transform.recover_update(du_q);
                        }
                    } else {
                        const AssemblySystem::SparseMatrix Kff =
                            reduce_to_free(K, old_to_free, nfree);
                        linear_solve_ok = solve_reduced(Kff, rhs, du_free,
                                                        has_mortar_contact ||
                                                            !force_derivative.empty());
                    }
                    if (!linear_solve_ok) {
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
                if (has_mortar_tie) {
                    // 变换后残差按保留行取范数; du 与 u 的尺度含随动 slave dof
                    for (int qi = 0; qi < tie_transform.nretained(); ++qi) {
                        residual_norm = std::max(residual_norm, std::abs(rhs[qi]));
                    }
                    for (int gi = 0; gi < ndof; ++gi) {
                        if (cons.is_constrained[static_cast<size_t>(gi)]) {
                            continue;
                        }
                        du_norm = std::max(du_norm, std::abs(du_free[gi]));
                        u_scale = std::max(u_scale, std::abs(u_trial[gi]));
                    }
                } else {
                    for (int fi = 0; fi < nfree; ++fi) {
                        residual_norm = std::max(residual_norm, std::abs(rhs[fi]));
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
                        ? 1.0e-6 + 1.0e-4 * force_scale
                        : kAbsoluteForceTolerance + kForceTolerance * force_scale;
                const double force_ratio = force_scale > 0.0 ? residual_norm / force_scale : 0.0;
                const double disp_ratio = du_norm / std::max(u_scale, 1.0e-8);
                spdlog::debug("  Newton iter {}: |R|/|F| = {:.3e}, |du|/|u| = {:.3e}",
                              iter, force_ratio, disp_ratio);

                const double disp_tolerance =
                    has_general_contact ? 1.0e-6 : kDispTolerance;
                // 滞留检测 (仅接触路径): 切线在沙漏主导模态上的近似使 Newton
                // 进入等幅振荡而非收敛; 残差已低于判据且不再下降 (≥90% 上次
                // 值) 时接受当前状态 (残差水平 ~1e-5 相对, 远低于验收容差)。
                const bool residual_stagnated =
                    has_general_contact && residual_norm > 0.9 * prev_residual;
                prev_residual = residual_norm;
                if (iter >= 1 && residual_norm <= force_threshold &&
                    (disp_ratio < disp_tolerance || residual_stagnated)) {
                    if (disp_ratio >= disp_tolerance) {
                        spdlog::info("  Newton stagnated at contact residual floor "
                                     "(|R|/|F| = {:.3e}); accepting state.",
                                     force_ratio);
                    }
                    converged = true;
                    break;
                }

                // 未收敛: 应用位移增量进入下一迭代
                if (has_mortar_tie) {
                    // du_free = T dq 已含 slave 分量 (du_s = sum W du_m),
                    // prescribed dof 上为零, 约束流形保持精确满足
                    for (int gi = 0; gi < ndof; ++gi) {
                        u_trial[gi] += du_free[gi];
                    }
                } else {
                    for (int fi = 0; fi < nfree; ++fi) {
                        u_trial[free_to_old[static_cast<size_t>(fi)]] += du_free[fi];
                    }
                }
            }

            if (need_cutback) {
                dt_try *= kCutbackFactor;
                alm_outer = 0;  // 新的步长尝试重新计外层
                continue;
            }
            if (!converged) {
                spdlog::warn("NonlinearStatic: increment {} did not converge in {} iterations, cutting back.",
                             increment, kMaxNewtonIterations);
                dt_try *= kCutbackFactor;
                alm_outer = 0;
                continue;
            }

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
            if (do_output && t >= next_output_time - 1.0e-12) {
                ++output_index;
                write_back_displacements(u_n);
                save_frame(frame_path(output_index), data_context.output_entity);
                restore_positions();
                next_output_time += output_interval;
                frame_records.emplace_back(t, frame_path(output_index).filename().string());
            }
        }
    }

    // 兜底: endtime 未落在输出网格上时补一帧最终状态
    if (do_output && (frame_records.empty() ||
                      frame_records.back().first < t - 1.0e-12)) {
        ++output_index;
        write_back_displacements(u_n);
        save_frame(frame_path(output_index), data_context.output_entity);
        frame_records.emplace_back(t, frame_path(output_index).filename().string());
    }

    // PVD 时间序列集合 (有 CLI 输出时), 与显式求解器一致
    if (has_cli_output && !frame_records.empty()) {
        std::filesystem::path pvd_path = cli_output_path;
        pvd_path.replace_extension(".pvd");
        std::ofstream pvd(pvd_path);
        if (pvd.is_open()) {
            pvd << "<?xml version=\"1.0\"?>\n";
            pvd << "<VTKFile type=\"Collection\" version=\"0.1\">\n";
            pvd << "  <Collection>\n";
            for (const auto& [frame_time, frame_name] : frame_records) {
                pvd << "    <DataSet timestep=\"" << frame_time
                    << "\" part=\"0\" file=\"" << frame_name << "\"/>\n";
            }
            pvd << "  </Collection>\n";
            pvd << "</VTKFile>\n";
            spdlog::info("Wrote VTK time series collection: {}", pvd_path.string());
        } else {
            spdlog::warn("Failed to write PVD collection: {}", pvd_path.string());
        }
    }

    // 6) 接触诊断 CSV (命令行指定 --output-csv 且存在接触时)
    if ((has_general_contact || has_mortar_contact) &&
        !data_context.cli_output_csv_prefix.empty() &&
        registry.ctx().contains<ContactHistory>()) {
        const auto& history = registry.ctx().get<ContactHistory>();
        CsvExporter::write_contact_csv(data_context.cli_output_csv_prefix + "_contact.csv",
                                       history.rows);
    }

    // 7) 位移写回 (复用帧输出共用的 lambda)
    spdlog::info("Writing displacements back to registry...");
    write_back_displacements(u_n);

    spdlog::info("Nonlinear static solver completed.");
    return true;
}
