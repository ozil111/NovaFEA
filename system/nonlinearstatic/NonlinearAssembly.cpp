// NonlinearAssembly.cpp
// Nonlinear static (NLGEOM) element/tie/contact assembly
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#include "NonlinearAssembly.h"

#include <spdlog/spdlog.h>
#include "assemble/AssemblySystem.h"
#include "components/mesh_components.h"
#include "components/material_components.h"
#include "components/property_components.h"
#include "components/element_state_components.h"
#include "dof/DofNumberingSystem.h"
#include "mesh/TopologySystems.h"
#include "contact/ImplicitContact.h"
#include "contact/ImplicitMortarContact.h"
#include "element/c3d8/C3D8LargeDeformation.h"
#include "element/c3d8/C3D8Hyperelastic.h"
#include "element/c3d8i/C3D8ILargeDeformation.h"
#include "element/c3d8r/C3D8RLargeDeformation.h"
#include "element/c3d8r/C3D8RHyper53.h"
#include "element/tet4/Tet4HughesWinget.h"
#include "element/tet4/Tet4HyperfoamMaterial.h"
#include "element/tet4/Tet4TL.h"
#include "element/tet4/Tet4UL.h"
#include "element/tet10/Tet10LargeDeformation.h"
#include "element/hex20/Hex20LargeDeformation.h"
#include "element/ElementFailure.h"
#include "element/FormulationRegistry.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace nonlinearstatic {

namespace {
// 分块 triplet 缓冲的链式前向迭代器：把多个 chunk 的 triplet 串成单一
// 序列（块序 = chunk 索引序，块内 = 追加序），供 setFromTriplets 直接
// 消费，免物理合并拷贝。序列与逐块 insert 合并的结果完全一致。
class ChunkedTripletIt {
public:
    using value_type = AssemblySystem::Triplet;
    using reference = const value_type&;
    using pointer = const value_type*;
    using iterator_category = std::forward_iterator_tag;
    using difference_type = std::ptrdiff_t;

    ChunkedTripletIt(const std::vector<std::vector<value_type>>& bufs,
                     size_t buf_idx, size_t elem_idx)
        : bufs_(&bufs), bi_(buf_idx), ei_(elem_idx) {
        skip_empty();
    }

    reference operator*() const { return (*bufs_)[bi_][ei_]; }
    pointer operator->() const { return &(*bufs_)[bi_][ei_]; }

    ChunkedTripletIt& operator++() {
        ++ei_;
        skip_empty();
        return *this;
    }

    bool operator==(const ChunkedTripletIt& other) const {
        return bi_ == other.bi_ && ei_ == other.ei_;
    }
    bool operator!=(const ChunkedTripletIt& other) const {
        return !(*this == other);
    }

private:
    void skip_empty() {
        while (bi_ < bufs_->size() && ei_ >= (*bufs_)[bi_].size()) {
            ++bi_;
            ei_ = 0;
        }
    }
    const std::vector<std::vector<value_type>>* bufs_;
    size_t bi_;
    size_t ei_;
};
// 单元公式身份由准备阶段绑定（SolvePlan）；此处的活动只是读取绑定结果。
// 无 plan 时（显式求解器、直接调用内核的单测）回退到 Component::
// ElementFormulation → 旧 IntegrationPoints 推导路径。
}  // namespace

/**
 * @brief 单元级并行计算结果 (阶段1输出, 阶段2串行装配)
 */
struct ElementCompute {
    bool valid = false;              // 该单元成功完成计算 (可装配/写 trial)
    bool eval_ok = true;             // 单元求值有效 (false -> 按 evaluation_failure 处置)
    element::ElementFailure evaluation_failure;
    const char* formulation_name = nullptr;
    bool elem_ok = true;             // 类型/材料/连接等检查通过
    std::string error;               // elem_ok=false 时的失败原因
    entt::entity entity{};
    int uid = -1;                    // 稳定单元标识 (状态层键)
    Component::C3D8LGState trial_state{};
    bool full_lg = false;            // C3D8 全积分内核: 写 full_trial_state 而非 trial_state
    Component::C3D8FullLGState full_trial_state{};  // 8 IP trial 状态 (full_lg)
    bool incomp_lg = false;          // C3D8I 内核: 写 incomp_trial_state
    Component::C3D8ILGState incomp_trial_state{};  // 8 IP + 累计 F̄ (incomp_lg)
    bool tet10_lg = false;           // C3D10 内核: 写 tet10_trial_state
    Component::C3D10LGState tet10_trial_state{};  // 4 IP trial 状态 (tet10_lg)
    bool hex20_lg = false;           // C3D20 内核: 写 hex20_trial_state
    Component::C3D20LGState hex20_trial_state{};  // 27 IP trial 状态 (hex20_lg)
    std::array<double, 60> f_int{};  // 60 = Hex20 的 20 节点 × 3 分量 (其余内核用前 12/24/30)
    std::array<int, 60> dof{};       // 全局 dof 索引; <0 表示该分量不计入
};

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
    element::GeometryStressSource geometry_stress
) {
    AssembleResult result;
    const prepare::SolvePlan* plan = prepare::plan(registry);
    if (plan == nullptr) {
        throw std::runtime_error(
            "NonlinearAssembly: no prepared solve plan; the discrete problem must "
            "be prepared before assembling the nonlinear residual/tangent.");
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();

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

                // 公式身份与材料/内核: 准备阶段已绑定 (SolvePlan::ElementBinding)。
                const int type_id = registry.get<Component::ElementType>(entity).type_id;
                const prepare::ElementBinding* bound = plan->binding(entity);
                if (bound == nullptr) {
                    out.elem_ok = false;
                    out.error = "element " + std::to_string(type_id) +
                                " is not bound in the prepared solve plan";
                    continue;
                }
                const formulation::Definition* definition = bound->definition;

                // 材料与内核: 准备阶段已绑定 (SolvePlan::ElementBinding)。
                const int eid = registry.get<Component::ElementUid>(entity).value;
                out.uid = eid;
                const entt::entity mat_entity = bound->material.material;
                const prepare::MaterialLaw law = bound->material.law;
                const formulation::NonlinearKernel kernel = bound->nonlinear_kernel;
                const bool law_present =
                    mat_entity != entt::null &&
                    ((law == prepare::MaterialLaw::LinearElastic &&
                      registry.all_of<Component::LinearElasticParams>(mat_entity)) ||
                     (law == prepare::MaterialLaw::ReducedPolynomial &&
                      registry.all_of<Component::ReducedPolynomialParams>(mat_entity)) ||
                     (law == prepare::MaterialLaw::Hyperfoam &&
                      registry.all_of<Component::HyperfoamParams>(mat_entity)));
                if (!law_present) {
                    out.elem_ok = false;
                    out.error = "Element " + std::to_string(eid) +
                                " has no material component matching the bound constitutive law";
                    continue;
                }

                if (law == prepare::MaterialLaw::ReducedPolynomial &&
                    kernel != formulation::NonlinearKernel::C3D8RHyperelastic &&
                    kernel != formulation::NonlinearKernel::C3D8FullHyperelastic) {
                    out.elem_ok = false;
                    out.error = "Element " + std::to_string(eid) + " (formulation '" +
                                definition->name +
                                "'): a hyperelastic material requires the C3D8R or C3D8 formulation";
                    continue;
                }
                if (kernel == formulation::NonlinearKernel::None) {
                    out.elem_ok = false;
                    out.error = "Element " + std::to_string(eid) + " (formulation '" +
                                definition->name + "'): no nonlinear residual/tangent kernel";
                    continue;
                }
                out.entity = entity;
                out.formulation_name = definition->name;
                const bool is_tet10 =
                    (kernel == formulation::NonlinearKernel::Tet10LinearElastic);
                const bool is_hex20 =
                    (kernel == formulation::NonlinearKernel::Hex20LinearElastic);
                // 几何切线应力来源请求只传给准备阶段声明支持该选择的内核;
                // 其余内核沿用自身的切线规则 (解析均值场切线 / FD 切线)。
                const element::GeometryStressSource kernel_geometry_stress =
                    bound->geometry_stress_source_supported
                        ? geometry_stress
                        : element::GeometryStressSource::TrialStress;

                // 单元数据
                const auto& conn = registry.get<Component::Connectivity>(entity);
                const int nnode = definition->nodes;
                if (static_cast<int>(conn.nodes.size()) != nnode) {
                    out.elem_ok = false;
                    out.error = "Element " + std::to_string(eid) + " (formulation '" +
                                definition->name + "') connectivity is not " +
                                std::to_string(nnode) + " nodes";
                    continue;
                }
                std::array<double, 60> coords0{};
                std::array<double, 60> u_e{};
                std::array<double, 60> u_n_e{};
                std::array<int, 60> dof_g{};
                bool node_error = false;
                for (int a = 0; a < nnode; ++a) {
                    const entt::entity n = conn.nodes[static_cast<size_t>(a)];
                    const int base = dof_map.get_dof_index(n, 0);
                    if (!registry.all_of<Component::Position>(n) || base < 0) {
                        node_error = true;
                        break;
                    }
                    const auto& p = registry.get<Component::Position>(n);
                    // Position 就是参考构形: 求解器不写它, 当前构形由 u_trial 派生。
                    coords0[3 * a + 0] = p.x;
                    coords0[3 * a + 1] = p.y;
                    coords0[3 * a + 2] = p.z;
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
                // 未使用的 dof 槽位 (nnode*3 之后) 置 -1, 防止相位2把零槽位
                // 装配到全局 dof 0 (tet4 用 12 个槽位, hex8 用 24 个, tet10 用 30 个,
                // hex20 用 60 个)。
                for (int i = 3 * nnode; i < 60; ++i) {
                    dof_g[static_cast<size_t>(i)] = -1;
                }

                // 单元状态 (无历史 = 首增量零状态)。历史来自状态层的已接受
                // 状态，按稳定单元标识读取 (docs/state.md)。
                const auto* history = accepted.element(eid);
                const auto* reduced_history = std::get_if<Component::C3D8LGState>(history);
                const auto* full_history = std::get_if<Component::C3D8FullLGState>(history);
                const auto* incomp_history = std::get_if<Component::C3D8ILGState>(history);
                const auto* tet10_history = std::get_if<Component::C3D10LGState>(history);
                const auto* hex20_history = std::get_if<Component::C3D20LGState>(history);
                const bool matches =
                    (kernel == formulation::NonlinearKernel::C3D8Full ||
                     kernel == formulation::NonlinearKernel::C3D8FullHyperelastic ||
                     kernel == formulation::NonlinearKernel::C3D8FullHyperfoam) ? full_history != nullptr :
                    kernel == formulation::NonlinearKernel::C3D8ILinearElastic ? incomp_history != nullptr :
                    kernel == formulation::NonlinearKernel::Tet10LinearElastic ? tet10_history != nullptr :
                    kernel == formulation::NonlinearKernel::Hex20LinearElastic ? hex20_history != nullptr :
                    reduced_history != nullptr;
                if (history && !matches) {
                    out.elem_ok = false;
                    out.error = "Element " + std::to_string(eid) + " (formulation '" +
                                definition->name + "'): incompatible history type";
                    continue;
                }
                Component::C3D8LGState state_n;
                if (reduced_history != nullptr) {
                    state_n = *reduced_history;
                }

                if (kernel == formulation::NonlinearKernel::Tet4UL ||
                    kernel == formulation::NonlinearKernel::Tet4TL) {
                    // C3D4 kinematic operator bound by preparation: UL with the
                    // Hughes-Winget Cauchy update, or TL with the bound
                    // total-Lagrange constitutive update.
                    out.entity = entity;  // geom 失败也要携带 entity (诊断取 uid 用)
                    tet4_lg::Tet4LGElementResult tet_result;
                    if (kernel == formulation::NonlinearKernel::Tet4UL) {
                        const auto& params =
                            registry.get<Component::LinearElasticParams>(mat_entity);
                        const tet4_hw::HughesWingetUpdate update(
                            coords0.data(), u_n_e.data(), state_n, params.E, params.nu);
                        tet_result = tet4_ul::compute_tet4_ul_element(
                            coords0.data(), u_e.data(), u_n_e.data(), update,
                            need_tangent);
                    } else {
                        const auto& params =
                            registry.get<Component::HyperfoamParams>(mat_entity);
                        const tet4_hyperfoam::HyperfoamMaterial model(params);
                        tet_result = tet4_tl::compute_tet4_tl_element(
                            coords0.data(), u_e.data(), model, need_tangent);
                    }
                    if (!tet_result.eval_ok) {
                        out.eval_ok = false;
                        out.evaluation_failure = tet_result.evaluation_failure;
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

                if (is_tet10) {
                    // C3D10 (二阶四面体) 大变形: 4 高斯点 HW 中点增量 + 逐 IP 历史
                    out.entity = entity;  // geom 失败也要携带 entity (诊断取 uid 用)
                    Component::C3D10LGState tet10_state_n;
                    if (tet10_history != nullptr) {
                        tet10_state_n = *tet10_history;
                    }
                    const auto& params =
                        registry.get<Component::LinearElasticParams>(mat_entity);
                    const auto tet10_result = tet10_lg::compute_tet10_lg_element(
                        coords0.data(), u_e.data(), u_n_e.data(), tet10_state_n,
                        params.E, params.nu, need_tangent,
                        kernel_geometry_stress);
                    if (!tet10_result.eval_ok) {
                        out.eval_ok = false;
                        out.evaluation_failure = tet10_result.evaluation_failure;
                        continue;
                    }
                    std::copy(tet10_result.f_int, tet10_result.f_int + 30,
                              out.f_int.begin());
                    out.dof = dof_g;
                    out.tet10_trial_state = tet10_result.trial;
                    out.tet10_lg = true;

                    if (want_K) {
                        for (int i = 0; i < 30; ++i) {
                            const int gi = dof_g[static_cast<size_t>(i)];
                            if (gi < 0 || gi >= ndof) continue;
                            for (int j = 0; j < 30; ++j) {
                                const double v = tet10_result.ke[i * 30 + j];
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

                if (is_hex20) {
                    // C3D20 (二阶六面体) 大变形: 27 高斯点 HW 中点增量 + 逐 IP 历史
                    out.entity = entity;  // geom 失败也要携带 entity (诊断取 uid 用)
                    Component::C3D20LGState hex20_state_n;
                    if (hex20_history != nullptr) {
                        hex20_state_n = *hex20_history;
                    }
                    const auto& params =
                        registry.get<Component::LinearElasticParams>(mat_entity);
                    const auto hex20_result = hex20_lg::compute_hex20_lg_element(
                        coords0.data(), u_e.data(), u_n_e.data(), hex20_state_n,
                        params.E, params.nu, need_tangent,
                        kernel_geometry_stress);
                    if (!hex20_result.eval_ok) {
                        out.eval_ok = false;
                        out.evaluation_failure = hex20_result.evaluation_failure;
                        continue;
                    }
                    std::copy(hex20_result.f_int, hex20_result.f_int + 60,
                              out.f_int.begin());
                    out.dof = dof_g;
                    out.hex20_trial_state = hex20_result.trial;
                    out.hex20_lg = true;

                    if (want_K) {
                        for (int i = 0; i < 60; ++i) {
                            const int gi = dof_g[static_cast<size_t>(i)];
                            if (gi < 0 || gi >= ndof) continue;
                            for (int j = 0; j < 60; ++j) {
                                const double v = hex20_result.ke[i * 60 + j];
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

                if (kernel == formulation::NonlinearKernel::C3D8RHyperfoam) {
                    // Hyperfoam 首版接入：总拉格朗日单点均值场 + 稳定化
                    out.entity = entity;
                    const auto& hf =
                        registry.get<Component::HyperfoamParams>(mat_entity);
                    const auto hf_result =
                        c3d8r_hyper53::compute_c3d8r_hyperfoam_element(
                            coords0.data(), u_e.data(), u_n_e.data(), state_n,
                            hf, /*invert_method=*/1, need_tangent);
                    if (!hf_result.eval_ok) {
                        out.eval_ok = false;
                        out.evaluation_failure = hf_result.evaluation_failure;
                        continue;
                    }
                    std::copy(hf_result.f_int, hf_result.f_int + 24,
                              out.f_int.begin());
                    out.dof = dof_g;
                    out.trial_state = hf_result.trial;
                    if (want_K) {
                        for (int i = 0; i < 24; ++i) {
                            const int gi = dof_g[static_cast<size_t>(i)];
                            if (gi < 0 || gi >= ndof) continue;
                            for (int j = 0; j < 24; ++j) {
                                const double v = hf_result.ke[i * 24 + j];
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

                if (kernel == formulation::NonlinearKernel::C3D8RHyperelastic) {
                    // 超弹 (Reduced Polynomial N=1..3) 内核分支
                    // 参数标量化由独立材料内核 mat102_rpoly 负责
                    out.entity = entity;  // geom 失败也要携带 entity (诊断取 uid 用)
                    const auto& hp =
                        registry.get<Component::ReducedPolynomialParams>(mat_entity);
                    const auto mat = mat102_rpoly::make_scalars(hp);
                    const auto hyper_result = c3d8r_hyper53::compute_c3d8r_hyper53_element(
                        coords0.data(), u_e.data(), u_n_e.data(), state_n,
                        mat, /*invert_method=*/1, need_tangent);
                    if (!hyper_result.eval_ok) {
                        out.eval_ok = false;
                        out.evaluation_failure = hyper_result.evaluation_failure;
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

                if (kernel == formulation::NonlinearKernel::C3D8FullHyperelastic) {
                    // C3D8 全积分超弹 (Reduced Polynomial) 内核分支
                    out.entity = entity;
                    const auto& hp =
                        registry.get<Component::ReducedPolynomialParams>(mat_entity);
                    const auto hyper_result =
                        c3d8_hyper::compute_c3d8_hyperelastic_element(
                            coords0.data(), u_e.data(), hp, need_tangent);
                    if (!hyper_result.eval_ok) {
                        out.eval_ok = false;
                        out.evaluation_failure = hyper_result.evaluation_failure;
                        continue;
                    }
                    std::copy(hyper_result.f_int, hyper_result.f_int + 24,
                              out.f_int.begin());
                    out.dof = dof_g;
                    out.full_trial_state = hyper_result.trial;
                    out.full_lg = true;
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

                if (kernel == formulation::NonlinearKernel::C3D8FullHyperfoam) {
                    // C3D8 全积分超弹 (Hyperfoam) 内核分支
                    out.entity = entity;
                    const auto& hf =
                        registry.get<Component::HyperfoamParams>(mat_entity);
                    const auto hf_result =
                        c3d8_hyper::compute_c3d8_hyperfoam_element(
                            coords0.data(), u_e.data(), hf, need_tangent);
                    if (!hf_result.eval_ok) {
                        out.eval_ok = false;
                        out.evaluation_failure = hf_result.evaluation_failure;
                        continue;
                    }
                    std::copy(hf_result.f_int, hf_result.f_int + 24,
                              out.f_int.begin());
                    out.dof = dof_g;
                    out.full_trial_state = hf_result.trial;
                    out.full_lg = true;
                    if (want_K) {
                        for (int i = 0; i < 24; ++i) {
                            const int gi = dof_g[static_cast<size_t>(i)];
                            if (gi < 0 || gi >= ndof) continue;
                            for (int j = 0; j < 24; ++j) {
                                const double v = hf_result.ke[i * 24 + j];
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

                // C3D8 全积分公式大变形: 8 高斯点内核, 逐 IP 独立应力/LE 历史
                // (LG 套件 gap#1); C3D8R 单点内核路径保持冻结。
                if (kernel == formulation::NonlinearKernel::C3D8Full) {
                    Component::C3D8FullLGState full_state_n;
                    if (full_history != nullptr) {
                        full_state_n = *full_history;
                    }
                    const auto flg_result = c3d8_lg::compute_c3d8_lg_element(
                        coords0.data(), u_e.data(), u_n_e.data(), full_state_n,
                        E_mat, nu_mat, need_tangent, kernel_geometry_stress);
                    if (!flg_result.eval_ok) {
                        out.eval_ok = false;
                        out.evaluation_failure = flg_result.evaluation_failure;
                        continue;
                    }
                    std::copy(flg_result.f_int, flg_result.f_int + 24,
                              out.f_int.begin());
                    out.dof = dof_g;
                    out.full_trial_state = flg_result.trial;
                    out.full_lg = true;
                    if (want_K) {
                        for (int i = 0; i < 24; ++i) {
                            const int gi = dof_g[static_cast<size_t>(i)];
                            if (gi < 0 || gi >= ndof) continue;
                            for (int j = 0; j < 24; ++j) {
                                const double v = flg_result.ke[i * 24 + j];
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

                // C3D8I 公式大变形: 8 高斯点 + 当前构形不相容模式 (13 个
                // 内部自由度在内核内逐次求值凝聚)。历史载体是 C3D8ILGState:
                // 除逐 IP 应力外还保存累计总变形梯度 F̄（含不相容模式），
                // LE 输出由它得到。
                if (kernel == formulation::NonlinearKernel::C3D8ILinearElastic) {
                    Component::C3D8ILGState incomp_state_n;
                    if (incomp_history != nullptr) {
                        incomp_state_n = *incomp_history;
                    }
                    const auto ilg_result = c3d8i_lg::compute_c3d8i_lg_element(
                        coords0.data(), u_e.data(), u_n_e.data(), incomp_state_n,
                        E_mat, nu_mat, need_tangent, kernel_geometry_stress);
                    if (!ilg_result.eval_ok) {
                        out.eval_ok = false;
                        out.evaluation_failure = ilg_result.evaluation_failure;
                        continue;
                    }
                    std::copy(ilg_result.f_int, ilg_result.f_int + 24,
                              out.f_int.begin());
                    out.dof = dof_g;
                    out.incomp_trial_state = ilg_result.trial;
                    out.incomp_lg = true;
                    if (want_K) {
                        for (int i = 0; i < 24; ++i) {
                            const int gi = dof_g[static_cast<size_t>(i)];
                            if (gi < 0 || gi >= ndof) continue;
                            for (int j = 0; j < 24; ++j) {
                                const double v = ilg_result.ke[i * 24 + j];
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

                const auto lg_result = c3d8r_lg::compute_c3d8r_lg_element(
                    coords0.data(), u_e.data(), u_n_e.data(), state_n,
                    E_mat, nu_mat, /*invert_method=*/1, need_tangent,
                    kernel_geometry_stress);

                if (!lg_result.eval_ok) {
                    out.eval_ok = false;
                    out.evaluation_failure = lg_result.evaluation_failure;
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
    int first_fail_fatal = -1;
    int first_fail_retryable = -1;
    int fail_count = 0;
    bool fail_fatal = false;
    for (int idx = 0; idx < n_elem; ++idx) {
        const ElementCompute& r = results[static_cast<size_t>(idx)];
        if (!r.elem_ok) {
            ++skipped_count;
            if (first_elem_fail < 0) first_elem_fail = idx;
        } else if (!r.eval_ok) {
            ++fail_count;
            if (r.evaluation_failure.fatal()) {
                fail_fatal = true;
                if (first_fail_fatal < 0) first_fail_fatal = idx;
            } else if (first_fail_retryable < 0) {
                first_fail_retryable = idx;
            }
        }
    }
    if (first_elem_fail >= 0) {
        result.ok = false;
        result.first_error = results[static_cast<size_t>(first_elem_fail)].error;
    }
    if (fail_count > 0) {
        result.eval_ok = false;
        result.fail_count = fail_count;
        result.fail_fatal = fail_fatal;
        // 优先报告首个 fatal 失败；否则报告首个可缩步失败。
        const int report_idx = first_fail_fatal >= 0 ? first_fail_fatal
                                                     : first_fail_retryable;
        const auto uid_view = registry.view<Component::ElementUid>();
        const ElementCompute& sample = results[static_cast<size_t>(report_idx)];
        result.fail_uid = uid_view.get<Component::ElementUid>(sample.entity).value;
        result.fail_kind = sample.evaluation_failure.kind;
        const std::string formulation =
            sample.formulation_name != nullptr ? sample.formulation_name : "unknown";
        result.fail_detail =
            "element " + std::to_string(result.fail_uid) +
            " (formulation '" + formulation + "'): " +
            element::describe_failure(sample.evaluation_failure);
        return result;  // 触发 cutback/fatal (与串行版本一致, 不做装配)
    }
    if (skipped_count > 0) {
        spdlog::warn("NonlinearStatic: skipped {} of {} elements. First failure: {}",
                     skipped_count, n_elem, result.first_error);
        return result;  // A failed element invalidates the entire assembly.
    }

    // F_int 装配: 按单元顺序累加, 与串行版本求和顺序逐位一致
    for (int idx = 0; idx < n_elem; ++idx) {
        const ElementCompute& r = results[static_cast<size_t>(idx)];
        if (!r.valid) continue;
        for (int i = 0; i < 60; ++i) {
            const int gi = r.dof[static_cast<size_t>(i)];
            if (gi >= 0 && gi < ndof) {
                F_int[gi] += r.f_int[static_cast<size_t>(i)];
                // 空间平均力统计: 每个单元在每个节点自由度上施加的力分量
                result.element_flux_abs_sum +=
                    std::abs(r.f_int[static_cast<size_t>(i)]);
                ++result.element_flux_count;
            }
        }
    }

    // 接触/绑定罚贡献: 残差计入内力 (约束反力), 切线为对称罚块。
    // 串行、按物化顺序迭代 -> 确定性 (P7)。
    if (K_global && need_tangent) {
        // 元素 triplet 经分块链式视图直接喂 setFromTriplets，免除每迭代
        // ~7.4M triplet（数百 MB）的串行合并拷贝与分配；迭代序列与
        // 原先"逐块 insert 合并"完全一致 -> 数值结果逐位不变。
        K_global->resize(ndof, ndof);
        K_global->setFromTriplets(ChunkedTripletIt(chunk_triplets, 0, 0),
                                  ChunkedTripletIt(chunk_triplets,
                                                   chunk_triplets.size(), 0));
        // 接触/绑定/mortar 贡献单独建小矩阵后 +=（元素值先求和、罚项后加，
        // 与原"合并后单序列 setFromTriplets"的重复项求和顺序一致）。
        std::vector<AssemblySystem::Triplet> extra;
        if (!ImplicitContact::assemble_tie(registry, u_trial, &F_int, &extra)) {
            result.ok = false;
            result.first_error = "Tie penalty assembly failed (missing TiePairCollection/DofMap)";
            return result;
        }
        if (!ImplicitContact::assemble_contact(registry, trial != nullptr
                                                          ? trial->contact
                                                          : accepted.contact,
                                               u_trial, &F_int, &extra)) {
            result.ok = false;
            result.first_error = "Contact penalty assembly failed (missing ContactSurfaceCollection/DofMap)";
            return result;
        }
        if (!ImplicitMortarContact::assemble_mortar(registry, trial != nullptr
                                                               ? trial->mortar
                                                               : accepted.mortar,
                                                    u_trial, &F_int, &extra)) {
            result.ok = false;
            result.first_error = "Mortar contact assembly failed (missing MortarSurfaceCollection/DofMap)";
            return result;
        }
        if (!extra.empty()) {
            AssemblySystem::SparseMatrix K_extra(ndof, ndof);
            K_extra.setFromTriplets(extra.begin(), extra.end());
            (*K_global) += K_extra;
        }
        K_global->makeCompressed();
    }

    // 记录 trial 状态 (提交候选): 写试算状态, 不触碰已接受状态。
    if (write_trial && trial != nullptr) {
        for (int idx = 0; idx < n_elem; ++idx) {
            const ElementCompute& r = results[static_cast<size_t>(idx)];
            if (!r.valid || r.uid < 0) continue;
            if (r.incomp_lg) {
                trial->set_element(r.uid, r.incomp_trial_state);
            } else if (r.full_lg) {
                trial->set_element(r.uid, r.full_trial_state);
            } else if (r.tet10_lg) {
                trial->set_element(r.uid, r.tet10_trial_state);
            } else if (r.hex20_lg) {
                trial->set_element(r.uid, r.hex20_trial_state);
            } else {
                trial->set_element(r.uid, r.trial_state);
            }
        }
    }
    return result;
}

}  // namespace nonlinearstatic
