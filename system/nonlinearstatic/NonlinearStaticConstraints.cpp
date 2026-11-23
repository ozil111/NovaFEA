// NonlinearStaticConstraints.cpp
// Nonlinear static (NLGEOM) SPC constraints, free-dof reduction and linear solve
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#include "NonlinearStaticConstraints.h"

#include <spdlog/spdlog.h>
#include "components/mesh_components.h"
#include "components/analysis_component.h"
#include "components/load_components.h"
#include "dof/DofNumberingSystem.h"
#include "curve/CurveSystem.h"
#include "load/LoadSystem.h"

#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#if defined(NOVA_PARDISO)
#include <iostream>  // Eigen 3.4 PardisoSupport.h 使用 std::cerr 但未包含 <iostream>
#include <Eigen/PardisoSupport>
#endif

#include <array>
#include <algorithm>
#include <vector>

namespace nonlinearstatic {

namespace {

inline void mark_dofs_from_string(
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

#if defined(NOVA_PARDISO)
// PardisoLDLT 符号分析缓存：稀疏模式不变时跨迭代复用 phase 11（METIS
// 排序 + 符号分解），每次求解仅重做 phase 22 数值分解。模式指纹 =
// outer/inner 索引逐元素相等（含行列数与非零数）；不匹配时重新
// analyzePattern，失败/回退链行为与无缓存版本一致。
// lg09_mesh200 采样：每 Newton 迭代重建求解器使串行符号分析约占 1/5
// wall。solve_reduced 仅从 Newton 主线程串行调用，缓存无并发访问。
struct PardisoSymbolCache {
    bool has_pattern = false;
    int rows = -1;
    std::vector<int> outer;
    std::vector<int> inner;
    Eigen::PardisoLDLT<AssemblySystem::SparseMatrix> solver;
};

bool pardiso_pattern_matches(const PardisoSymbolCache& cache,
                              const AssemblySystem::SparseMatrix& K) {
    if (!cache.has_pattern || cache.rows != static_cast<int>(K.rows())) {
        return false;
    }
    const auto outer_size = K.outerSize() + 1;
    const auto nnz = K.nonZeros();
    if (static_cast<decltype(outer_size)>(cache.outer.size()) != outer_size) {
        return false;
    }
    if (static_cast<decltype(nnz)>(cache.inner.size()) != nnz) return false;
    return std::equal(cache.outer.begin(), cache.outer.end(), K.outerIndexPtr())
        && std::equal(cache.inner.begin(), cache.inner.end(), K.innerIndexPtr());
}

void pardiso_store_pattern(PardisoSymbolCache& cache,
                           const AssemblySystem::SparseMatrix& K) {
    cache.rows = static_cast<int>(K.rows());
    cache.outer.assign(K.outerIndexPtr(), K.outerIndexPtr() + K.outerSize() + 1);
    cache.inner.assign(K.innerIndexPtr(), K.innerIndexPtr() + K.nonZeros());
    cache.has_pattern = true;
}
#endif

}  // namespace

ConstraintInfo ConstraintInfo::build(entt::registry& registry, int ndof) {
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

    // 自由 DOF 映射: 约束 DOF -> -1, 其余按原顺序压缩编号
    info.old_to_free.assign(static_cast<size_t>(ndof), -1);
    info.free_to_old.reserve(static_cast<size_t>(ndof));
    for (int i = 0; i < ndof; ++i) {
        if (!info.is_constrained[static_cast<size_t>(i)]) {
            info.old_to_free[static_cast<size_t>(i)] =
                static_cast<int>(info.free_to_old.size());
            info.free_to_old.push_back(i);
        }
    }
    info.nfree = static_cast<int>(info.free_to_old.size());

    return info;
}

Eigen::VectorXd ConstraintInfo::prescribed_displacements(entt::registry& registry,
                                                         double t_new, double lambda) const {
    const int ndof = static_cast<int>(is_constrained.size());
    Eigen::VectorXd u_presc = Eigen::VectorXd::Zero(ndof);
    for (int i = 0; i < ndof; ++i) {
        if (is_constrained[static_cast<size_t>(i)]) {
            const entt::entity curve_e = curve[static_cast<size_t>(i)];
            const double scale = (curve_e != entt::null)
                ? CurveSystem::evaluate_curve(registry, curve_e, t_new)
                : lambda;
            u_presc[i] = value[static_cast<size_t>(i)] * scale;
        }
    }
    return u_presc;
}

// t 时刻的外力向量 (节点力按曲线求值缩放; 表面压力无幅值时按 RAMP 缩放)
// u 给定时表面压力在对应位移构形上计算 (跟随载荷), 否则按参考构形 (死载荷)
Eigen::VectorXd build_force_vector_at(entt::registry& registry, int ndof, double t,
                                      const Eigen::VectorXd* u,
                                      std::vector<Eigen::Triplet<double>>* force_derivative) {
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

// 求解 K_ff δu = R_free, LDLT 失败回退 SparseLU; 返回 false 表示分解失败。
// mortar 接触和跟随压力切线可非对称; LDLT 只读下三角会静默对称化,
// 必须直接走 SparseLU。NOVA_PARDISO 时对称路径先试 MKL PardisoLDLT
// (mtype=-2, 带主元对称不定 LDLT, METIS 排序 + 多线程数值分解; lg09_mesh200
// 采样显示单线程 SimplicialLDLT 数值分解占 55% wall, 为主要热点),
// 符号分析（phase 11）按稀疏模式指纹跨调用复用，失败回退原链;
// 非对称路径 SparseLU 前先试 PardisoLU (多线程直接法),
// 失败回退 SparseLU。
bool solve_reduced(const AssemblySystem::SparseMatrix& Kff,
                   const Eigen::VectorXd& rhs, Eigen::VectorXd& uf,
                   bool nonsymmetric) {
    if (!nonsymmetric) {
#if defined(NOVA_PARDISO)
        {
            // 符号分析按稀疏模式指纹跨调用复用（模式不变时 METIS 排序 +
            // 符号分解只做一次）；数值分解与回代每调用重做。
            static PardisoSymbolCache cache;
            bool analysis_ok = false;
            if (pardiso_pattern_matches(cache, Kff)) {
                analysis_ok = true;
            } else {
                cache.has_pattern = false;
                cache.solver.analyzePattern(Kff);
                if (cache.solver.info() == Eigen::Success) {
                    pardiso_store_pattern(cache, Kff);
                    analysis_ok = true;
                }
            }
            if (analysis_ok) {
                cache.solver.factorize(Kff);
                if (cache.solver.info() == Eigen::Success) {
                    uf = cache.solver.solve(rhs);
                    if (cache.solver.info() == Eigen::Success) return true;
                }
                spdlog::warn("  solve: PardisoLDLT failed (info={}); "
                             "falling back to SimplicialLDLT",
                             static_cast<int>(cache.solver.info()));
            } else {
                spdlog::warn("  solve: PardisoLDLT analyzePattern failed (info={}); "
                             "falling back to SimplicialLDLT",
                             static_cast<int>(cache.solver.info()));
            }
        }
#endif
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
#if defined(NOVA_PARDISO)
    {
        Eigen::PardisoLU<AssemblySystem::SparseMatrix> pardiso;
        pardiso.analyzePattern(Kff);
        pardiso.factorize(Kff);
        if (pardiso.info() == Eigen::Success) {
            uf = pardiso.solve(rhs);
            if (pardiso.info() == Eigen::Success) return true;
        }
        spdlog::warn("  solve: PardisoLU failed (info={}), falling back to SparseLU",
                     static_cast<int>(pardiso.info()));
    }
#endif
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
AssemblySystem::SparseMatrix reduce_to_free(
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

}  // namespace nonlinearstatic
