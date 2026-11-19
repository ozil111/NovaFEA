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
// 采样显示单线程 SimplicialLDLT 数值分解占 55% wall, 为主要热点), 失败
// 回退原链; 非对称路径 SparseLU 前先试 PardisoLU (多线程直接法),
// 失败回退 SparseLU。
bool solve_reduced(const AssemblySystem::SparseMatrix& Kff,
                   const Eigen::VectorXd& rhs, Eigen::VectorXd& uf,
                   bool nonsymmetric) {
    if (!nonsymmetric) {
#if defined(NOVA_PARDISO)
        {
            Eigen::PardisoLDLT<AssemblySystem::SparseMatrix> pardiso_ldlt;
            pardiso_ldlt.compute(Kff);
            if (pardiso_ldlt.info() == Eigen::Success) {
                uf = pardiso_ldlt.solve(rhs);
                if (pardiso_ldlt.info() == Eigen::Success) return true;
            }
            spdlog::warn("  solve: PardisoLDLT failed (info={}); "
                         "falling back to SimplicialLDLT",
                         static_cast<int>(pardiso_ldlt.info()));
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
