// system/contact/TieGapRuntime.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Nonlinear retained-gap tie rows in solver dof space (NLGEOM).
//
// With ADJUST=NO and an initial normal gap, the linear-static path applies
// the fixed first-order constraint u_s = (W*I + H) u_m by DOF elimination.
// Under NLGEOM the retained gap vector follows the DEFORMED master surface
// normal, so the constraint becomes nonlinear:
//   u_s = W u_m + h(u_m),  h_A(u) = sum_q beta_q (n_c(q,u) - n_ref(q))
// (see tiemortar::GapRotationSampleT; dh/du|_0 == H exactly). This header
// provides the dof-space runtime used by the NLGEOM Newton loop:
//   - Data: materialized rows (built once from TieMortarData)
//   - enforce_rows: exact nonlinear (re)projection onto the constraint
//   - scalar_rows: elimination rows with the state-dependent Jacobian W+dh/du
//   - curvature_triplets: constraint-reaction tangent correction
//     G[a,b] = sum_c R_c d2h_c/du_a du_b (SUBTRACTED from the full tangent
//     before the T transform, per the reduced Newton derivation).
// Linear static, ADJUST=YES and zero-gap solves never touch this path.

#pragma once

#include <array>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <entt/entt.hpp>

#include "contact/TieMortar.h"

struct DofMap;

namespace tiegap {

/// Materialized nonlinear retained-gap rows (empty when no tie keeps a gap).
struct Data {
    /// One tied slave node with deformed-normal gap samples.
    struct Row {
        std::array<int, 3> slave_dofs;  ///< -1 when the component is unmapped
        /// Same-component fixed W weights: (master dof, weight).
        std::array<std::vector<std::pair<int, double>>, 3> w;
        /// Master nodes of the samples with their 3 dof indices.
        std::unordered_map<entt::entity, std::array<int, 3>> node_dofs;
        std::vector<tiemortar::GapRotationSampleT<entt::entity>> samples;
    };
    std::vector<Row> rows;
    /// SPC flags over all dofs (size ndof): prescribed slave dofs keep SPC
    /// priority (no enforcement, no row, no curvature contribution).
    std::vector<char> is_constrained;

    bool empty() const { return rows.empty(); }
};

/**
 * @brief Materialize the nonlinear gap rows from TieMortarCollection
 * @details Reads the ctx() TieMortarCollection gap samples and translates
 *          entities to dof indices. Must run after build_tie_mortar and
 *          after the dof numbering exists. Empty result when every tie has
 *          ADJUST=YES or zero gap (the fixed-row path is exact there).
 */
Data build(const entt::registry& registry, const DofMap& dof_map,
           const std::vector<int>& prescribed_dofs);

/// Nonlinear enforcement u_s = sum W u_m + h(u_m) on a full dof vector.
void enforce_rows(const Data& data, Eigen::VectorXd& u);

/**
 * @brief Elimination rows with the state-dependent Jacobian
 * @details Returns base_rows with every gap slave row replaced by the
 *          merged W + dh/du(u) weights (support identical to W + H).
 *          Non-gap rows are passed through unchanged.
 */
std::vector<tiemortar::TieRow> scalar_rows(
    const Data& data, const Eigen::VectorXd& u,
    const std::vector<tiemortar::TieRow>& base_rows);

/**
 * @brief Constraint-curvature triplets for the consistent NLGEOM tangent
 * @details G[a,b] = sum over gap rows of sum_c R_c d2h_c/du_a du_b with
 *          R the full-dof residual at u. The caller SUBTRACTS G from the
 *          full tangent before the elimination transform
 *          (K' = T^T (K - G) T; G has entries at master dofs only, whose
 *          T columns are the retained identity/dof columns).
 */
std::vector<Eigen::Triplet<double>> curvature_triplets(
    const Data& data, const Eigen::VectorXd& u, const Eigen::VectorXd& residual);

namespace detail {

inline std::unordered_map<entt::entity, mortar::Vec3> gather_displacements(
    const Data::Row& row, const Eigen::VectorXd& u) {
    std::unordered_map<entt::entity, mortar::Vec3> um;
    um.reserve(row.node_dofs.size());
    for (const auto& [node, dofs] : row.node_dofs) {
        mortar::Vec3 v = mortar::Vec3::Zero();
        for (int c = 0; c < 3; ++c) {
            if (dofs[static_cast<size_t>(c)] >= 0) {
                v[static_cast<ptrdiff_t>(c)] =
                    u[static_cast<ptrdiff_t>(dofs[static_cast<size_t>(c)])];
            }
        }
        um.emplace(node, v);
    }
    return um;
}

}  // namespace detail

inline void enforce_rows(const Data& data, Eigen::VectorXd& u) {
    for (const auto& row : data.rows) {
        const auto um = detail::gather_displacements(row, u);
        const mortar::Vec3 h = tiemortar::gap_rotation_offset(row.samples, um);
        for (int c = 0; c < 3; ++c) {
            const int s = row.slave_dofs[static_cast<size_t>(c)];
            if (s < 0 || data.is_constrained[static_cast<size_t>(s)]) {
                continue;  // unmapped or SPC priority
            }
            double acc = h[static_cast<ptrdiff_t>(c)];
            for (const auto& [md, wgt] : row.w[static_cast<size_t>(c)]) {
                acc += wgt * u[static_cast<ptrdiff_t>(md)];
            }
            u[static_cast<ptrdiff_t>(s)] = acc;
        }
    }
}

inline std::vector<tiemortar::TieRow> scalar_rows(
    const Data& data, const Eigen::VectorXd& u,
    const std::vector<tiemortar::TieRow>& base_rows) {
    // slave dof -> merged (master dof -> weight), gap rows only.
    std::unordered_map<int, std::map<int, double>> merged;
    for (const auto& row : data.rows) {
        const auto um = detail::gather_displacements(row, u);
        std::unordered_map<entt::entity, Eigen::Matrix3d> jh;
        tiemortar::gap_rotation_jacobian(row.samples, um, jh);
        for (int c = 0; c < 3; ++c) {
            const int s = row.slave_dofs[static_cast<size_t>(c)];
            if (s < 0) {
                continue;
            }
            auto& mm = merged[s];
            for (const auto& [md, wgt] : row.w[static_cast<size_t>(c)]) {
                mm[md] += wgt;
            }
            for (const auto& [node, j] : jh) {
                const auto it = row.node_dofs.find(node);
                for (int d = 0; d < 3; ++d) {
                    const int md = it->second[static_cast<size_t>(d)];
                    if (md >= 0 && j(static_cast<ptrdiff_t>(c),
                                     static_cast<ptrdiff_t>(d)) != 0.0) {
                        mm[md] += j(static_cast<ptrdiff_t>(c),
                                    static_cast<ptrdiff_t>(d));
                    }
                }
            }
        }
    }
    std::vector<tiemortar::TieRow> rows;
    rows.reserve(base_rows.size());
    for (const auto& br : base_rows) {
        auto it = merged.find(br.slave);
        if (it == merged.end()) {
            rows.push_back(br);  // non-gap row (or untouched fixed row)
            continue;
        }
        tiemortar::TieRow r;
        r.slave = br.slave;
        for (const auto& [md, wgt] : it->second) {
            r.masters.emplace_back(md, wgt);
        }
        rows.push_back(std::move(r));
        merged.erase(it);
    }
    for (auto& [s, mm] : merged) {  // rows the base build skipped entirely
        tiemortar::TieRow r;
        r.slave = s;
        for (const auto& [md, wgt] : mm) {
            r.masters.emplace_back(md, wgt);
        }
        rows.push_back(std::move(r));
    }
    return rows;
}

inline std::vector<Eigen::Triplet<double>> curvature_triplets(
    const Data& data, const Eigen::VectorXd& u, const Eigen::VectorXd& residual) {
    std::vector<Eigen::Triplet<double>> out;
    for (const auto& row : data.rows) {
        mortar::Vec3 r = mortar::Vec3::Zero();
        bool any = false;
        for (int c = 0; c < 3; ++c) {
            const int s = row.slave_dofs[static_cast<size_t>(c)];
            if (s < 0 || data.is_constrained[static_cast<size_t>(s)]) {
                continue;  // prescribed slave: no dof contribution
            }
            r[static_cast<ptrdiff_t>(c)] = residual[static_cast<ptrdiff_t>(s)];
            any = true;
        }
        if (!any) {
            continue;
        }
        const auto um = detail::gather_displacements(row, u);
        std::map<std::pair<entt::entity, entt::entity>, Eigen::Matrix3d> g;
        tiemortar::gap_rotation_curvature(row.samples, um, r, g);
        for (const auto& [pair, block] : g) {
            const auto ia = row.node_dofs.find(pair.first);
            const auto ib = row.node_dofs.find(pair.second);
            for (int d = 0; d < 3; ++d) {
                for (int f = 0; f < 3; ++f) {
                    const int da = ia->second[static_cast<size_t>(d)];
                    const int db = ib->second[static_cast<size_t>(f)];
                    const double v = block(d, f);
                    if (da >= 0 && db >= 0 && v != 0.0) {
                        out.emplace_back(da, db, v);
                    }
                }
            }
        }
    }
    return out;
}

}  // namespace tiegap
