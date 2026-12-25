// TieMortarData.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <array>
#include <vector>
#include <entt/entt.hpp>
#include <Eigen/Dense>

/**
 * @brief One equal-weight sample of the deformed-normal gap-rotation term
 *        (nonlinear NLGEOM form of the retained-gap offset coupling; see
 *        tiemortar::GapRotationSampleT for the meaning of every field).
 *        Master node entities instead of algorithm ids.
 */
struct TieGapSample {
    std::array<entt::entity, 8> master_nodes{};
    int nmaster = 0;
    std::array<double, 8> dn1{};
    std::array<double, 8> dn2{};
    double beta = 0.0;
    Eigen::Vector3d e1 = Eigen::Vector3d::Zero();
    Eigen::Vector3d e2 = Eigen::Vector3d::Zero();
};

/**
 * @brief Materialized dual mortar S2S tie data (Puso 2004, derived data,
 *        stored in registry.ctx())
 * @details Built once by ContactPreprocessor from the ContactTie entities
 *          with type = SurfaceToSurface and method = Elimination. Constraint weights are fixed in
 *          the ORIGINAL reference configuration (flat interface, complete
 *          slave-side coverage — see TieMortar.h): each tied slave node
 *          satisfies u_A = sum W_AB u_B with variable-length master rows,
 *          applied by DOF elimination in the linear static path. When the
 *          tie has adjust = true, build_tie_mortar ALSO relocates the tied
 *          slave node coordinates (Eq. 26, alpha=1) — a side effect on the
 *          authoritative model geometry, so the call must precede every
 *          geometry-dependent computation (loads, stiffness assembly).
 *          No solver state is stored here.
 */
struct TieMortarData {
    /**
     * One tied slave node: u_A,c = sum_i w_i u_{m_i,c}
     *                      + sum_i offset_weights[i](c,d) u_{m_i,d}.
     * The offset term is the retained-gap normal-rotation coupling
     * (ADJUST=NO with an initial normal gap; see TieMortar.h).
     */
    struct Row {
        entt::entity slave_node = entt::null;
        std::vector<entt::entity> master_nodes;  // M(A)
        std::vector<double> weights;             // W_AB, parallel to masters
        std::vector<entt::entity> offset_master_nodes;  // coupling masters
        std::vector<Eigen::Matrix3d> offset_weights;     // [c][d] coefficients, parallel
        // Deformed-normal gap-rotation samples (NLGEOM retained-gap form;
        // empty for zero gap, ADJUST=YES and the overlap branch).
        std::vector<TieGapSample> gap_samples;
    };

    int ctid = 0;                     ///< source ContactID (diagnostics)
    std::vector<Row> rows;
    std::vector<entt::entity> untied_nodes;      ///< no interface coverage
    /** Max |off-diagonal dual mass| / diag over rows: nonzero flags
     *  incomplete slave coverage (out of the current scope's assumptions). */
    double max_offdiag_mass_ratio = 0.0;
    /** Eq. 26 relocation was applied to the slave node coordinates. */
    bool adjust_applied = false;
    /** Max |X' - X| over relocated slave nodes (diagnostics). */
    double max_adjust_move = 0.0;
};

/** Collection of all materialized mortar tie definitions (ctx() storage). */
struct TieMortarCollection {
    std::vector<TieMortarData> ties;
};
