// TieNodeData.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <vector>
#include <entt/entt.hpp>
#include <Eigen/Dense>

/**
 * @brief Materialized node-to-surface tie data (derived data, in registry.ctx())
 * @details Built once by ContactPreprocessor from the ContactTie entities with
 *          type = NodeToSurface and method = Elimination. Every tied secondary
 *          node carries the main facet nodes closest to it and that facet's
 *          shape functions at the closest point as fixed weights:
 *            u_s,c = sum_i N_i u_{m_i,c}
 *                  + sum_j offset_weights[j](c,d) u_{m_j,d}
 *          The offset term is the retained-gap normal-rotation coupling for an
 *          initial signed normal offset (ADJUST=NO with nonzero offset; see
 *          tiemortar::assemble_node_tie_weights). Applied by DOF elimination
 *          (shared with the surface-to-surface tie). Weights are frozen in the
 *          reference configuration.
 */
struct TieNodeData {
    /** One tied secondary node (see the struct comment for the constraint). */
    struct Row {
        entt::entity slave_node = entt::null;
        std::vector<entt::entity> master_nodes;  // main facet nodes
        std::vector<double> weights;             // main shape functions, parallel
        std::vector<entt::entity> offset_master_nodes;  // coupling masters
        std::vector<Eigen::Matrix3d> offset_weights;     // [c][d], parallel
        double distance = 0.0;                   ///< |X_s - X_p| (reference)
    };

    int ctid = 0;  ///< source ContactID (diagnostics)
    std::vector<Row> rows;
    std::vector<entt::entity> untied_nodes;  ///< beyond the position tolerance
    /** ADJUST relocated the tied secondary nodes (reference-geometry change). */
    bool adjust_applied = false;
    /** Max |X' - X| over relocated secondary nodes (diagnostics). */
    double max_adjust_move = 0.0;
};

/** Collection of all materialized node-to-surface ties (ctx() storage). */
struct TieNodeCollection {
    std::vector<TieNodeData> ties;
};
