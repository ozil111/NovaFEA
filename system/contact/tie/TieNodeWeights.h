// system/contact/tie/TieNodeWeights.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Node-to-surface (N2S) tie weight kernel: pure algorithms, no entt/registry
// dependency (same policy as TieMortar.h / MortarGeometry.h), so every routine
// is directly unit-testable.
//
// Constraint (Abaqus mesh tie, node-to-surface): for every secondary node s
// the closest point p on the main surface is computed first, then the
// participating main nodes are the nodes of the main facet owning p, with the
// main facet shape functions at p as constraint coefficients:
//
//     u_s = sum_i [ N_i(xi_p) I - h grad_s N_i(xi_c) (x) n ] u_i
//
// The second term accounts for the initial signed normal offset h =
// (X_s - X_p) . n rotating with the main facet normal n (Abaqus/Standard
// "Accounting for an Offset between Tied Surfaces"); it vanishes for h = 0.
// xi_p is the plane-projection parent coordinate (extrapolated when the
// projection falls outside the facet), while xi_c is the closest point used
// for distance/tolerance and for the normal-rotation gradient; both coincide
// when the projection lies inside the facet.
// The rows are consumed by the shared exact elimination
// (tiemortar::solve_with_tie_elimination / TieEliminationTransform).
//
// Scope (first version): linear main facets (T3/Q4) in the reference
// configuration, planar-facet projection, closest point clamped to the facet
// boundary for the search, shape functions extrapolated beyond the boundary.
// Quadratic facets are not covered.

#pragma once

#include <array>
#include <string>
#include <vector>

#include "contact/MortarGeometry.h"

namespace tiemortar {

using mortar::Facet;
using mortar::Vec2;
using mortar::Vec3;

/**
 * One tied secondary node:
 *   u_s,c = sum_i N_i u_{m_i,c} + sum_j offset_weights[j](c,d) u_{m_j,d}
 */
struct NodeTieRow {
    int slave = -1;               ///< secondary node id (caller id space)
    std::vector<int> masters;     ///< main facet nodes, facet-local order
    std::vector<double> weights;  ///< main shape functions at the closest point
    /// Retained-gap normal-rotation coupling for an initial signed normal
    /// offset h != 0: offset_weights[j] = -h * grad_s N_j (x) n. Parallel to
    /// offset_masters (main facet nodes with a nonzero surface gradient);
    /// empty when h == 0 or the facet surface frame is degenerate.
    std::vector<int> offset_masters;
    std::vector<Eigen::Matrix3d> offset_weights;
    double distance = 0.0;        ///< |X_s - X_p| in the reference configuration
};

struct NodeTieWeights {
    std::vector<NodeTieRow> rows;  ///< tied secondary nodes (input order)
    std::vector<int> untied;       ///< secondary nodes beyond the tolerance
    std::string error;             ///< unsupported input; rows are then empty
};

/**
 * @brief Assemble the node-to-surface tie weights
 * @details For each secondary node the main facet with the smallest distance
 *          is selected. Facets are visited in a four-way spatial search-tree
 *          order rebuilt from the facet geometry (group bounding-box longest
 *          axis, mean face-centre split, low side first, FIFO), so equal
 *          distances keep the tree-first facet. When the closest boundary
 *          point of the selected facet is a vertex and the plane projection
 *          lies outside the facet, the nearest main node in the same tree
 *          order is chosen and its first associated facet in input order is
 *          used instead; a projection directly onto a facet vertex keeps the
 *          normally selected facet. Within a facet the closest point used
 *          for the distance is the plane projection when it lies inside the
 *          facet, otherwise the closest point on the facet boundary edges.
 *          The displacement weights are the main facet shape functions at the
 *          plane-projection parent coordinates (extrapolated when outside the
 *          facet, they still sum to one); the normal-rotation coupling keeps
 *          the surface gradient at the closest point.
 * @param master_facets  main surface facets (reference configuration)
 * @param master_nodes   facet-local main node ids, -1 padded beyond nnodes
 * @param slave_positions / slave_ids  parallel secondary node arrays
 * @param tolerance  max distance for a node to be tied (>= 0)
 */
NodeTieWeights assemble_node_tie_weights(
    const std::vector<Facet>& master_facets,
    const std::vector<std::array<int, 4>>& master_nodes,
    const std::vector<Vec3>& slave_positions,
    const std::vector<int>& slave_ids,
    double tolerance);

}  // namespace tiemortar
