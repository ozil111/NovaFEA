// system/contact/MortarAssembly.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Mortar segment-to-segment contact assembly core (Puso & Laursen 2003).
//
// Plain-data interface (no entt) so that the residual and the exact tangent
// are directly finite-difference testable (tests/contact/mortar_tangent_test).
// The entt-backed solver layer (ImplicitMortarContact) maps entities to the
// node indices used here and emits the tangent blocks into the global system.
//
// Contact law (normal direction, frictionless per the paper):
//   g_n = g_vec . v_hat            (weighted-volume gap, Eq. 6, volume units)
//   p_A = max(0, lambda_A + kappa * (-g_n))      (penalty / ALM pressure)
//   f_B^1 += p_A v_hat n_AB^1 ;  f_C^2 -= p_A v_hat n_AC^2   (Eq. 12)
// The exact tangent (Eq. 25) linearizes the pressure through the gap (Gmap)
// and the averaged normal (Appendix A), and the weights through P1/P2
// (Section 4 operators assembled in MortarGeometry::integrate_segment_pair).

#pragma once

#include <array>
#include <functional>
#include <vector>

#include <Eigen/Dense>

#include "contact/MortarGeometry.h"

namespace mortar_asm {

using Vec3 = mortar::Vec3;

/** Averaged-normal corner of one slave node (Appendix A). */
struct Corner {
    int prev = -1;                ///< neighbor slave-node index (cyclic)
    int next = -1;                ///< neighbor slave-node index (cyclic)
    double ref_cross_norm = 0.0;  ///< ||v_j(0) x v_{j+1}(0)||
};

/**
 * @brief Plain-data mortar contact problem (one contact definition)
 * @details Node indexing: slave nodes 0..n_slave-1, master nodes
 *          0..n_master-1 (global index = n_slave + local in the tangent).
 */
struct Problem {
    std::vector<std::array<int, 4>> slave_conn;   ///< non-mortar facet nodes
    std::vector<int> slave_nnodes;                ///< per facet (3 or 4)
    std::vector<std::array<int, 4>> master_conn;  ///< mortar facet nodes
    std::vector<int> master_nnodes;
    int n_slave = 0;
    int n_master = 0;

    std::vector<std::vector<Corner>> corners;  ///< per slave node (Appendix A)
    std::vector<double> ref_sum_norm;          ///< ||sum n'_j(0)|| per node

    double kappa = 0.0;  ///< penalty modulus (pressure / volume)
    double gap_tol = 0.0;  ///< active-set gap tolerance (length; filters the
                           ///< roundoff noise of an exactly-touching mesh)
    int n_gauss = 7;     ///< Gauss-Radau points per pallet (1, 3 or 7)
};

/** One evaluated overlapping (k, l) pair with its exact linearization. */
struct PairEval {
    int k = -1;                  ///< slave facet index
    int l = -1;                  ///< master facet index
    std::array<int, 4> k_nodes{};  ///< slave node indices
    std::array<int, 4> l_nodes{};  ///< master node indices
    double n1[4][4] = {};
    double n2[4][4] = {};
    mortar::PairTangentData tan;   ///< P1 / P2 / Gmap (pair-local 24 dofs)
};

/** Contact state of one slave node (diagnostics / active set). */
struct NodeState {
    bool active = false;
    bool touching = false;   ///< in the touching band (|pen| <= gap_tol):
                             ///< emits the one-sided pressure block only
    double gap = 0.0;        ///< g_n = g_vec . v_hat (negative = penetration)
    double tributary = 0.0;  ///< sum_B n_AB^1 (overlap tributary area)
    double p = 0.0;          ///< contact pressure (>= 0)
};

/** Full evaluation at one configuration (shared by residual and tangent). */
struct Evaluated {
    std::vector<PairEval> pairs;
    std::vector<Vec3> g_vec;      ///< per slave node (volume units)
    std::vector<Vec3> v;          ///< averaged normal v_A (not normalized)
    std::vector<double> tributary;
    std::vector<NodeState> state;
    /// per slave node: (pair index, local A) contributions
    std::vector<std::vector<std::pair<int, int>>> node_pairs;
};

/**
 * @brief Evaluate all overlapping (k, l) pairs at the given configuration.
 */
bool evaluate_pairs(const Problem& p,
                    const std::vector<Vec3>& x1,
                    const std::vector<Vec3>& x2,
                    std::vector<PairEval>& out);

/**
 * @brief Averaged normal v_A of slave node a (Appendix A, Eq. A.4).
 * @param jac optional output: (slave node j, 3x3 block dv_A/dx_j); includes
 *        node a itself and all corner neighbors (affine map, exact).
 */
Vec3 averaged_normal(const Problem& p,
                     const std::vector<Vec3>& x1, int a,
                     std::vector<std::pair<int, Eigen::Matrix3d>>* jac = nullptr);

/**
 * @brief Full evaluation: pairs, gaps, averaged normals, pressures.
 * @param lambda ALM multiplier per slave node (empty = plain penalty).
 */
bool evaluate(const Problem& p,
              const std::vector<Vec3>& x1, const std::vector<Vec3>& x2,
              const std::vector<double>& lambda, Evaluated& out);

/**
 * @brief Residual contact forces (Eq. 12).
 * @param f1 slave-side nodal forces (n_slave); f2 master-side (n_master).
 */
bool residual(const Problem& p,
              const std::vector<Vec3>& x1, const std::vector<Vec3>& x2,
              const std::vector<double>& lambda,
              std::vector<Vec3>& f1, std::vector<Vec3>& f2,
              std::vector<NodeState>* states = nullptr);

/**
 * @brief Exact tangent blocks df_i/dx_j (Eq. 25 linearization).
 * @param emit callback (node i, node j, 3x3 block); blocks accumulate.
 *        Node indexing: slave 0..n_slave-1, master n_slave..+n_master-1.
 */
void tangent(const Problem& p,
             const std::vector<Vec3>& x1, const std::vector<Vec3>& x2,
             const std::vector<double>& lambda, const Evaluated& ev,
             const std::function<void(int, int, const Eigen::Matrix3d&)>& emit);

}  // namespace mortar_asm
