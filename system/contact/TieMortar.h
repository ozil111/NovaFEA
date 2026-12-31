// system/contact/TieMortar.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Dual mortar surface-to-surface tie (Puso 2004, IJNME 59(3), "A 3D mortar
// method for solid mechanics").
//
// Pure algorithms — no entt/registry dependency (same policy as
// MortarGeometry.h): the weight kernel operates on facet geometry + integer
// node ids, the elimination on Eigen matrices, so every routine is directly
// unit-testable (tests/contact/tie_mortar_test.cpp).
//
// Scope (first phase, see docs/s2s_tie_basis/README.md):
//   - 3D linear-elastic solids, planar triangular or quad interface facets
//   - flat interface, complete slave-side coverage, non-matching meshes
//     allowed; an initial normal gap is closed by slave-node relocation
//     (Section 3.4, Eq. 26 with alpha = 1)
//   - §2.2 overlap clipping/integration is REUSED from mortar::MortarGeometry
//     (same segment-pair integration as the Puso & Laursen contact kernel)
//   - §3.2 dual basis per non-mortar facet (Eqs. 18-20)
//   - §3.3 weight generation (Eqs. 21-22) and DOF elimination (Eqs. 23-25)
//   - §3.4 alpha=1 branch only: tied slave nodes are moved to the
//     mortar-weighted master position (Eq. 26) as a reference-geometry
//     change before any geometry-dependent computation
//
// NOT in scope: the alpha < 1 scale-back and 'shift' correction of
// Section 3.4 (Eqs. 27-29), curved interfaces, Hermite smoothing (§4) and
// cross-point constant multipliers (§3.1).

#pragma once

#include <array>
#include <cmath>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/SparseCore>

#include "contact/MortarGeometry.h"
#include "solve/LdltPivotDiagnostics.h"

namespace tiemortar {

using mortar::Facet;

// ---------------------------------------------------------------------------
// Tie facet geometry (linear T3/Q4 + quadratic T6/Q8)
// ---------------------------------------------------------------------------

/**
 * @brief One tie interface facet: up to 8 nodes (linear T3/Q4 or quadratic
 *        T6/Q8 face of a C3D10/C3D20 solid).
 * @details Kept separate from mortar::Facet so the verified linear contact /
 *          penalty-tie geometry kernel (fixed 4-node facets) is untouched.
 *          Parent parameterizations:
 *            - nnodes 3/6: T3/T6, corners at (0,0),(1,0),(0,1); T6 midnodes
 *              at (0.5,0),(0.5,0.5),(0,0.5)
 *            - nnodes 4/8: Q4/Q8, corners at (-1,-1),(1,-1),(1,1),(-1,1);
 *              Q8 midnodes at (0,-1),(1,0),(0,1),(-1,0)
 *          Node order is the element face order (corners first, then the
 *          edge midnodes in the same cyclic order).
 */
struct TieFacet {
    std::array<mortar::Vec3, 8> x{};
    int nnodes = 4;
};

/**
 * @brief Center point and center normal of a tie facet (orientation from the
 *        node ordering: right-hand rule w.r.t. the CCW corner loop).
 * @return false for a degenerate (zero-area) facet.
 */
bool tie_facet_plane(const TieFacet& f, mortar::Vec3& x0, mortar::Vec3& n);

/**
 * @brief Tie facet shape functions at parent coordinates (T3/Q4/T6/Q8).
 * @details Unused entries beyond nnodes are zeroed.
 */
void tie_facet_shape(const TieFacet& f, const mortar::Vec2& xi, double N[8]);

/**
 * @brief Tie facet shape function derivatives dN/d(xi, eta).
 */
void tie_facet_shape_grad(const TieFacet& f, const mortar::Vec2& xi,
                          mortar::Vec2 dN[8]);

// ---------------------------------------------------------------------------
// Dual basis (Section 3.2, Eqs. 18-20)
// ---------------------------------------------------------------------------

/**
 * @brief Per-facet dual basis coefficients a = d m^{-1} (Eqs. 19-20)
 * @details For the facet's locally numbered shape functions N_B,
 *            N_hat_A(xi) = sum_B a(A,B) N_B(xi)                 (Eq. 18)
 *          with m_CB = int_Gamma_i N_C N_B dGamma and
 *               d_AC = delta_AC int_Gamma_i N_A dGamma          (Eq. 20)
 *          so that int_Gamma_i N_hat_A N_B = delta_AB int N_A
 *          (per-facet biorthogonality; exact by construction).
 *          Quads: 2x2 Gauss (exact for flat facets); triangles: closed form.
 * @return false for degenerate facets (zero area / singular mass matrix)
 */
bool build_dual_basis(const Facet& f, Eigen::Matrix4d& a);

/**
 * @brief Per-facet dual basis of a tie facet from its own sampling rule
 * @details Quadratic facets (T6/Q8) use a DISCRETE dual basis: the mass
 *          matrix m_CB = sum_q w_q N_C N_B and node areas d_A = sum_q w_q N_A
 *          are integrated with the same sample rule (quadratic_sample_points)
 *          that later supplies the slave-master coupling. Biorthogonality
 *          int N_hat_A N_B = delta_AB d_A therefore holds exactly for the
 *          discrete rule, which makes a conforming (matching) interface
 *          reproduce W = I up to round-off. Linear facets keep the analytic
 *          build_dual_basis(Facet, Matrix4d) path unchanged.
 *          Quadratic shapes with a vanishing (T6 corner: int N_A = 0) or
 *          non-positive (Q8 corner: int N_A = -A/12) node integral keep their
 *          node integral when it is nonzero; a vanishing one falls back to the
 *          sampled diagonal m_AA > 0 so the dual basis stays invertible. The
 *          scaling cancels in W = m^-1 B, so it changes no weights; the
 *          caller must still use the SAME vector to normalize (diag_mass).
 * @param diag  optional out: the per-node normalization v_A actually used
 * @return false for a degenerate facet (non-positive area / singular mass)
 */
bool build_dual_basis(const TieFacet& f, Eigen::Matrix<double, 8, 8>& a,
                      Eigen::Matrix<double, 8, 1>* diag = nullptr);

/**
 * @brief Sample rule of a quadratic tie facet (T6: 45 points, Q8: 9x9)
 * @details Point q: parent coordinates xi_q and physical weight w_q such that
 *          sum_q w_q N_A(q) is the facet's discrete node integral and
 *          sum_q w_q its area. T6 uses the rule identified from the native
 *          S48 trace (abaqus-research/evidence/2026-11-24-s48-t6-native): 45
 *          points on the barycentric lattice a + h*(i,j,k), i+j+k = 8, with
 *          a = 0.03973296322692681, h = (1-3a)/8 and relative weights 1
 *          (interior), 0.8392314238328508 (edge) and 0.7154010781638953
 *          (corner), scaled so that sum_q w_q equals the facet area. This
 *          rule integrates the second moment only to ~4e-11 of the area, so
 *          the T6 corner node integral is small but nonzero. Q8 uses the rule
 *          identified from the native
 *          S06 trace (abaqus-research/evidence/2026-11-24-s06-q8-tie): 9x9
 *          tensor-product points at a/4 * {-4,...,4} per direction with
 *          a = 0.9151720125482872, interior weight 1 and end-point weight
 *          0.8604001506614454, point weights 4|J(q)|/S^2 * o_i * o_j
 *          (constant A/81-like scaling for flat facets). Applied to the
 *          quadratic mass matrix as well (discrete dual basis), the rule is
 *          exactly biorthogonal to itself, so a conforming interface
 *          reproduces W = I.
 * @return false when the facet is not quadratic (see assemble_tie_weights)
 */
bool quadratic_sample_points(const TieFacet& f, std::vector<std::pair<mortar::Vec2, double>>& samples);

// ---------------------------------------------------------------------------
// Nonlinear retained-gap coupling (NLGEOM, equal_weight, ADJUST=NO)
// ---------------------------------------------------------------------------

/**
 * @brief One equal-weight sample of the deformed-normal gap-rotation term
 * @details Reference-configuration sampling data for the nonlinear retained
 *          gap constraint of one tied slave node A (s41_1_lg candidate):
 *            tau_i(u) = e_i + sum_B u_B dn_iB          (deformed tangent)
 *            n_c(u)   = normalize(tau_1 x tau_2)       (deformed normal)
 *            h_A(u)  += beta * (n_c(u) - n_ref),  n_ref = normalize(e1 x e2)
 *          with beta_q = w_q * Nhat_A(q) * gap_q * sigma_q (row emission
 *          divides by D_A). e1/e2 span the reference interface plane
 * orthonormally, dn_iB = grad N_B . e_i at the sample's master projection
 * (with the same Q8-corner-Q4 gradient choice as offset_weights), and
 * sigma_q = +/-1 fixes n_ms = sigma * n_c(0), so the first-order expansion
 * of h reproduces the fixed offset_weights exactly. IdT is the node-id type
 * (int at assembly, entt::entity in materialized data).
 */
template <typename IdT>
struct GapRotationSampleT {
    std::array<IdT, 8> master_nodes{};  ///< covering master facet nodes
    int nmaster = 0;                    ///< active master node count (3/4/6/8)
    std::array<double, 8> dn1{};        ///< dN_B/dxi1 along e1 (reference)
    std::array<double, 8> dn2{};        ///< dN_B/dxi2 along e2 (reference)
    double beta = 0.0;                  ///< w_q * Nhat_A * gap * sigma (raw)
    mortar::Vec3 e1 = mortar::Vec3::Zero();  ///< reference in-plane direction
    mortar::Vec3 e2 = mortar::Vec3::Zero();  ///< reference in-plane direction
};

/// Alias template (the weight assembly uses the algorithm-id instantiation).
template <typename IdT>
using GapRotationSample = GapRotationSampleT<IdT>;

namespace gap_rotation {

// Deformed tangents tau_1/tau_2 and unit normal n at u; false when the
// deformed cross product degenerates (caller skips the sample).
template <typename IdT>
inline bool deformed_state(const GapRotationSampleT<IdT>& s,
                           const std::unordered_map<IdT, mortar::Vec3>& u,
                           mortar::Vec3& t1, mortar::Vec3& t2,
                           mortar::Vec3& n, double& m) {
    t1 = s.e1;
    t2 = s.e2;
    for (int b = 0; b < s.nmaster; ++b) {
        const auto it = u.find(s.master_nodes[static_cast<size_t>(b)]);
        if (it == u.end()) {
            return false;  // caller must provide every master displacement
        }
        t1 += s.dn1[static_cast<size_t>(b)] * it->second;
        t2 += s.dn2[static_cast<size_t>(b)] * it->second;
    }
    const mortar::Vec3 c = t1.cross(t2);
    m = c.norm();
    if (!std::isfinite(m) || m <= 1e-300) {
        return false;
    }
    n = c / m;
    return true;
}

}  // namespace gap_rotation

/**
 * @brief Nonlinear retained-gap offset h_A(u_m) for one tied slave node
 * @details h_A = sum_q beta_q (n_c(q,u) - n_ref(q)); u holds every master
 *          node displacement of the samples. Zero when a sample's cross
 *          product degenerates (that sample contributes nothing).
 */
template <typename IdT>
inline mortar::Vec3 gap_rotation_offset(
    const std::vector<GapRotationSampleT<IdT>>& samples,
    const std::unordered_map<IdT, mortar::Vec3>& u) {
    mortar::Vec3 h = mortar::Vec3::Zero();
    for (const auto& s : samples) {
        mortar::Vec3 t1, t2, n;
        double m = 0.0;
        if (!gap_rotation::deformed_state(s, u, t1, t2, n, m)) {
            continue;
        }
        h += s.beta * (n - s.e1.cross(s.e2).normalized());
    }
    return h;
}

/**
 * @brief Exact Jacobian dh_c/du_{B,d} of the retained-gap offset at u
 * @details Accumulates per master node the 3x3 block
 *            J[c][d] += beta * [A - n (n.A)](c) / m,
 *          A = dn1B (e_d x tau_2) + dn2B (tau_1 x e_d), evaluated at the
 *          current deformed tangents. At u = 0 this equals the fixed
 *          offset_weights block by construction.
 */
template <typename IdT>
inline void gap_rotation_jacobian(
    const std::vector<GapRotationSampleT<IdT>>& samples,
    const std::unordered_map<IdT, mortar::Vec3>& u,
    std::unordered_map<IdT, Eigen::Matrix3d>& jh) {
    for (const auto& s : samples) {
        mortar::Vec3 t1, t2, n;
        double m = 0.0;
        if (!gap_rotation::deformed_state(s, u, t1, t2, n, m)) {
            continue;
        }
        for (int b = 0; b < s.nmaster; ++b) {
            // operator[] would leave a fresh Eigen block uninitialized;
            // zero-initialize exactly on first creation.
            auto it = jh.find(s.master_nodes[static_cast<size_t>(b)]);
            if (it == jh.end()) {
                it = jh.emplace(s.master_nodes[static_cast<size_t>(b)],
                                Eigen::Matrix3d::Zero()).first;
            }
            Eigen::Matrix3d& j = it->second;
            for (int d = 0; d < 3; ++d) {
                const mortar::Vec3 ed = mortar::Vec3::Unit(d);
                const mortar::Vec3 a = s.dn1[static_cast<size_t>(b)] *
                                           ed.cross(t2) +
                                       s.dn2[static_cast<size_t>(b)] *
                                           t1.cross(ed);
                const mortar::Vec3 dn = (a - n * n.dot(a)) / m;
                j.col(d) += s.beta * dn;
            }
        }
    }
}

/**
 * @brief Constraint-curvature contribution for the consistent NLGEOM tangent
 * @details For the reduced Newton system K' = T^T K T - sum_i R_i d2u_i,
 *          only the slave rows are nonlinear: with R the full-dof residual
 *          and r = R[slave dofs] of one tied slave node, this accumulates
 *            G[(B,d),(E,f)] += sum_c r_c beta d2h_c/du_Bd du_Ef
 *          as 3x3 blocks per master node pair. The caller subtracts
 *          T^T G T from the transformed tangent.
 */
template <typename IdT>
inline void gap_rotation_curvature(
    const std::vector<GapRotationSampleT<IdT>>& samples,
    const std::unordered_map<IdT, mortar::Vec3>& u,
    const mortar::Vec3& r,
    std::map<std::pair<IdT, IdT>, Eigen::Matrix3d>& g) {
    for (const auto& s : samples) {
        mortar::Vec3 t1, t2, n;
        double m = 0.0;
        if (!gap_rotation::deformed_state(s, u, t1, t2, n, m)) {
            continue;
        }
        for (int b = 0; b < s.nmaster; ++b) {
            for (int e = 0; e < s.nmaster; ++e) {
                Eigen::Matrix3d block = Eigen::Matrix3d::Zero();
                for (int d = 0; d < 3; ++d) {
                    const mortar::Vec3 ed = mortar::Vec3::Unit(d);
                    const mortar::Vec3 ab = s.dn1[static_cast<size_t>(b)] *
                                                ed.cross(t2) +
                                            s.dn2[static_cast<size_t>(b)] *
                                                t1.cross(ed);
                    const mortar::Vec3 bb = (ab - n * n.dot(ab)) / m;
                    for (int f = 0; f < 3; ++f) {
                        const mortar::Vec3 ef = mortar::Vec3::Unit(f);
                        const mortar::Vec3 ae = s.dn1[static_cast<size_t>(e)] *
                                                    ef.cross(t2) +
                                                s.dn2[static_cast<size_t>(e)] *
                                                    t1.cross(ef);
                        const mortar::Vec3 be = (ae - n * n.dot(ae)) / m;
                        const double mix = s.dn1[static_cast<size_t>(b)] *
                                               s.dn2[static_cast<size_t>(e)] -
                                           s.dn2[static_cast<size_t>(b)] *
                                               s.dn1[static_cast<size_t>(e)];
                        const mortar::Vec3 dcross = mix * ed.cross(ef);
                        for (int c = 0; c < 3; ++c) {
                            const double d2n =
                                (dcross(c) - be(c) * n.dot(ab) -
                                 n(c) * (be.dot(ab) + n.dot(dcross))) /
                                    m -
                                bb(c) * n.dot(ae) / m;
                            block(d, f) += r(c) * s.beta * d2n;
                        }
                    }
                }
                auto key = std::make_pair(s.master_nodes[static_cast<size_t>(b)],
                                          s.master_nodes[static_cast<size_t>(e)]);
                auto it = g.find(key);
                if (it == g.end()) {
                    it = g.emplace(std::move(key), Eigen::Matrix3d::Zero()).first;
                }
                it->second += block;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tie weight assembly (Sections 2.2 + 3.2 + 3.3)
// ---------------------------------------------------------------------------

/** One tied slave node row: u_A = sum_B w_B u_B (Eq. 22). */
struct TieWeightRow {
    int slave = -1;                    ///< slave (non-mortar) node id
    std::vector<int> masters;          ///< M(A), sorted ascending
    std::vector<double> weights;       ///< W_AB, parallel to masters
    /// Retained-gap normal-rotation coupling (s41 numeric identification,
    /// docs/diagnostics/s41_20261030/): with an initial normal gap kept by
    /// ADJUST=NO, a master-surface rotation moves the retained gap vector
    /// with the surface normal and the slave gains a tangential displacement:
    ///   u_A,c = sum_B W_AB u_B,c + sum_i offset_weights[i](c,d) u_{B_i,d}
    /// with the equal-weight-sampling candidate (same slave points, dual
    /// basis and D_A normalization as W):
    ///   offset_weights[i] = -g * P_A,B_i,  P_AB = D_A^-1 sum_q w_q N_hat_A
    ///                       * grad_parallel N_B (outer) n_{m->s}
    /// where g is the local master->slave plane gap. The scalar N_B follows
    /// the master facet type, but grad_parallel N_B of a Q8 master is taken
    /// from its four corner nodes' Q4 bilinear map at the projected parent
    /// coordinates (S55 identification); the midside gradients are zero.
    /// T6 masters likewise take the constant gradient of their three corners
    /// (T3 map, S56), with zero midside gradients.
    /// Empty for zero gap and for the overlap branch (no coupling there).
    std::vector<int> offset_masters;        ///< coupling master nodes, sorted ascending
    std::vector<Eigen::Matrix3d> offset_weights;  ///< [c][d] coefficient, parallel to offset_masters
    double diag_mass = 0.0;            ///< D_AA = int N_A dGamma (overlap-assembled; sample-accumulated node area in the equal-weight branch; NEGATIVE for a Q8 serendipity corner, which the n2 / D_A normalization cancels)
    double offdiag_mass = 0.0;         ///< sum |dual n1 off-diagonals| (coverage diagnostic)
    /**
     * Deformed-normal gap-rotation samples (NLGEOM form of the offset
     * coupling above, s41_1_lg candidate): the retained gap vector follows
     * the DEFORMED master surface normal
     *   h_A(u_m) = sum_q beta_q (n_c(q, u_m) - n_ref(q)),     (first order
     * in u reproduces the fixed offset_weights: dh/du|_0 == offset_weights).
     * Empty for zero gap, ADJUST=YES and the overlap branch. beta is
     * unnormalized here; the row emission divides by diag_mass like the
     * offset weights.
     */
    std::vector<GapRotationSample<int>> gap_samples;
};

struct TieWeights {
    std::vector<TieWeightRow> rows;    ///< tied slave nodes (facet iteration order)
    std::vector<int> untied;           ///< slave nodes with no (or degenerate) coverage
    std::vector<size_t> degenerate_facets;  ///< slave facets whose dual basis failed
    std::string error;                  ///< sampling branch unsupported or incomplete
};

/**
 * @brief Assemble the fixed tie constraint weights (Eqs. 5-8, 21-22)
 * @details Loop 1 over slave (non-mortar) facets k; loop 2 over master facets
 *          l with an AABB screen; each overlapping pair is integrated by
 *          mortar::integrate_segment_pair (plane projection, convex clipping,
 *          pallet triangulation, Gauss-Radau — §2.2). The pair integrals
 *          n1/n2 (bilinear x bilinear) are linearly combined with the
 *          per-facet dual coefficients (Eq. 18):
 *            n_dual[A][B] = sum_C a_AC n1[C][B]   (slave-slave mass)
 *            n_dual[A][C] = sum_B a_AB n2[B][C]   (slave-master coupling)
 *          Rows are normalized by the assembled diagonal D_AA (Eq. 22). For
 *          complete flat coverage the assembled dual mass is diagonal; the
 *          offdiag_mass diagnostic flags incomplete coverage.
 *          Slave and master node ids share one integer space (caller-defined).
 * @param n_gauss  Gauss-Radau rule per pallet: 1, 3 or 7 (paper default 7)
 * @param screen_tolerance  AABB screen slack: parallel facets with an initial
 *        normal gap (master projected onto the slave plane during pair
 *        integration) must not be rejected by the screen. Pass the tie
 *        position tolerance (0 = touching boxes only, exact for zero-gap
 *        interfaces).
 * @param node_tolerance  Explicit tie position tolerance used for node
 *        activation on a partially covered equal-weight facet: a slave node
 *        within this distance of the finite master face is activated even
 *        when no hitting sample maximizes the slave shape function there
 *        (S66 selection), so requested constraints are not dropped. 0 keeps
 *        the sample-maxima selection only. The AABB screen cannot express
 *        this, hence the separate parameter.
 * @param equal_weight  use 28 equal-weight points on each linear triangular
 *        slave facet, the identified 45 points on each T6 slave facet, or 49
 *        on each planar linear quad slave facet with bilinear-Jacobian
 *        point weights 4|J(q)|/49 (constant A/49 for parallelograms); master
 *        interpolation follows its own facet type (T3, parallelogram Q4, or
 *        general planar Q4 by Newton inversion of its own bilinear map).
 *        Requires parallel planar facets and complete slave coverage.
 *        Otherwise return an error, without switching integration methods.
 *        False uses overlap integration. The Q4 rule is numerically
 *        identified, not natively observed.
 */
TieWeights assemble_tie_weights(
    const std::vector<Facet>& slave_facets,
    const std::vector<std::array<int, 4>>& slave_nodes,   // facet-local node ids, -1 padded
    const std::vector<Facet>& master_facets,
    const std::vector<std::array<int, 4>>& master_nodes,
    int n_gauss = 7,
    double screen_tolerance = 0.0,
    bool equal_weight = false,
    double node_tolerance = 0.0);

/**
 * @brief Same weight assembly over tie facets (linear or quadratic)
 * @details Linear facets (nnodes <= 4) are converted to mortar::Facet and run
 *          through the exact integrator above (identical numerics). Quadratic
 *          facets (nnodes 6 or 8) require equal_weight = true and are
 *          integrated by sampling only:
 *            - slave T6/Q8: the identified 45 / 9x9 point sets evaluated with
 *              the quadratic shape functions
 *            - dual basis and node areas from the same discrete rule
 *            - master interpolation follows the master facet's own type
 *              (T3/Q4 as before, T6/Q8 by Newton inversion)
 *          The overlap (clip + Gauss-Radau) branch has no quadratic facet
 *          support and returns an explicit error instead of degrading to the
 *          corner faces.
 * @param slave_nodes / master_nodes  facet-local node ids, indexed to nnodes
 * @param node_tolerance  see the linear overload: explicit tie position
 *        tolerance for node activation on partially covered facets.
 */
TieWeights assemble_tie_weights(
    const std::vector<TieFacet>& slave_facets,
    const std::vector<std::array<int, 8>>& slave_nodes,
    const std::vector<TieFacet>& master_facets,
    const std::vector<std::array<int, 8>>& master_nodes,
    int n_gauss = 7,
    double screen_tolerance = 0.0,
    bool equal_weight = false,
    double node_tolerance = 0.0);

// ---------------------------------------------------------------------------
// Mesh initialization (Section 3.4, Eq. 26)
// ---------------------------------------------------------------------------

/** Diagnostics of an Eq. 26 relocation pass. */
struct RelocationStats {
    size_t relocated = 0;    ///< slave nodes moved
    double max_move = 0.0;   ///< max |Delta X| = |X' - X| over slave nodes
};

/**
 * @brief Relocate tied slave nodes onto the master surface (Eq. 26, alpha=1)
 * @details Reference-geometry initialization: for every weight row of the
 *            X'_A = sum_B W_AB X_B                      (Eq. 26, alpha = 1)
 *          in the shared integer id space of assemble_tie_weights, so the
 *          adjusted coordinates satisfy the (homogeneous) mortar constraint
 *          with the SAME fixed weights that are used later for the DOF
 *          elimination. positions[slave] is overwritten in place; master
 *          and non-interface nodes are untouched; untied slaves keep their
 *          coordinates. This is a mesh change, not a solved displacement:
 *          strain/stiffness must be derived from the adjusted coordinates.
 * @param w  weights assembled from the ORIGINAL (pre-move) geometry
 * @param positions  node coordinates indexed by the shared id space,
 *        modified in place
 * @param stats  per-call diagnostics
 * @return false (positions unmodified) on an empty master row or an
 *         out-of-range id — caller error
 */
bool relocate_slave_nodes(const TieWeights& w,
                          std::vector<mortar::Vec3>& positions,
                          RelocationStats& stats);

// ---------------------------------------------------------------------------
// DOF elimination (Section 3.3, Eqs. 22-25)
// ---------------------------------------------------------------------------

/** One scalar-dof constraint row: u[slave] = sum w u[master]. */
struct TieRow {
    int slave = -1;
    std::vector<std::pair<int, double>> masters;  ///< (dof, weight)
};

// ---------------------------------------------------------------------------
// Reusable elimination transform (Eqs. 22-25, Newton form)
// ---------------------------------------------------------------------------

/**
 * @brief Fixed u = T q transform of one tie set (bookkeeping only, no solve)
 * @details The constraint is linear in the TOTAL displacement with weights
 *          frozen in the reference configuration (Puso 2004 scope: flat
 *          interface, complete slave coverage), so T is constant during the
 *          whole solve. Extracted from solve_with_tie_elimination so the
 *          nonlinear (NLGEOM) Newton loop can apply the same fixed rows per
 *          iteration on full-dof quantities:
 *            residual:  rhs = T^T R      (R the full-dof residual)
 *            tangent:   K'  = T^T K T   (K the full-dof tangent)
 *            update:    du  = T dq      (zero on prescribed dofs)
 *          A Newton update du = T dq keeps the trial state exactly on the
 *          constraint manifold (du_s = sum W du_m). SPC priority and the
 *          substitution of acyclic chained ties follow
 *          solve_with_tie_elimination.
 */
class TieEliminationTransform {
public:
    /**
     * @brief Build the transform bookkeeping
     * @return false on caller errors: negative ndof, out-of-range dof,
     *         duplicate slave dof or a cyclic chain (a slave dof reachable
     *         from itself through master links)
     */
    bool init(int ndof, const std::vector<TieRow>& rows,
              const std::vector<int>& prescribed_dofs);

    int ndof() const { return ndof_; }
    /// Retained unknowns q: non-prescribed, non-slave dofs (columns of T).
    int nretained() const { return static_cast<int>(q_to_dof_.size()); }
    /// Retained index -> global dof.
    const std::vector<int>& retained_to_dof() const { return q_to_dof_; }
    /// Global dof -> retained index, -1 when prescribed or slave.
    int retained_index(int dof) const {
        return (dof >= 0 && dof < ndof_) ? dof_to_q_[static_cast<size_t>(dof)] : -1;
    }
    bool is_prescribed(int dof) const {
        return dof >= 0 && dof < ndof_ && is_prescribed_[static_cast<size_t>(dof)] != 0;
    }
    /// Slave rows kept after SPC priority (global dof -> row); chained rows
    /// are substituted down to terminal (non-slave) masters.
    const std::unordered_map<int, const TieRow*>& slave_rows() const {
        return slave_row_;
    }

    /// rhs = T^T R over the full-dof residual R (size ndof()).
    Eigen::VectorXd apply_residual(const Eigen::VectorXd& R) const;
    /// K' = T^T K T from the full-dof row-major tangent (setFromTriplets
    /// sums duplicates; the caller subtracts follower-load derivatives first).
    Eigen::SparseMatrix<double, Eigen::RowMajor> apply_tangent(
        const Eigen::SparseMatrix<double, Eigen::RowMajor>& K) const;
    /// du = T dq: dq over the retained dofs; prescribed dofs stay zero;
    /// slave dofs get sum w dq over their terminal masters.
    Eigen::VectorXd recover_update(const Eigen::VectorXd& dq) const;
    /// u[s] = sum w u[m] over ALL terminal masters of each kept slave row,
    /// in place on a full displacement vector (constraint re-enforcement).
    void enforce_rows(Eigen::VectorXd& u) const;

private:
    int ndof_ = 0;
    std::vector<char> is_prescribed_;
    std::vector<TieRow> kept_rows_;                 ///< owning copy (SPC-dropped rows removed)
    std::unordered_map<int, const TieRow*> slave_row_;  ///< dof -> kept_rows_ entry
    std::vector<int> dof_to_q_;
    std::vector<int> q_to_dof_;
    /// Compressed T columns of each global dof a in the retained numbering:
    ///   non-slave retained a -> {(q(a), 1)}; prescribed -> {} (empty);
    ///   slave s              -> {(q(m), w)} for each retained master m.
    std::vector<int> t_offset_;                     ///< ndof_ + 1 offsets into t_entries_
    std::vector<std::pair<int, double>> t_entries_;
    /// Reverse view of T: for each retained dof q, the (global dof a, weight)
    /// pairs whose T column contributes to q, sorted by a ascending.
    std::vector<int> src_offset_;                   ///< nretained + 1 into src_entries_
    std::vector<std::pair<int, double>> src_entries_;
};

/**
 * @brief Solve K u = F with tie rows applied by DOF elimination
 * @details Global transform u = T q + u0 (Eq. 23 extends non-slave dofs with
 *          delta_AB; slave rows use the fixed weights of Eq. 22):
 *            (T^T K T) q = T^T (F - K u0)                       (Eq. 25)
 *          - Prescribed (SPC) dofs keep priority: a tie row whose slave dof
 *            is prescribed is dropped; prescribed masters contribute to u0.
 *          - Chained ties (a master dof that is itself a slave dof) are
 *            substituted through the slave rows until only terminal
 *            (non-slave) dofs remain; weights multiply along each path and
 *            contributions to the same terminal dof add up. A cyclic chain
 *            is rejected: returns false.
 *          - The reduced system is solved with SimplicialLDLT and falls back
 *            to SparseLU, mirroring linearstatic_runner.
 * @param K  full stiffness (row-major, prescribed and slave dofs included)
 * @param F  full force vector
 * @param rows  constraint rows (one per slave scalar dof)
 * @param prescribed_dofs / prescribed_values  parallel SPC arrays
 * @param u_out  recovered full displacement vector
 * @param pivot_report optional LDLT pivot diagnostic of the successful LDLT
 *        attempt, with retained equation indices mapped to global dofs. The
 *        report is unavailable when no LDLT factorization succeeded (for
 *        example when only the SparseLU fallback solved) and is retained when
 *        a later fallback succeeds.
 */
bool solve_with_tie_elimination(
    const Eigen::SparseMatrix<double, Eigen::RowMajor>& K,
    const Eigen::VectorXd& F,
    const std::vector<TieRow>& rows,
    const std::vector<int>& prescribed_dofs,
    const Eigen::VectorXd& prescribed_values,
    Eigen::VectorXd& u_out,
    solve::PivotReport* pivot_report = nullptr);

}  // namespace tiemortar
