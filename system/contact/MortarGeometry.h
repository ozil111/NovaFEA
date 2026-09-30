// system/contact/MortarGeometry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Mortar segment-to-segment geometry kernel (Puso & Laursen 2003, IJNME 57).
//
// Pure geometry: no entt/registry dependency — operates on coordinate arrays
// only so that every routine is directly unit-testable (tests/contact/).
//
// Scope (Section 3 / Appendix B of the paper):
//   1. Facet plane construction and orthogonal projection (Eqs. B.1-B.3)
//   2. Convex polygon clipping of projected facets (Eq. B.9, Fig. 3)
//   3. Pallet triangulation of the overlap polygon (Fig. 3(d))
//   4. Gauss-Radau integration on triangular pallets (Eq. 18, [17])
//   5. Inverse mappings to both facet parent domains (Eq. 19)
//   6. Contact weights n_AB^1 / n_AC^2 (Eqs. 20-22)
//
// Linear momentum conservation (Eq. 15/23) holds by construction because both
// facets are integrated over the SAME pallets with the SAME gauss points.

#pragma once

#include <array>
#include <vector>

#include <Eigen/Dense>

namespace mortar {

using Vec3 = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;

/**
 * @brief Surface facet: triangle (nnodes=3) or bilinear quadrilateral (nnodes=4).
 * @details Parent parameterizations:
 *   - quad corners in CCW order at parent (-1,-1), (1,-1), (1,1), (-1,1)
 *   - triangle nodes at parent (0,0), (1,0), (0,1)
 * Node ordering defines the orientation: the center normal (facet_plane)
 * follows the right-hand rule w.r.t. the CCW ordering.
 */
struct Facet {
    std::array<Vec3, 4> x{};
    int nnodes = 4;
};

/**
 * @brief Contact weights of one overlapping (k, l) segment pair (Eqs. 20-22).
 * @details Local node indexing: A, B range over the non-mortar facet k nodes,
 *          C over the mortar facet l nodes. Unused slots (beyond nnodes) are 0.
 *          area is the total overlap polygon area (sum of pallet areas).
 */
struct PairWeights {
    double n1[4][4] = {};  ///< n_AB^1: slave-slave (non-mortar x non-mortar)
    double n2[4][4] = {};  ///< n_AC^2: slave-master (non-mortar x mortar)
    double area = 0.0;     ///< overlap area
};

/**
 * @brief Exact linearization operators of one (k, l) pair (Eqs. 25-43).
 * @details All operators act on the pair-local nodal variation vector
 *            dPhi_kl = [dx^1_1 .. dx^1_4 ; dx^2_1 .. dx^2_4]  (24x1)
 *          (facet k nodes first, then facet l nodes; unused entries zero).
 *          The operators are affine in dPhi, so they are EXACT at the
 *          evaluated configuration for the frozen overlap combinatorics
 *          (same assumption as the paper's Section 4).
 */
struct PairTangentData {
    /// dN_AB^1 = P1[A][B] . dPhi  (scalar weight variation, Eq. 40)
    Eigen::Matrix<double, 24, 1> P1[4][4];
    /// dN_AC^2 = P2[A][C] . dPhi
    Eigen::Matrix<double, 24, 1> P2[4][4];
    /// dg_A = Gmap[A] . dPhi  (3x24 gap-vector variation, Eqs. 26/41-43)
    Eigen::Matrix<double, 3, 24> Gmap[4];
    /// Projected-facet node variations (Eqs. B.4-B.5): rows = 4 nodes x 3.
    Eigen::Matrix<double, 12, 24> E1;  // dx~^1_a = E1 block rows
    Eigen::Matrix<double, 12, 24> E2;  // dx~^2_c = E2 block rows
    /// Overlap-polygon vertex variations (3x24 per vertex, CCW w.r.t. the
    /// non-mortar plane normal; Eq. B.6-B.10). Diagnostic / extension hook.
    std::vector<Eigen::Matrix<double, 3, 24>> Drows;
};

// ---------------------------------------------------------------------------
// Shape functions
// ---------------------------------------------------------------------------

/**
 * @brief Facet shape functions at parent coordinates.
 * @details quad: bilinear N_A = (1 +- xi)(1 +- eta)/4 in the corner order
 *          above; tri: N = [1-xi-eta, xi, eta].
 */
void facet_shape(const Facet& f, const Vec2& xi, double N[4]);

/**
 * @brief Facet shape function derivatives dN/d(xi, eta) at parent coordinates.
 * @details dN[A] = (dN_A/dxi, dN_A/deta); unused slots zeroed.
 */
void facet_shape_grad(const Facet& f, const Vec2& xi, Vec2 dN[4]);

// ---------------------------------------------------------------------------
// Plane projection (Appendix B)
// ---------------------------------------------------------------------------

/**
 * @brief Center point x0 and center normal n of facet f (Eqs. B.1-B.2).
 * @details x0 = sum N_A(0) x_A (facet center); n = normalized
 *          x_,xi(0) x x_,eta(0) — oriented by the facet's CCW node ordering.
 *          Returns false for a degenerate (zero-area) facet.
 */
bool facet_plane(const Facet& f, Vec3& x0, Vec3& n);

/**
 * @brief Orthogonally project the facet nodes onto the plane (x0, n) (Eq. B.3).
 */
Facet project_facet(const Facet& f, const Vec3& x0, const Vec3& n);

// ---------------------------------------------------------------------------
// Convex polygon clipping (Fig. 3(b),(c))
// ---------------------------------------------------------------------------

/**
 * @brief Convex-convex clip of planar CCW polygons (Cyrus-Beck, Eq. B.9).
 * @details Returns the intersection polygon (empty when disjoint). Polygons
 *          are interpreted CCW w.r.t. their own (Newell) normal; degenerate
 *          edge-on-edge contacts yield an empty or zero-area result.
 */
std::vector<Vec3> clip_convex(const std::vector<Vec3>& subject,
                              const std::vector<Vec3>& clip);

/**
 * @brief Planar polygon area via the Newell method (CCW positive).
 */
double polygon_area(const std::vector<Vec3>& poly);

// ---------------------------------------------------------------------------
// Inverse mapping (Eq. 19)
// ---------------------------------------------------------------------------

/**
 * @brief Map a point x (on the facet surface / its plane) to parent coords.
 * @details Triangles: closed form. Quads: Newton on the bilinear map with a
 *          least-squares (3x2) step; converges to ~1e-12 for points on the
 *          facet plane. Returns false when not converged.
 */
bool facet_inverse(const Facet& f, const Vec3& x, Vec2& xi);

// ---------------------------------------------------------------------------
// Nodal averaged normal (Appendix A, Eqs. A.2-A.4)
// ---------------------------------------------------------------------------

/**
 * @brief Nodally averaged normal v_A at the current configuration (Eq. A.4).
 * @details Per attached facet corner j of node A (Eq. A.3):
 *            n'_j(t) = (v_j(t) x v_{j+1}(t)) / ||v_j(0) x v_{j+1}(0)||
 *          with the edge vectors measured from node A, and (Eq. A.4):
 *            v_A(t) = sum_j n'_j(t) / ||sum_j n'_j(0)||
 *          The denominator is the constant reference sum norm, so v_A(0) is
 *          a unit vector and ||v_A(t)|| drifts with deformation (the paper
 *          folds the magnitude into the nodal pressure p_A).
 * @param corner_edges     per corner j: (v_j(t), v_{j+1}(t)) edge vectors from A
 * @param ref_corner_edges per corner j: (v_j(0), v_{j+1}(0)) at reference config
 * @return v_A(t); zero vector when the reference sum norm is degenerate
 */
Vec3 averaged_normal(const std::vector<std::pair<Vec3, Vec3>>& corner_edges,
                     const std::vector<std::pair<Vec3, Vec3>>& ref_corner_edges);

// ---------------------------------------------------------------------------
// Segment-pair integration (Section 3.1, Eqs. 16-22)
// ---------------------------------------------------------------------------

/**
 * @brief Integrate N_A^1 N_B^1 and N_A^1 N_C^2 over the overlap of k and l.
 * @details Both facets are projected onto k's center plane, the projected
 *          facets are clipped, the polygon is triangulated into pallets from
 *          its geometric center, and each pallet is integrated with a
 *          n_gauss-point Gauss-Radau triangle rule (n_gauss in {1, 3, 7}).
 *          When tangent is non-null, the exact linearization operators
 *          (Eqs. 25-43: weight variation P, gap variation Gmap, including the
 *          D_p/E^i pallet operators of Appendix B) are assembled as well.
 *          Returns false when the overlap is empty/degenerate.
 */
bool integrate_segment_pair(const Facet& k, const Facet& l, int n_gauss,
                            PairWeights& out, PairTangentData* tangent = nullptr);

}  // namespace mortar
