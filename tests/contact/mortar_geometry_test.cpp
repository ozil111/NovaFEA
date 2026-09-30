// tests/contact/mortar_geometry_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Mortar geometry kernel unit tests (Puso & Laursen 2003, Section 3 / App. B).
//
// All facets below are CCW when viewed from +z so the center normal is +z.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "contact/MortarGeometry.h"

namespace {

using mortar::Facet;
using mortar::PairWeights;
using mortar::Vec2;
using mortar::Vec3;

constexpr int kQuad = 4;
constexpr int kTri = 3;

// Unit square [0,1]^2 in the z=0 plane, CCW from +z.
Facet unit_square() {
    Facet f;
    f.nnodes = kQuad;
    f.x[0] = Vec3(0.0, 0.0, 0.0);
    f.x[1] = Vec3(1.0, 0.0, 0.0);
    f.x[2] = Vec3(1.0, 1.0, 0.0);
    f.x[3] = Vec3(0.0, 1.0, 0.0);
    return f;
}

// Unit right triangle {(0,0),(1,0),(0,1)} in the z=0 plane.
Facet unit_triangle() {
    Facet f;
    f.nnodes = kTri;
    f.x[0] = Vec3(0.0, 0.0, 0.0);
    f.x[1] = Vec3(1.0, 0.0, 0.0);
    f.x[2] = Vec3(0.0, 1.0, 0.0);
    return f;
}

// Unit square shifted by (0.5, 0, 0): overlap with unit_square is [0.5,1]^2.
Facet shifted_square() {
    Facet f;
    f.nnodes = kQuad;
    f.x[0] = Vec3(0.5, 0.0, 0.0);
    f.x[1] = Vec3(1.5, 0.0, 0.0);
    f.x[2] = Vec3(1.5, 1.0, 0.0);
    f.x[3] = Vec3(0.5, 1.0, 0.0);
    return f;
}

Facet translate(const Facet& f, const Vec3& d) {
    Facet g = f;
    for (int i = 0; i < g.nnodes; ++i) {
        g.x[static_cast<size_t>(i)] += d;
    }
    return g;
}

// ---------------------------------------------------------------------------
// Shape functions
// ---------------------------------------------------------------------------

TEST(MortarShape, QuadBilinearAtCorners) {
    const Facet f = unit_square();
    const double tol = 1e-15;
    double N[4];
    mortar::facet_shape(f, Vec2(-1.0, -1.0), N);
    EXPECT_NEAR(N[0], 1.0, tol);
    EXPECT_NEAR(N[1], 0.0, tol);
    EXPECT_NEAR(N[2], 0.0, tol);
    EXPECT_NEAR(N[3], 0.0, tol);
    mortar::facet_shape(f, Vec2(1.0, 1.0), N);
    EXPECT_NEAR(N[2], 1.0, tol);
    EXPECT_NEAR(N[0] + N[1] + N[2] + N[3], 1.0, tol);
    // Partition of unity at an interior point.
    mortar::facet_shape(f, Vec2(0.3, -0.4), N);
    EXPECT_NEAR(N[0] + N[1] + N[2] + N[3], 1.0, tol);
}

TEST(MortarShape, TriLinearAtCorners) {
    const Facet f = unit_triangle();
    const double tol = 1e-15;
    double N[4];
    mortar::facet_shape(f, Vec2(0.0, 0.0), N);
    EXPECT_NEAR(N[0], 1.0, tol);
    mortar::facet_shape(f, Vec2(1.0, 0.0), N);
    EXPECT_NEAR(N[1], 1.0, tol);
    mortar::facet_shape(f, Vec2(0.3, 0.3), N);
    EXPECT_NEAR(N[0] + N[1] + N[2], 1.0, tol);
}

// ---------------------------------------------------------------------------
// Plane projection (Eqs. B.1-B.3)
// ---------------------------------------------------------------------------

TEST(MortarPlane, FlatQuadCenterAndNormal) {
    const Facet f = unit_square();
    Vec3 x0, n;
    ASSERT_TRUE(mortar::facet_plane(f, x0, n));
    EXPECT_NEAR(x0.x(), 0.5, 1e-14);
    EXPECT_NEAR(x0.y(), 0.5, 1e-14);
    EXPECT_NEAR(x0.z(), 0.0, 1e-14);
    EXPECT_NEAR(n.x(), 0.0, 1e-14);
    EXPECT_NEAR(n.y(), 0.0, 1e-14);
    EXPECT_NEAR(n.z(), 1.0, 1e-14);
}

TEST(MortarPlane, WarpedQuadNormalIsCrossOfCenterTangents) {
    // Nodes: (0,0,0),(1,0,0),(1,1,0.2),(0,1,0).
    // x_,xi(0) = (0.5,0,0.05); x_,eta(0) = (0,0.5,0.05);
    // n ~ (-0.025,-0.025,0.25) normalized.
    Facet f;
    f.nnodes = kQuad;
    f.x[0] = Vec3(0.0, 0.0, 0.0);
    f.x[1] = Vec3(1.0, 0.0, 0.0);
    f.x[2] = Vec3(1.0, 1.0, 0.2);
    f.x[3] = Vec3(0.0, 1.0, 0.0);
    Vec3 x0, n;
    ASSERT_TRUE(mortar::facet_plane(f, x0, n));
    const Vec3 t = f.x[1] + f.x[2] - f.x[0] - f.x[3];  // 4 * x_,xi
    const Vec3 s = f.x[2] + f.x[3] - f.x[0] - f.x[1];  // 4 * x_,eta
    const Vec3 n_expected = t.cross(s).normalized();
    EXPECT_NEAR((n - n_expected).norm(), 0.0, 1e-14);
    // x0 is the average of the four nodes for a bilinear quad.
    const Vec3 x0_expected = 0.25 * (f.x[0] + f.x[1] + f.x[2] + f.x[3]);
    EXPECT_NEAR((x0 - x0_expected).norm(), 0.0, 1e-14);
}

TEST(MortarPlane, ProjectionDropsOutOfPlaneComponent) {
    Facet f = unit_square();
    for (int i = 0; i < 4; ++i) {
        f.x[static_cast<size_t>(i)].z() = 1.0 + 0.1 * i;
    }
    const Vec3 x0(0.5, 0.5, 0.0);
    const Vec3 n(0.0, 0.0, 1.0);
    const Facet g = mortar::project_facet(f, x0, n);
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(g.x[static_cast<size_t>(i)].z(), 0.0, 1e-14);
        EXPECT_NEAR(g.x[static_cast<size_t>(i)].x(), f.x[static_cast<size_t>(i)].x(), 1e-14);
        EXPECT_NEAR(g.x[static_cast<size_t>(i)].y(), f.x[static_cast<size_t>(i)].y(), 1e-14);
    }
}

// ---------------------------------------------------------------------------
// Convex clipping (Eq. B.9 / Fig. 3)
// ---------------------------------------------------------------------------

TEST(MortarClip, IdenticalSquaresFullOverlap) {
    const std::vector<Vec3> poly = mortar::clip_convex(
        {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)},
        {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)});
    EXPECT_NEAR(mortar::polygon_area(poly), 1.0, 1e-12);
}

TEST(MortarClip, HalfShiftedSquaresPartialOverlap) {
    // [0,1]^2 n [0.5,1.5]^2 = [0.5,1]x[0,1], area 0.5.
    const std::vector<Vec3> poly = mortar::clip_convex(
        {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)},
        {Vec3(0.5, 0, 0), Vec3(1.5, 0, 0), Vec3(1.5, 1, 0), Vec3(0.5, 1, 0)});
    EXPECT_NEAR(mortar::polygon_area(poly), 0.5, 1e-12);
}

TEST(MortarClip, TriangleWithinSquare) {
    // Clip triangle {(0.2,0),(1,0),(1,0.8)} lies entirely inside the unit
    // square: the overlap is the triangle itself, area 0.5*0.8*0.8 = 0.32.
    const std::vector<Vec3> poly = mortar::clip_convex(
        {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)},
        {Vec3(0.2, 0, 0), Vec3(1, 0, 0), Vec3(1, 0.8, 0)});
    EXPECT_NEAR(mortar::polygon_area(poly), 0.32, 1e-12);
}

TEST(MortarClip, DisjointIsEmpty) {
    const std::vector<Vec3> poly = mortar::clip_convex(
        {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)},
        {Vec3(2, 0, 0), Vec3(3, 0, 0), Vec3(3, 1, 0), Vec3(2, 1, 0)});
    EXPECT_TRUE(poly.empty() || mortar::polygon_area(poly) < 1e-14);
}

TEST(MortarClip, EdgeOnEdgeTouchingIsDegenerate) {
    // Fig. 27(c) pathological case: squares sharing the edge x=1.
    const std::vector<Vec3> poly = mortar::clip_convex(
        {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)},
        {Vec3(1, 0, 0), Vec3(2, 0, 0), Vec3(2, 1, 0), Vec3(1, 1, 0)});
    EXPECT_TRUE(poly.empty() || mortar::polygon_area(poly) < 1e-12);
}

TEST(MortarClip, PolygonAreaNewell) {
    // Unit square area via Newell (independent of the clipping code path).
    EXPECT_NEAR(mortar::polygon_area(
                    {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)}),
                1.0, 1e-14);
    // Tilted parallelogram spanned by (1,0,1) and (0,1,0): area sqrt(2).
    EXPECT_NEAR(mortar::polygon_area(
                    {Vec3(0, 0, 0), Vec3(1, 0, 1), Vec3(1, 1, 1), Vec3(0, 1, 0)}),
                std::sqrt(2.0), 1e-14);
}

// ---------------------------------------------------------------------------
// Inverse mapping (Eq. 19)
// ---------------------------------------------------------------------------

TEST(MortarInverse, FlatQuadKnownPoint) {
    const Facet f = unit_square();
    // Parent (0.3, -0.4) -> physical (0.65, 0.3, 0).
    Vec2 xi;
    ASSERT_TRUE(mortar::facet_inverse(f, Vec3(0.65, 0.3, 0.0), xi));
    EXPECT_NEAR(xi.x(), 0.3, 1e-12);
    EXPECT_NEAR(xi.y(), -0.4, 1e-12);
}

TEST(MortarInverse, QuadRoundTripOnWarpedFacet) {
    Facet f;
    f.nnodes = kQuad;
    f.x[0] = Vec3(0.0, 0.0, 0.0);
    f.x[1] = Vec3(1.0, 0.0, 0.1);
    f.x[2] = Vec3(1.0, 1.0, 0.0);
    f.x[3] = Vec3(0.0, 1.0, -0.05);
    for (double xi = -0.9; xi <= 0.91; xi += 0.4) {
        for (double eta = -0.9; eta <= 0.91; eta += 0.4) {
            double N[4];
            mortar::facet_shape(f, Vec2(xi, eta), N);
            Vec3 x = Vec3::Zero();
            for (int a = 0; a < 4; ++a) {
                x += N[a] * f.x[static_cast<size_t>(a)];
            }
            Vec2 back;
            ASSERT_TRUE(mortar::facet_inverse(f, x, back)) << "at (" << xi << "," << eta << ")";
            EXPECT_NEAR(back.x(), xi, 1e-10);
            EXPECT_NEAR(back.y(), eta, 1e-10);
        }
    }
}

TEST(MortarInverse, TriClosedFormAndRoundTrip) {
    const Facet f = unit_triangle();
    Vec2 xi;
    ASSERT_TRUE(mortar::facet_inverse(f, Vec3(0.2, 0.3, 0.0), xi));
    EXPECT_NEAR(xi.x(), 0.2, 1e-14);
    EXPECT_NEAR(xi.y(), 0.3, 1e-14);
    // Round trip at several interior points.
    for (double a = 0.1; a <= 0.71; a += 0.3) {
        for (double b = 0.1; a + b <= 0.81; b += 0.3) {
            Vec2 back;
            ASSERT_TRUE(mortar::facet_inverse(f, Vec3(a, b, 0.0), back));
            EXPECT_NEAR(back.x(), a, 1e-14);
            EXPECT_NEAR(back.y(), b, 1e-14);
        }
    }
}

// ---------------------------------------------------------------------------
// Segment-pair integration (Eqs. 16-22)
// ---------------------------------------------------------------------------

// Exact n_AB^1 for two identical unit squares (parallelogram, bilinear x
// bilinear): diag 1/9, edge-adjacent 1/18, opposite 1/36 (physical coords).
constexpr double kQuadDiag = 1.0 / 9.0;
constexpr double kQuadEdge = 1.0 / 18.0;
constexpr double kQuadOpp = 1.0 / 36.0;

// Exact n_AB for two identical unit right triangles (linear x linear):
// diag A/6 = 1/12, off-diagonal A/12 = 1/24 with A = 1/2.
constexpr double kTriDiag = 1.0 / 12.0;
constexpr double kTriEdge = 1.0 / 24.0;

void expect_quad_matrix_exact(const double n[4][4], double tol) {
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            // Diagonals of the quad connectivity: (0,2) and (1,3).
            const double exact = (a == b)        ? kQuadDiag
                                 : (std::abs(a - b) == 2) ? kQuadOpp
                                                          : kQuadEdge;
            EXPECT_NEAR(n[a][b], exact, tol) << "(" << a << "," << b << ")";
        }
    }
}

TEST(MortarWeights, IdenticalSquaresSevenPointExact) {
    PairWeights w;
    ASSERT_TRUE(mortar::integrate_segment_pair(unit_square(), unit_square(), 7, w));
    EXPECT_NEAR(w.area, 1.0, 1e-12);
    expect_quad_matrix_exact(w.n1, 1e-12);
    expect_quad_matrix_exact(w.n2, 1e-12);
}

TEST(MortarWeights, IdenticalTrianglesThreePointExact) {
    PairWeights w;
    ASSERT_TRUE(mortar::integrate_segment_pair(unit_triangle(), unit_triangle(), 3, w));
    EXPECT_NEAR(w.area, 0.5, 1e-12);
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            const double exact = (a == b) ? kTriDiag : kTriEdge;
            EXPECT_NEAR(w.n1[a][b], exact, 1e-12) << "(" << a << "," << b << ")";
            EXPECT_NEAR(w.n2[a][b], exact, 1e-12) << "(" << a << "," << b << ")";
        }
    }
    EXPECT_NEAR(w.n1[0][3], 0.0, 1e-15);
    EXPECT_NEAR(w.n2[3][2], 0.0, 1e-15);
}

TEST(MortarWeights, OnePointRuleSatisfiesPartitionOnParallelogram) {
    // Patch-test accuracy: int N_A^1 dgamma must be exact (1/4 per node) with
    // the 1-point rule on a parallelogram, though n_AB itself is not exact.
    PairWeights w;
    ASSERT_TRUE(mortar::integrate_segment_pair(unit_square(), unit_square(), 1, w));
    for (int a = 0; a < 4; ++a) {
        double s1 = 0.0, s2 = 0.0;
        for (int b = 0; b < 4; ++b) {
            s1 += w.n1[a][b];
            s2 += w.n2[a][b];
        }
        EXPECT_NEAR(s1, 0.25, 1e-14);
        EXPECT_NEAR(s2, 0.25, 1e-14);
    }
    // And the diagonal is NOT exact with one point (rule is only degree 1):
    EXPECT_GT(std::abs(w.n1[0][0] - kQuadDiag), 1e-4);
}

TEST(MortarWeights, ConsistencyConditionEq15OffsetSquares) {
    // Linear momentum conservation (Eq. 15/23): sum_B n_AB^1 - sum_C n_AC^2 = 0.
    PairWeights w;
    ASSERT_TRUE(mortar::integrate_segment_pair(unit_square(), shifted_square(), 7, w));
    EXPECT_NEAR(w.area, 0.5, 1e-12);
    for (int a = 0; a < 4; ++a) {
        double s1 = 0.0, s2 = 0.0;
        for (int b = 0; b < 4; ++b) {
            s1 += w.n1[a][b];
            s2 += w.n2[a][b];
        }
        EXPECT_NEAR(s1 - s2, 0.0, 1e-13) << "node A=" << a;
    }
}

TEST(MortarWeights, ConsistencyConditionEq15WarpedQuads) {
    Facet k;
    k.nnodes = kQuad;
    k.x[0] = Vec3(0.0, 0.0, 0.0);
    k.x[1] = Vec3(1.0, 0.0, 0.0);
    k.x[2] = Vec3(1.0, 1.0, 0.1);
    k.x[3] = Vec3(0.0, 1.0, 0.0);
    Facet l;
    l.nnodes = kQuad;
    l.x[0] = Vec3(0.5, 0.0, 0.02);
    l.x[1] = Vec3(1.5, 0.0, 0.0);
    l.x[2] = Vec3(1.5, 1.0, 0.08);
    l.x[3] = Vec3(0.5, 1.0, 0.05);
    PairWeights w;
    ASSERT_TRUE(mortar::integrate_segment_pair(k, l, 7, w));
    for (int a = 0; a < 4; ++a) {
        double s1 = 0.0, s2 = 0.0;
        for (int b = 0; b < 4; ++b) {
            s1 += w.n1[a][b];
            s2 += w.n2[a][b];
        }
        EXPECT_NEAR(s1 - s2, 0.0, 1e-13) << "node A=" << a;
    }
}

TEST(MortarWeights, QuadTrianglePartitionOnOverlap) {
    // Non-mortar quad k = [0,1]^2, mortar tri l = {(0,0),(1,0),(0,1)}.
    // sum_C n_AC^2 = int_l N_A^1 dA = [5/24, 3/24, 1/24, 3/24] for A=0..3.
    PairWeights w;
    ASSERT_TRUE(mortar::integrate_segment_pair(unit_square(), unit_triangle(), 7, w));
    EXPECT_NEAR(w.area, 0.5, 1e-12);
    const double expect[4] = {5.0 / 24.0, 3.0 / 24.0, 1.0 / 24.0, 3.0 / 24.0};
    for (int a = 0; a < 4; ++a) {
        double s2 = 0.0;
        for (int c = 0; c < 4; ++c) {
            s2 += w.n2[a][c];
        }
        EXPECT_NEAR(s2, expect[a], 1e-12) << "node A=" << a;
    }
}

TEST(MortarWeights, DisjointPairRejected) {
    PairWeights w;
    EXPECT_FALSE(mortar::integrate_segment_pair(unit_square(),
                                                translate(unit_square(), Vec3(2, 0, 0)), 7, w));
    EXPECT_FALSE(mortar::integrate_segment_pair(unit_square(), unit_square(), 5, w))
        << "unsupported rule must be rejected";
}

// ---------------------------------------------------------------------------
// Nodal averaged normal (Appendix A, Eqs. A.2-A.4)
// ---------------------------------------------------------------------------

// Corner edges of an interior node of a flat 2x2 quad grid in the z=0 plane:
// 4 attached facets in CCW neighbor order (E, N, W, S), each contributing the
// two edge vectors from A; every cross product v_j x v_{j+1} points +z.
std::vector<std::pair<Vec3, Vec3>> flat_interior_corner_edges() {
    return {
        {Vec3(1, 0, 0), Vec3(0, 1, 0)},   // facet to +x+y quadrant
        {Vec3(0, 1, 0), Vec3(-1, 0, 0)},  // facet to -x+y
        {Vec3(-1, 0, 0), Vec3(0, -1, 0)}, // facet to -x-y
        {Vec3(0, -1, 0), Vec3(1, 0, 0)},  // facet to +x-y
    };
}

TEST(MortarNormal, FlatInteriorNodeUnitNormalAtReference) {
    const auto e = flat_interior_corner_edges();
    const Vec3 v = mortar::averaged_normal(e, e);
    // A.4 normalizes at t=0: v_A(0) is a unit vector along (0,0,1).
    EXPECT_NEAR(v.norm(), 1.0, 1e-14);
    EXPECT_NEAR(v.x(), 0.0, 1e-14);
    EXPECT_NEAR(v.y(), 0.0, 1e-14);
    EXPECT_NEAR(v.z(), 1.0, 1e-14);
}

TEST(MortarNormal, WarpedNodeAveragesFacetNormals) {
    // Two flat corners with n=(0,0,1) and two tilted 30 deg about x:
    // n = (0, sin30, cos30). v_A(0) = normalized mean direction.
    const auto base = flat_interior_corner_edges();
    const double c30 = std::cos(M_PI / 6.0);
    const double s30 = std::sin(M_PI / 6.0);
    auto tilted = base;
    for (int j = 2; j < 4; ++j) {
        // Rotate the two in-plane edge vectors about the x axis by -30 deg
        // (tilting the corner normal toward +y).
        for (int k = 0; k < 2; ++k) {
            Vec3& v = (k == 0) ? tilted[static_cast<size_t>(j)].first
                               : tilted[static_cast<size_t>(j)].second;
            const double y = v.y();
            const double z = v.z();
            v.y() = c30 * y + s30 * z;
            v.z() = -s30 * y + c30 * z;
        }
    }
    const Vec3 v = mortar::averaged_normal(tilted, tilted);
    // Sum of corner normals: 2*(0,0,1) + 2*(0,s30,c30) normalized.
    const Vec3 expect = Vec3(0, 2 * s30, 2 + 2 * c30).normalized();
    EXPECT_NEAR((v - expect).norm(), 0.0, 1e-14);
}

TEST(MortarNormal, RotatedConfigRotatesTheNormal) {
    // Rigid rotation of the current edges rotates v_A accordingly; the
    // reference denominator stays fixed (Eq. A.4 uses reference norms only).
    const auto ref = flat_interior_corner_edges();
    // 90 deg rotation about x: (x,y,z) -> (x,-z,y).
    auto cur = ref;
    for (auto& c : cur) {
        auto rot = [](const Vec3& v) {
            return Vec3(v.x(), -v.z(), v.y());
        };
        c = {rot(c.first), rot(c.second)};
    }
    const Vec3 v = mortar::averaged_normal(cur, ref);
    EXPECT_NEAR((v - Vec3(0, -1, 0)).norm(), 0.0, 1e-14);
}

TEST(MortarNormal, MagnitudeDriftFoldsIntoPressure) {
    // Stretch the current edges by 2 in-plane: each corner cross product
    // scales by 4 while the reference norms stay fixed -> ||v_A|| = 4 at the
    // reference-normalized convention... after the A.4 denominator
    // (reference sum norm = 4), v_A = 4*(0,0,1)/... verify direction + norm 4.
    auto cur = flat_interior_corner_edges();
    for (auto& c : cur) {
        c.first *= 2.0;
        c.second *= 2.0;
    }
    const auto ref = flat_interior_corner_edges();
    const Vec3 v = mortar::averaged_normal(cur, ref);
    EXPECT_NEAR(v.norm(), 4.0, 1e-14);
    EXPECT_NEAR(v.z() / v.norm(), 1.0, 1e-14);
}

}  // namespace
