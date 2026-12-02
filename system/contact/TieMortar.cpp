// system/contact/TieMortar.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Dual mortar S2S tie kernel (Puso 2004). See TieMortar.h for the scope.

#include "contact/TieMortar.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>

#include <Eigen/SparseCholesky>
// Eigen 3.4.0 的 MetisSupport.h 使用 std::cerr 但未包含 <iostream>，需先补上
#include <iostream>
#include <Eigen/MetisSupport>
#include <Eigen/SparseLU>

namespace tiemortar {

namespace {

constexpr double kMassEps = 1e-12;    // singular mass-matrix guard
constexpr double kWeightEps = 1e-12;  // relative drop tolerance for W entries

// Axis-aligned bounding box of a facet.
struct BBox {
    mortar::Vec3 lo = mortar::Vec3::Constant(std::numeric_limits<double>::infinity());
    mortar::Vec3 hi = mortar::Vec3::Constant(-std::numeric_limits<double>::infinity());
};

BBox facet_bbox(const Facet& f) {
    BBox b;
    for (int i = 0; i < f.nnodes; ++i) {
        b.lo = b.lo.cwiseMin(f.x[static_cast<size_t>(i)]);
        b.hi = b.hi.cwiseMax(f.x[static_cast<size_t>(i)]);
    }
    return b;
}

BBox tie_facet_bbox(const TieFacet& f) {
    BBox b;
    for (int i = 0; i < f.nnodes; ++i) {
        b.lo = b.lo.cwiseMin(f.x[static_cast<size_t>(i)]);
        b.hi = b.hi.cwiseMax(f.x[static_cast<size_t>(i)]);
    }
    return b;
}

// Linear-facet view of a tie facet (only valid for nnodes <= 4).
Facet to_linear_facet(const TieFacet& f) {
    Facet g;
    g.nnodes = f.nnodes;
    for (int i = 0; i < f.nnodes; ++i) {
        g.x[static_cast<size_t>(i)] = f.x[static_cast<size_t>(i)];
    }
    return g;
}

// True when two AABBs overlap (touching counts as overlapping so that
// edge-adjacent facets still enter the exact clipping screen).
bool bbox_overlap(const BBox& a, const BBox& b) {
    for (int d = 0; d < 3; ++d) {
        if (a.hi[d] < b.lo[d] || b.hi[d] < a.lo[d]) {
            return false;
        }
    }
    return true;
}

bool parallelogram(const Facet& f) {
    return f.nnodes == 4 &&
        ((f.x[0] + f.x[2]) - (f.x[1] + f.x[3])).norm() <=
            1e-9 * ((f.x[2] - f.x[0]).norm() + (f.x[3] - f.x[1]).norm());
}

// Exact (2x2 Gauss) surface area of a planar bilinear quad facet: the planar
// surface Jacobian |x_xi x x_eta| is bilinear, which 2x2 Gauss integrates
// exactly (same quadrature as build_dual_basis).
double quad_area(const Facet& f) {
    constexpr double g = 0.57735026918962576451;  // 1/sqrt(3)
    const double pts[2] = {-g, g};
    double area = 0.0;
    for (int pi = 0; pi < 2; ++pi) {
        for (int pj = 0; pj < 2; ++pj) {
            mortar::Vec2 dN[4];
            mortar::facet_shape_grad(f, mortar::Vec2(pts[pi], pts[pj]), dN);
            mortar::Vec3 t = mortar::Vec3::Zero();
            mortar::Vec3 s = mortar::Vec3::Zero();
            for (int i = 0; i < 4; ++i) {
                t += dN[i].x() * f.x[static_cast<size_t>(i)];
                s += dN[i].y() * f.x[static_cast<size_t>(i)];
            }
            area += t.cross(s).norm();
        }
    }
    return area;
}

// Surface Jacobian |x_xi x x_eta| of a planar quad at parent coordinates
// (constant for parallelograms, varies for general quads).
double quad_point_jacobian(const Facet& f, const mortar::Vec2& xi) {
    mortar::Vec2 dN[4];
    mortar::facet_shape_grad(f, xi, dN);
    mortar::Vec3 t = mortar::Vec3::Zero();
    mortar::Vec3 s = mortar::Vec3::Zero();
    for (int i = 0; i < 4; ++i) {
        t += dN[i].x() * f.x[static_cast<size_t>(i)];
        s += dN[i].y() * f.x[static_cast<size_t>(i)];
    }
    return t.cross(s).norm();
}

// Evaluate the master's own interpolation at a sample projected onto the
// slave plane. The slave sample rule is independent of the master face type.
// When grad is non-null it receives the in-plane (global-coordinates)
// gradient of each master shape function at the same point (parallel facets:
// the projection shifts all master nodes equally, so eu/ev and the gradient
// are unchanged by it).
bool projected_master_shape(const Facet& m, const mortar::Vec3& x,
                            const mortar::Vec3& origin,
                            const mortar::Vec3& normal, double N[4],
                            mortar::Vec3 grad[4] = nullptr) {
    if (m.nnodes != 3 && m.nnodes != 4) return false;
    mortar::Vec3 p[4];
    for (int i = 0; i < m.nnodes; ++i) {
        p[i] = m.x[i] - normal * normal.dot(m.x[i] - origin);
    }
    // eu/ev parameterize the map: constant for triangles and parallelogram
    // quads (affine); for a general planar quad (s42 native rule: the master
    // provides its own interpolation) they become the bilinear map
    // derivatives at the inverted sample coordinates.
    mortar::Vec3 c, eu, ev;
    double u = 0.0, v = 0.0;
    bool general_quad = false;
    if (m.nnodes == 3) {
        c = p[0]; eu = p[1] - p[0]; ev = p[2] - p[0];
    } else if (parallelogram(m)) {
        c = 0.25 * (p[0] + p[1] + p[2] + p[3]);
        eu = 0.25 * (p[1] - p[0] + p[2] - p[3]);
        ev = 0.25 * (p[3] - p[0] + p[2] - p[1]);
    } else {
        // General planar quad: the projected bilinear map is not affine, so
        // invert it with Newton iterations in an in-plane frame (the same
        // reconstruction as the s42 native-weight evidence).
        general_quad = true;
        mortar::Vec3 e1 = p[2] - p[0];
        e1 -= normal * normal.dot(e1);
        const double len = e1.norm();
        if (len <= 0.0) return false;
        e1 /= len;
        const mortar::Vec3 e2 = normal.cross(e1);
        double qa[4], qb[4];
        for (int i = 0; i < 4; ++i) {
            const mortar::Vec3 d = p[i] - origin;
            qa[i] = d.dot(e1);
            qb[i] = d.dot(e2);
        }
        const mortar::Vec3 dx = x - origin;
        const double X = dx.dot(e1);
        const double Y = dx.dot(e2);
        for (int it = 0; it < 15; ++it) {
            double ni[4];
            mortar::Vec2 dN[4];
            mortar::facet_shape(m, mortar::Vec2(u, v), ni);
            mortar::facet_shape_grad(m, mortar::Vec2(u, v), dN);
            double rx = -X, ry = -Y;
            double j11 = 0.0, j12 = 0.0, j21 = 0.0, j22 = 0.0;
            for (int i = 0; i < 4; ++i) {
                rx += ni[i] * qa[i];
                ry += ni[i] * qb[i];
                j11 += dN[i].x() * qa[i];
                j12 += dN[i].y() * qa[i];
                j21 += dN[i].x() * qb[i];
                j22 += dN[i].y() * qb[i];
            }
            const double jdet = j11 * j22 - j12 * j21;
            if (!std::isfinite(jdet) || jdet == 0.0) return false;
            u -= (j22 * rx - j12 * ry) / jdet;
            v -= (j11 * ry - j21 * rx) / jdet;
            if (!std::isfinite(u) || !std::isfinite(v)) return false;
        }
        // A sample outside this master facet (incl. Newton divergence).
        if (!(std::abs(u) <= 1.0 + 1e-10 && std::abs(v) <= 1.0 + 1e-10)) {
            return false;
        }
        // Gradient base: bilinear map derivatives at the solution.
        mortar::Vec2 dNg[4];
        mortar::facet_shape_grad(m, mortar::Vec2(u, v), dNg);
        eu = mortar::Vec3::Zero();
        ev = mortar::Vec3::Zero();
        for (int i = 0; i < 4; ++i) {
            eu += dNg[i].x() * p[i];
            ev += dNg[i].y() * p[i];
        }
    }
    if (!general_quad) {
        const mortar::Vec3 dx = x - c;
        const double d00 = eu.dot(eu), d01 = eu.dot(ev), d11 = ev.dot(ev);
        const double det = d00 * d11 - d01 * d01;
        if (det <= 1e-24 * d00 * d11) return false;
        u = (d11 * dx.dot(eu) - d01 * dx.dot(ev)) / det;
        v = (d00 * dx.dot(ev) - d01 * dx.dot(eu)) / det;
    }
    if (m.nnodes == 3) {
        N[0] = 1.0 - u - v; N[1] = u; N[2] = v; N[3] = 0.0;
        if (!(N[0] >= -1e-10 && N[1] >= -1e-10 && N[2] >= -1e-10)) {
            return false;
        }
    } else {
        if (std::abs(u) > 1.0 + 1e-10 || std::abs(v) > 1.0 + 1e-10) return false;
        mortar::facet_shape(m, mortar::Vec2(u, v), N);
    }
    if (grad == nullptr) {
        return true;
    }
    // grad_B . eu = dN_B/du, grad_B . ev = dN_B/dv  (2x2 Gram solve).
    double dNdu[4], dNdv[4];
    if (m.nnodes == 3) {
        dNdu[0] = -1.0; dNdu[1] = 1.0; dNdu[2] = 0.0; dNdu[3] = 0.0;
        dNdv[0] = -1.0; dNdv[1] = 0.0; dNdv[2] = 1.0; dNdv[3] = 0.0;
    } else {
        mortar::Vec2 dg[4];
        mortar::facet_shape_grad(m, mortar::Vec2(u, v), dg);
        for (int i = 0; i < 4; ++i) {
            dNdu[i] = dg[i].x();
            dNdv[i] = dg[i].y();
        }
    }
    const double d00 = eu.dot(eu), d01 = eu.dot(ev), d11 = ev.dot(ev);
    const double det = d00 * d11 - d01 * d01;
    if (det <= 1e-24 * d00 * d11) return false;
    for (int B = 0; B < m.nnodes; ++B) {
        const double a = (d11 * dNdu[B] - d01 * dNdv[B]) / det;
        const double b = (d00 * dNdv[B] - d01 * dNdu[B]) / det;
        grad[B] = a * eu + b * ev;
    }
    return true;
}

// Tie-facet version of projected_master_shape: linear facets delegate to the
// verified routine (identical numerics); T6/Q8 facets invert their own map by
// Newton iterations in the slave plane (curved edges included).
bool projected_master_shape_quad(const TieFacet& m, const mortar::Vec3& x,
                                 const mortar::Vec3& origin,
                                 const mortar::Vec3& normal, double N[8],
                                 mortar::Vec3 grad[8] = nullptr,
                                 mortar::Vec2* xi_out = nullptr) {
    if (m.nnodes <= 4) {
        const Facet g = to_linear_facet(m);
        double N4[4] = {};
        mortar::Vec3 g4[4];
        if (!projected_master_shape(g, x, origin, normal, N4,
                                    grad != nullptr ? g4 : nullptr)) {
            return false;
        }
        for (int i = 0; i < 8; ++i) {
            N[i] = (i < 4) ? N4[i] : 0.0;
            if (grad != nullptr) {
                if (i < 4) {
                    grad[i] = g4[i];
                } else {
                    grad[i].setZero();
                }
            }
        }
        return true;
    }
    if (m.nnodes != 6 && m.nnodes != 8) {
        return false;
    }
    mortar::Vec3 p[8];
    for (int i = 0; i < m.nnodes; ++i) {
        p[i] = m.x[static_cast<size_t>(i)] -
               normal * normal.dot(m.x[static_cast<size_t>(i)] - origin);
    }
    // In-plane frame for the Newton solve (same reconstruction as the
    // general-quad branch above).
    mortar::Vec3 e1 = p[2] - p[0];
    e1 -= normal * normal.dot(e1);
    const double len = e1.norm();
    if (len <= 0.0) return false;
    e1 /= len;
    const mortar::Vec3 e2 = normal.cross(e1);
    double qa[8], qb[8];
    for (int i = 0; i < m.nnodes; ++i) {
        const mortar::Vec3 d = p[i] - origin;
        qa[i] = d.dot(e1);
        qb[i] = d.dot(e2);
    }
    const mortar::Vec3 dx = x - origin;
    const double X = dx.dot(e1);
    const double Y = dx.dot(e2);
    double u = (m.nnodes == 6) ? 1.0 / 3.0 : 0.0;
    double v = (m.nnodes == 6) ? 1.0 / 3.0 : 0.0;
    for (int it = 0; it < 25; ++it) {
        double ni[8];
        mortar::Vec2 dN[8];
        tie_facet_shape(m, mortar::Vec2(u, v), ni);
        tie_facet_shape_grad(m, mortar::Vec2(u, v), dN);
        double rx = -X, ry = -Y;
        double j11 = 0.0, j12 = 0.0, j21 = 0.0, j22 = 0.0;
        for (int i = 0; i < m.nnodes; ++i) {
            rx += ni[i] * qa[i];
            ry += ni[i] * qb[i];
            j11 += dN[i].x() * qa[i];
            j12 += dN[i].y() * qa[i];
            j21 += dN[i].x() * qb[i];
            j22 += dN[i].y() * qb[i];
        }
        const double jdet = j11 * j22 - j12 * j21;
        if (!std::isfinite(jdet) || jdet == 0.0) return false;
        const double du = (j22 * rx - j12 * ry) / jdet;
        const double dv = (j11 * ry - j21 * rx) / jdet;
        if (!std::isfinite(du) || !std::isfinite(dv)) return false;
        u -= du;
        v -= dv;
        if (!std::isfinite(u) || !std::isfinite(v)) return false;
        if (std::abs(du) + std::abs(dv) < 1e-14) break;
    }
    if (m.nnodes == 6) {
        if (!(u >= -1e-10 && v >= -1e-10 && u + v <= 1.0 + 1e-10)) return false;
    } else if (!(std::abs(u) <= 1.0 + 1e-10 && std::abs(v) <= 1.0 + 1e-10)) {
        return false;
    }
    tie_facet_shape(m, mortar::Vec2(u, v), N);
    if (xi_out != nullptr) *xi_out = mortar::Vec2(u, v);
    if (grad == nullptr) {
        return true;
    }
    mortar::Vec2 dNg[8];
    tie_facet_shape_grad(m, mortar::Vec2(u, v), dNg);
    mortar::Vec3 eu = mortar::Vec3::Zero();
    mortar::Vec3 ev = mortar::Vec3::Zero();
    for (int i = 0; i < m.nnodes; ++i) {
        eu += dNg[i].x() * p[i];
        ev += dNg[i].y() * p[i];
    }
    const double d00 = eu.dot(eu), d01 = eu.dot(ev), d11 = ev.dot(ev);
    const double det = d00 * d11 - d01 * d01;
    if (det <= 1e-24 * d00 * d11) return false;
    for (int B = 0; B < m.nnodes; ++B) {
        const double a = (d11 * dNg[B].x() - d01 * dNg[B].y()) / det;
        const double b = (d00 * dNg[B].y() - d01 * dNg[B].x()) / det;
        grad[B] = a * eu + b * ev;
    }
    for (int B = m.nnodes; B < 8; ++B) {
        grad[B].setZero();
    }
    return true;
}

// Retained-gap coupling of a quadratic master uses the linear gradient of its
// corner nodes (S55 for Q8, S56 for T6): the scalar interpolation keeps the
// native rule, but the master-normal -> slave-tangential coupling follows the
// corner map evaluated at the same projected parent coordinates — the
// four-corner Q4 bilinear map for Q8, the three-corner T3 constant map for T6.
// Midnode gradients are zero; a degenerate corner map falls back to the
// caller's quadratic gradient.
bool facet_corner_gap_gradient(const TieFacet& m, const mortar::Vec2& xi,
                               const mortar::Vec3& origin,
                               const mortar::Vec3& normal,
                               mortar::Vec3 grad[8]) {
    if (m.nnodes != 6 && m.nnodes != 8) return false;
    const int ncorner = (m.nnodes == 6) ? 3 : 4;
    TieFacet c;
    c.nnodes = ncorner;
    for (int i = 0; i < ncorner; ++i) {
        c.x[static_cast<size_t>(i)] =
            m.x[static_cast<size_t>(i)] -
            normal * normal.dot(m.x[static_cast<size_t>(i)] - origin);
    }
    mortar::Vec2 dN[8];
    tie_facet_shape_grad(c, xi, dN);
    mortar::Vec3 eu = mortar::Vec3::Zero();
    mortar::Vec3 ev = mortar::Vec3::Zero();
    for (int i = 0; i < ncorner; ++i) {
        eu += dN[i].x() * c.x[static_cast<size_t>(i)];
        ev += dN[i].y() * c.x[static_cast<size_t>(i)];
    }
    const double d00 = eu.dot(eu), d01 = eu.dot(ev), d11 = ev.dot(ev);
    const double det = d00 * d11 - d01 * d01;
    if (!(det > 1e-24 * d00 * d11) || !std::isfinite(det)) return false;
    for (int B = 0; B < ncorner; ++B) {
        const double a = (d11 * dN[B].x() - d01 * dN[B].y()) / det;
        const double b = (d00 * dN[B].y() - d01 * dN[B].x()) / det;
        grad[B] = a * eu + b * ev;
    }
    for (int B = ncorner; B < 8; ++B) grad[B].setZero();
    return true;
}


// Order in which the intersection reads the six master nodes: corners
// (2,1,0) and midsides (12,01,20).
constexpr int kT6SolvePerm[6] = {1, 2, 0, 4, 5, 3};
// Order in which the sample point and its tangents accumulate the slave nodes.
constexpr int kT6SamplePerm[6] = {2, 1, 0, 4, 3, 5};
// T6 n=9 lattice: point (i,j) sits at (a + i h, a + j h).
constexpr double kT6RuleA = 0.03973296322692681;
constexpr double kT6RuleH = (1.0 - 3.0 * kT6RuleA) / 8.0;

double tie_distance(const mortar::Vec3& a, const mortar::Vec3& b) {
    const double dx = a.x() - b.x();
    const double dy = a.y() - b.y();
    const double dz = a.z() - b.z();
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// Normalization used by the S56 chain (fma -> correctly rounded, matching the
// reference's explicit fma call).
mortar::Vec3 tie_normalize_fma(const mortar::Vec3& v) {
    const double inv = 1.0 / std::sqrt(std::fma(
                                 v.z(), v.z(),
                                 std::fma(v.x(), v.x(), v.y() * v.y())));
    return v * inv;
}

// Single-seed line/T6 intersection (t6_single_seed.py) plus the signed
// projection distance of the sample used for the candidate comparison.
bool t6_projection_distance(const TieFacet& m, const mortar::Vec3& q,
                            const mortar::Vec3& normal, double& distance) {
    std::array<mortar::Vec3, 6> p{};
    for (int k = 0; k < 6; ++k) {
        p[static_cast<size_t>(k)] =
            m.x[static_cast<size_t>(kT6SolvePerm[k])];
    }
    // Frame-swap-free copy: q and normal stay in the original frame, so the
    // sampled position used for the distance must be reconstructed there too
    // (t6_single_seed.py's original_p).
    const std::array<mortar::Vec3, 6> p_original = p;
    double length = std::numeric_limits<double>::infinity();
    static constexpr int ea[3] = {0, 1, 2};
    static constexpr int eb[3] = {1, 2, 0};
    static constexpr int em[3] = {3, 4, 5};
    for (int e = 0; e < 3; ++e) {
        const double l =
            tie_distance(p[static_cast<size_t>(ea[e])],
                         p[static_cast<size_t>(em[e])]) +
            tie_distance(p[static_cast<size_t>(em[e])],
                         p[static_cast<size_t>(eb[e])]);
        if (l < length) length = l;
    }
    const double tolerance = 1e-10;
    mortar::Vec3 qq = q;
    mortar::Vec3 d = normal;
    if (std::abs(d.x()) > 0.10000000149011612) {
        qq = mortar::Vec3(q.y(), q.z(), q.x());  // (y,z,x)
        d = mortar::Vec3(d.y(), d.z(), d.x());
        for (auto& n : p) {
            n = mortar::Vec3(n.y(), n.z(), n.x());
        }
    } else if (std::abs(d.y()) > 0.10000000149011612) {
        qq = mortar::Vec3(q.x(), q.z(), q.y());  // (x,z,y)
        d = mortar::Vec3(d.x(), d.z(), d.y());
        for (auto& n : p) {
            n = mortar::Vec3(n.x(), n.z(), n.y());
        }
    }
    if (d.z() == 0.0) return false;
    const double rx = d.x() / d.z();
    const double ry = d.y() / d.z();
    const double x0 = (qq.z() - p[0].z()) * rx - qq.x() + p[0].x();
    const double y0 = (qq.z() - p[0].z()) * ry - qq.y() + p[0].y();
    const double x1 = (p[0].z() - p[1].z()) * rx - p[0].x() + p[1].x();
    const double x2 = (p[0].z() - p[2].z()) * rx - p[0].x() + p[2].x();
    const double y1 = (p[0].z() - p[1].z()) * ry - p[0].y() + p[1].y();
    const double y2 = (p[0].z() - p[2].z()) * ry - p[0].y() + p[2].y();
    const double determinant = x1 * y2 - x2 * y1;
    double u = -((y2 * x0 - x2 * y0) / determinant);
    double v = -((y1 * x0 - x1 * y0) / determinant);
    if (u < -2.22e-16 || v <= -2.22e-16 || (1.0 - u) - v < -2.22e-16) {
        u = 1.0 / 3.0;
        v = 1.0 / 3.0;
    }
    double xs[6], ys[6];
    for (int i = 0; i < 6; ++i) {
        xs[i] = p[static_cast<size_t>(i)].x() - rx * p[static_cast<size_t>(i)].z();
        ys[i] = p[static_cast<size_t>(i)].y() - ry * p[static_cast<size_t>(i)].z();
    }
    const double a0 = (qq.z() - p[0].z()) * rx - qq.x() + p[0].x();
    const double b0 = (qq.z() - p[0].z()) * ry - qq.y() + p[0].y();
    const double a1 = -(xs[1] + xs[0] * 3.0) + xs[3] * 4.0;
    const double a2 = -(xs[0] * 3.0 + xs[2]) + xs[5] * 4.0;
    const double a3 = ((xs[0] * 4.0 - xs[3] * 4.0) + xs[4] * 4.0) - xs[5] * 4.0;
    const double a4 = (xs[1] * 2.0 + xs[0] * 2.0) - xs[3] * 4.0;
    const double a5 = (xs[0] * 2.0 + xs[2] * 2.0) - xs[5] * 4.0;
    const double b1 = -(ys[1] + ys[0] * 3.0) + ys[3] * 4.0;
    const double b2 = -(ys[0] * 3.0 + ys[2]) + ys[5] * 4.0;
    const double b3 = ((ys[0] * 4.0 - ys[3] * 4.0) + ys[4] * 4.0) - ys[5] * 4.0;
    const double b4 = (ys[1] * 2.0 + ys[0] * 2.0) - ys[3] * 4.0;
    const double b5 = (ys[0] * 2.0 + ys[2] * 2.0) - ys[5] * 4.0;
    double f = a1 * u + a0 + a2 * v + a3 * u * v + a4 * u * u + a5 * v * v;
    double g = b1 * u + b0 + b2 * v + u * v * b3 + u * u * b4 + v * v * b5;
    int iteration = 0;
    while (std::sqrt(f * f + g * g) > length * 1e-10 && iteration < 13) {
        const double j11 = v * a3 + a1 + (a4 + a4) * u;
        const double j12 = u * a3 + a2 + (a5 + a5) * v;
        const double j21 = v * b3 + b1 + (b4 + b4) * u;
        const double j22 = u * b3 + b2 + (b5 + b5) * v;
        const double inv = 1.0 / (j11 * j22 - j12 * j21);
        u = u - (j22 * f - j12 * g) * inv;
        v = v - inv * (-f * j21 + g * j11);
        f = a1 * u + a0 + a2 * v + a3 * u * v + a4 * u * u + a5 * v * v;
        g = b1 * u + b0 + b2 * v + u * v * b3 + u * u * b4 + v * v * b5;
        ++iteration;
    }
    if (!(u >= -2 * tolerance && v > -2 * tolerance &&
          (1.0 - u) - v >= -2 * tolerance && iteration < 13)) {
        return false;
    }
    const double t = (1.0 - u) - v;
    const double sh[6] = {(t + t) * (t - 0.5),
                          (u - 0.5) * (2.0 * u),
                          (v - 0.5) * (2.0 * v),
                          u * (4.0 * t),
                          v * (4.0 * u),
                          t * (4.0 * v)};
    mortar::Vec3 position = mortar::Vec3::Zero();
    for (int k = 0; k < 6; ++k) {
        position += sh[k] * p_original[static_cast<size_t>(k)];
    }
    const double t0 = (position.x() - q.x()) * normal.x();
    const double t1 = (position.y() - q.y()) * normal.y();
    const double t2 = (position.z() - q.z()) * normal.z();
    distance = -((t0 + t1) + t2);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Tie facet geometry (T3/Q4/T6/Q8)
// ---------------------------------------------------------------------------

void tie_facet_shape(const TieFacet& f, const mortar::Vec2& xi, double N[8]) {
    for (int i = 0; i < 8; ++i) N[i] = 0.0;
    const double s = xi.x();
    const double t = xi.y();
    if (f.nnodes == 3) {
        N[0] = 1.0 - s - t;
        N[1] = s;
        N[2] = t;
        return;
    }
    if (f.nnodes == 4) {
        N[0] = 0.25 * (1.0 - s) * (1.0 - t);
        N[1] = 0.25 * (1.0 + s) * (1.0 - t);
        N[2] = 0.25 * (1.0 + s) * (1.0 + t);
        N[3] = 0.25 * (1.0 - s) * (1.0 + t);
        return;
    }
    if (f.nnodes == 6) {
        // T6: barycentric corners L1 = 1 - s - t, L2 = s, L3 = t;
        // midnodes at (0.5,0), (0.5,0.5), (0,0.5).
        const double L1 = 1.0 - s - t;
        const double L2 = s;
        const double L3 = t;
        N[0] = L1 * (2.0 * L1 - 1.0);
        N[1] = L2 * (2.0 * L2 - 1.0);
        N[2] = L3 * (2.0 * L3 - 1.0);
        N[3] = 4.0 * L1 * L2;
        N[4] = 4.0 * L2 * L3;
        N[5] = 4.0 * L3 * L1;
        return;
    }
    if (f.nnodes == 8) {
        // Q8 serendipity: corners at (-1,-1),(1,-1),(1,1),(-1,1);
        // midnodes at (0,-1),(1,0),(0,1),(-1,0).
        static constexpr double cs[4] = {-1.0, 1.0, 1.0, -1.0};
        static constexpr double ct[4] = {-1.0, -1.0, 1.0, 1.0};
        for (int i = 0; i < 4; ++i) {
            N[i] = 0.25 * (1.0 + cs[i] * s) * (1.0 + ct[i] * t) *
                   (cs[i] * s + ct[i] * t - 1.0);
        }
        N[4] = 0.5 * (1.0 - s * s) * (1.0 - t);
        N[5] = 0.5 * (1.0 + s) * (1.0 - t * t);
        N[6] = 0.5 * (1.0 - s * s) * (1.0 + t);
        N[7] = 0.5 * (1.0 - s) * (1.0 - t * t);
    }
}

void tie_facet_shape_grad(const TieFacet& f, const mortar::Vec2& xi,
                          mortar::Vec2 dN[8]) {
    for (int i = 0; i < 8; ++i) dN[i].setZero();
    const double s = xi.x();
    const double t = xi.y();
    if (f.nnodes == 3) {
        dN[0] = mortar::Vec2(-1.0, -1.0);
        dN[1] = mortar::Vec2(1.0, 0.0);
        dN[2] = mortar::Vec2(0.0, 1.0);
        return;
    }
    if (f.nnodes == 4) {
        dN[0] = mortar::Vec2(-0.25 * (1.0 - t), -0.25 * (1.0 - s));
        dN[1] = mortar::Vec2(0.25 * (1.0 - t), -0.25 * (1.0 + s));
        dN[2] = mortar::Vec2(0.25 * (1.0 + t), 0.25 * (1.0 + s));
        dN[3] = mortar::Vec2(-0.25 * (1.0 + t), 0.25 * (1.0 - s));
        return;
    }
    if (f.nnodes == 6) {
        const double L1 = 1.0 - s - t;
        const double L2 = s;
        const double L3 = t;
        const mortar::Vec2 dL1(-1.0, -1.0);
        const mortar::Vec2 dL2(1.0, 0.0);
        const mortar::Vec2 dL3(0.0, 1.0);
        dN[0] = (4.0 * L1 - 1.0) * dL1;
        dN[1] = (4.0 * L2 - 1.0) * dL2;
        dN[2] = (4.0 * L3 - 1.0) * dL3;
        dN[3] = 4.0 * (L2 * dL1 + L1 * dL2);
        dN[4] = 4.0 * (L3 * dL2 + L2 * dL3);
        dN[5] = 4.0 * (L1 * dL3 + L3 * dL1);
        return;
    }
    if (f.nnodes == 8) {
        static constexpr double cs[4] = {-1.0, 1.0, 1.0, -1.0};
        static constexpr double ct[4] = {-1.0, -1.0, 1.0, 1.0};
        for (int i = 0; i < 4; ++i) {
            dN[i] = mortar::Vec2(
                0.25 * cs[i] * (1.0 + ct[i] * t) *
                    (2.0 * cs[i] * s + ct[i] * t),
                0.25 * ct[i] * (1.0 + cs[i] * s) *
                    (cs[i] * s + 2.0 * ct[i] * t));
        }
        dN[4] = mortar::Vec2(-s * (1.0 - t), -0.5 * (1.0 - s * s));
        dN[5] = mortar::Vec2(0.5 * (1.0 - t * t), -(1.0 + s) * t);
        dN[6] = mortar::Vec2(-s * (1.0 + t), 0.5 * (1.0 - s * s));
        dN[7] = mortar::Vec2(-0.5 * (1.0 - t * t), -(1.0 - s) * t);
    }
}

bool tie_facet_plane(const TieFacet& f, mortar::Vec3& x0, mortar::Vec3& n) {
    int nn = f.nnodes;
    if (nn != 3 && nn != 4 && nn != 6 && nn != 8) {
        return false;
    }
    // Center of the parent domain (0,0) for corners/bilinear quads and the
    // triangle centroid for T6.
    const mortar::Vec2 center = (nn == 6) ? mortar::Vec2(1.0 / 3.0, 1.0 / 3.0)
                                         : mortar::Vec2(0.0, 0.0);
    double N[8];
    mortar::Vec2 dN[8];
    tie_facet_shape(f, center, N);
    tie_facet_shape_grad(f, center, dN);
    x0 = mortar::Vec3::Zero();
    mortar::Vec3 t = mortar::Vec3::Zero();
    mortar::Vec3 s = mortar::Vec3::Zero();
    for (int a = 0; a < nn; ++a) {
        x0 += N[a] * f.x[static_cast<size_t>(a)];
        t += dN[a].x() * f.x[static_cast<size_t>(a)];
        s += dN[a].y() * f.x[static_cast<size_t>(a)];
    }
    n = t.cross(s);
    const double len = n.norm();
    if (!(len > 1.0e-300) || !std::isfinite(len)) {
        return false;
    }
    n /= len;
    return true;
}

namespace {

// Surface Jacobian |x_xi x x_eta| of a tie facet at parent coordinates.
bool tie_facet_jacobian(const TieFacet& f, const mortar::Vec2& xi,
                        double& jac) {
    double N[8];
    mortar::Vec2 dN[8];
    tie_facet_shape(f, xi, N);
    tie_facet_shape_grad(f, xi, dN);
    mortar::Vec3 t = mortar::Vec3::Zero();
    mortar::Vec3 s = mortar::Vec3::Zero();
    for (int a = 0; a < f.nnodes; ++a) {
        t += dN[a].x() * f.x[static_cast<size_t>(a)];
        s += dN[a].y() * f.x[static_cast<size_t>(a)];
    }
    jac = t.cross(s).norm();
    return jac > 0.0 && std::isfinite(jac);
}

}  // namespace

bool quadratic_sample_points(const TieFacet& f,
                             std::vector<std::pair<mortar::Vec2, double>>& samples) {
    samples.clear();
    if (f.nnodes == 6) {
        // T6 rule identified from the native S48 trace (abaqus-research/
        // evidence/2026-11-24-s48-t6-native, reproduced by
        // investigations/surface-tie-weights/analyze_t6_s48.py): 45 points on
        // the barycentric lattice a + h*(i,j,k), i+j+k = 8, non-negative
        // integers, a = 0.03973296322692681 and h = (1-3a)/8. Relative
        // weights: interior 1, edge (one zero index) 0.8392314238328508,
        // corner (two zero indices) 0.7154010781638953. Point weights are
        //   w_q = |J(q)| / (2 * S_rel) * r_q,   S_rel = sum of the r_q,
        // so sum_q w_q is the facet area when the in-plane |J| is constant
        // (|J| = 2A on a flat facet). The mass matrix, node integrals, dual
        // basis, gap samples and slave-node normalization all use this same
        // rule; it reproduces the measured 81x25 S48 Abaqus mapping to
        // 1.1e-15. The generation formula of a and of the three relative
        // weights is unknown. Unlike the linear 28-point set, this rule
        // integrates the second moment only to ~4e-11 of the facet area, so
        // the T6 corner node integral is a small nonzero value rather than
        // an exact zero; build_dual_basis falls back to the positive mass
        // diagonal for it.
        constexpr double kA = kT6RuleA;
        constexpr double kH = kT6RuleH;
        constexpr double kEdgeWeight = 0.8392314238328508;
        constexpr double kCornerWeight = 0.7154010781638953;
        auto relative_weight = [](int zeros) {
            return zeros == 2 ? kCornerWeight
                              : (zeros == 1 ? kEdgeWeight : 1.0);
        };
        double rsum = 0.0;
        for (int j = 0; j <= 8; ++j) {
            for (int i = 0; i <= 8 - j; ++i) {
                const int k = 8 - i - j;
                rsum += relative_weight((i == 0) + (j == 0) + (k == 0));
            }
        }
        samples.reserve(45);
        for (int j = 0; j <= 8; ++j) {
            for (int i = 0; i <= 8 - j; ++i) {
                const int k = 8 - i - j;
                const double rel =
                    relative_weight((i == 0) + (j == 0) + (k == 0));
                const mortar::Vec2 xi(kA + kH * i, kA + kH * j);
                double jac = 0.0;
                if (!tie_facet_jacobian(f, xi, jac)) {
                    return false;
                }
                samples.emplace_back(xi, 0.5 * jac * rel / rsum);
            }
        }
        return true;
    }
    if (f.nnodes == 8) {
        // Q8 rule identified from the native S06 trace (abaqus-research/
        // evidence/2026-11-24-s06-q8-tie): one 9x9 tensor-product set per
        // slave facet, one-direction coordinates a/4 * {-4,...,4} with
        // a = 0.9151720125482872, interior weight 1 and end-point weight
        // 0.8604001506614454. Point weights carry the Q8 surface Jacobian,
        //   w_q = 4|J(q)| / S^2 * o_i * o_j,   S = sum of the 1-d weights,
        // so sum_q w_q is the facet area when |J| is constant. The mass
        // matrix, node integrals, dual basis and slave-master coupling all
        // use this same rule; it reproduces the measured 21x65 S06 Abaqus
        // matrix to 9.89e-15. The generation formula of a and o is unknown.
        constexpr double kEndCoord = 0.9151720125482872;   // 1-d end coordinate
        constexpr double kEndWeight = 0.8604001506614454;  // end / interior ratio
        double od[9];
        double osum = 0.0;
        for (int i = 0; i < 9; ++i) {
            od[i] = (i == 0 || i == 8) ? kEndWeight : 1.0;
            osum += od[i];
        }
        const double scale = 4.0 / (osum * osum);
        samples.reserve(81);
        for (int j = 0; j < 9; ++j) {
            for (int i = 0; i < 9; ++i) {
                const mortar::Vec2 xi(kEndCoord * (i - 4) / 4.0,
                                      kEndCoord * (j - 4) / 4.0);
                double jac = 0.0;
                if (!tie_facet_jacobian(f, xi, jac)) {
                    return false;
                }
                samples.emplace_back(xi, scale * od[i] * od[j] * jac);
            }
        }
        return true;
    }
    return false;  // not a quadratic facet
}

// ---------------------------------------------------------------------------
// Dual basis (Eqs. 18-20)
// ---------------------------------------------------------------------------

bool build_dual_basis(const Facet& f, Eigen::Matrix4d& a) {
    a.setZero();
    if (f.nnodes != 3 && f.nnodes != 4) {
        return false;
    }
    // Normalize coordinates before integration: the dual coefficients are
    // dimensionless, and degeneracy must not depend on the mesh's units.
    Facet scaled = f;
    double length = 0.0;
    for (int i = 1; i < f.nnodes; ++i) {
        length = std::max(length, (f.x[i] - f.x[0]).norm());
    }
    if (!std::isfinite(length) || length <= 0.0) {
        return false;
    }
    for (int i = 0; i < f.nnodes; ++i) {
        scaled.x[i] = (f.x[i] - f.x[0]) / length;
    }
    Eigen::Matrix4d m = Eigen::Matrix4d::Zero();
    Eigen::Vector4d d = Eigen::Vector4d::Zero();

    if (f.nnodes == 3) {
        // Linear triangle: closed forms.
        //   m_CB = A/12 (1 + delta_CB),  d_A = A/3.
        const double area =
            0.5 * (scaled.x[1] - scaled.x[0]).cross(scaled.x[2] - scaled.x[0]).norm();
        if (area <= kMassEps) {
            return false;
        }
        for (int c = 0; c < 3; ++c) {
            for (int b = 0; b < 3; ++b) {
                m(c, b) = area / 12.0 * (1.0 + (c == b ? 1.0 : 0.0));
            }
            d[c] = area / 3.0;
        }
    } else if (f.nnodes == 4) {
        // Bilinear quad: 2x2 Gauss (exact for regular planar convex quads;
        // N_C N_B times the affine planar Jacobian is at most degree (3,3)).
        constexpr double g = 0.57735026918962576451;  // 1/sqrt(3)
        const double pts[2] = {-g, g};
        for (int pi = 0; pi < 2; ++pi) {
            for (int pj = 0; pj < 2; ++pj) {
                const mortar::Vec2 xi(pts[pi], pts[pj]);
                double N[4];
                mortar::Vec2 dN[4];
                mortar::facet_shape(scaled, xi, N);
                mortar::facet_shape_grad(scaled, xi, dN);
                // Surface Jacobian |x_,xi x x_,eta| at the gauss point.
                mortar::Vec3 t = mortar::Vec3::Zero();
                mortar::Vec3 s = mortar::Vec3::Zero();
                for (int i = 0; i < 4; ++i) {
                    t += dN[i].x() * scaled.x[static_cast<size_t>(i)];
                    s += dN[i].y() * scaled.x[static_cast<size_t>(i)];
                }
                const double jac = t.cross(s).norm();
                for (int c = 0; c < 4; ++c) {
                    for (int b = 0; b < 4; ++b) {
                        m(c, b) += N[c] * N[b] * jac;
                    }
                    d[c] += N[c] * jac;
                }
            }
        }
    } else {
        return false;  // unsupported facet type
    }

    // Only the active block exists for triangles (the fourth row is padding).
    const Eigen::MatrixXd active = m.topLeftCorner(f.nnodes, f.nnodes);
    Eigen::FullPivLU<Eigen::MatrixXd> lu(active);
    lu.setThreshold(kMassEps);
    if (!active.allFinite() || lu.rank() != f.nnodes) {
        return false;
    }
    a.topLeftCorner(f.nnodes, f.nnodes) =
        d.head(f.nnodes).asDiagonal() * lu.inverse();  // Eq. 19
    return true;
}

bool build_dual_basis(const TieFacet& f, Eigen::Matrix<double, 8, 8>& a,
                      Eigen::Matrix<double, 8, 1>* diag) {
    a.setZero();
    if (f.nnodes <= 4) {
        // Linear facets keep the analytic/2x2-Gauss dual basis.
        const Facet g = to_linear_facet(f);
        Eigen::Matrix4d a4;
        if (!build_dual_basis(g, a4)) {
            return false;
        }
        a.topLeftCorner(f.nnodes, f.nnodes) =
            a4.topLeftCorner(f.nnodes, f.nnodes);
        if (diag != nullptr) {
            diag->setZero();  // linear normalization is supplied by the caller
        }
        return true;
    }
    std::vector<std::pair<mortar::Vec2, double>> samples;
    if (!quadratic_sample_points(f, samples)) {
        return false;
    }
    // Discrete dual basis: mass matrix and node areas from the SAME rule that
    // supplies the slave-master coupling, so
    //   sum_q w_q N_hat_A N_B = delta_AB v_A
    // holds exactly for that rule and a conforming interface reproduces W = I.
    const int nn = f.nnodes;
    Eigen::MatrixXd m = Eigen::MatrixXd::Zero(nn, nn);
    Eigen::VectorXd d = Eigen::VectorXd::Zero(nn);
    double area = 0.0;
    for (const auto& s : samples) {
        double N[8];
        tie_facet_shape(f, s.first, N);
        for (int c = 0; c < nn; ++c) {
            for (int b = 0; b < nn; ++b) {
                m(c, b) += s.second * N[c] * N[b];
            }
            d[c] += s.second * N[c];
        }
        area += s.second;
    }
    if (!(area > 0.0) || !m.allFinite()) {
        return false;
    }
    Eigen::FullPivLU<Eigen::MatrixXd> lu(m);
    lu.setThreshold(kMassEps);
    if (lu.rank() != nn) {
        return false;
    }
    // Normalization v_A: the node integral, except for shapes whose integral
    // vanishes (T6 corner: int L(2L-1) = 0), which fall back to the positive
    // sampled diagonal m_AA so the dual row is not identically zero.
    Eigen::VectorXd v = d;
    for (int c = 0; c < nn; ++c) {
        if (std::abs(d[c]) <= 1e-10 * area) {
            v[c] = m(c, c);
        }
    }
    a.topLeftCorner(nn, nn) = v.asDiagonal() * lu.inverse();  // Eq. 19
    if (diag != nullptr) {
        diag->setZero();
        for (int c = 0; c < nn; ++c) {
            (*diag)[c] = v[c];
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Weight assembly (Eqs. 5-8 + 18-22)
// ---------------------------------------------------------------------------

TieWeights assemble_tie_weights(
    const std::vector<TieFacet>& slave_facets,
    const std::vector<std::array<int, 8>>& slave_nodes,
    const std::vector<TieFacet>& master_facets,
    const std::vector<std::array<int, 8>>& master_nodes,
    int n_gauss,
    double screen_tolerance,
    bool equal_weight) {
    TieWeights result;
    if (slave_facets.size() != slave_nodes.size() ||
        master_facets.size() != master_nodes.size()) {
        return result;  // caller error: facet/node arrays mismatched
    }

    // Assembled dual integrals (Eq. 5 with N_hat multipliers):
    //   n1[A][B]: slave-slave mass, diagonal (== D_AA) for complete coverage
    //   n2[A][C]: slave-master coupling
    std::unordered_map<int, std::map<int, double>> n1;
    std::unordered_map<int, std::map<int, double>> n2;
    // Retained-gap coupling (equal_weight branch only): slave -> master -> 3x3
    // coefficient of u_mB,d in the constraint for u_A,c (pre-normalization).
    std::unordered_map<int, std::map<int, Eigen::Matrix3d>> n_offset;
    // Nonlinear retained-gap samples (equal_weight branch, gap > 0): per
    // slave node, one entry per 81/45-point sample for the deformed-normal
    // gap-rotation term (NLGEOM; see TieMortar.h GapRotationSampleT).
    std::unordered_map<int, std::vector<GapRotationSample<int>>> n_gap_samples;
    // Geometric node areas (equal_weight branch only): sum_q w_q N_A(q),
    // the native (s42-identified) normalization of the sampled weights.
    std::unordered_map<int, double> sampling_area;

    std::vector<BBox> master_bbox(master_facets.size());
    std::vector<mortar::Vec3> master_plane_origin(master_facets.size());
    std::vector<mortar::Vec3> master_plane_normal(master_facets.size());
    for (size_t l = 0; l < master_facets.size(); ++l) {
        master_bbox[l] = tie_facet_bbox(master_facets[l]);
        if (screen_tolerance > 0.0) {
            const mortar::Vec3 pad =
                mortar::Vec3::Constant(screen_tolerance);
            master_bbox[l].lo -= pad;
            master_bbox[l].hi += pad;
        }
        tie_facet_plane(master_facets[l], master_plane_origin[l],
                        master_plane_normal[l]);
    }

    // Coverage scale for the degenerate-mass threshold.
    double area_scale = 0.0;
    for (const TieFacet& f : slave_facets) {
        mortar::Vec3 x0, n;
        if (tie_facet_plane(f, x0, n)) {
            for (int i = 0; i < f.nnodes; ++i) {
                area_scale = std::max(
                    area_scale,
                    (f.x[static_cast<size_t>((i + 1) % f.nnodes)] -
                     f.x[static_cast<size_t>(i)])
                        .norm());
            }
        }
    }
    area_scale *= area_scale;
    const double mass_eps = kMassEps * std::max(area_scale, 1e-30);

    for (size_t k = 0; k < slave_facets.size(); ++k) {
        const TieFacet& fk_t = slave_facets[k];
        const BBox bk = tie_facet_bbox(fk_t);

        // -------------------------------------------------------------------
        // Quadratic slave facets (T6/Q8): equal-weight sampling only.
        // -------------------------------------------------------------------
        if (fk_t.nnodes > 4) {
            if (!equal_weight) {
                result.error =
                    "quadratic tie facets (T6/Q8) require equal_weight "
                    "integration; the overlap branch supports linear facets only";
                return result;
            }
            Eigen::Matrix<double, 8, 8> a;
            Eigen::Matrix<double, 8, 1> facet_diag;
            std::vector<std::pair<mortar::Vec2, double>> samples;
            mortar::Vec3 origin, normal;
            if (!build_dual_basis(fk_t, a, &facet_diag) ||
                !quadratic_sample_points(fk_t, samples) ||
                !tie_facet_plane(fk_t, origin, normal)) {
                result.degenerate_facets.push_back(k);
                continue;
            }
            double area = 0.0;
            for (const auto& s : samples) {
                area += s.second;
            }
            if (!(area > mass_eps)) {
                result.degenerate_facets.push_back(k);
                continue;
            }
            // Normalization actually used by the dual transform (node integral,
            // or the positive mass diagonal for T6 corners).
            for (int A = 0; A < fk_t.nnodes; ++A) {
                sampling_area[slave_nodes[k][static_cast<size_t>(A)]] +=
                    facet_diag[A];
            }
            // Deterministic in-plane reference directions of the interface
            // plane (same construction as the linear sampling branch).
            mortar::Vec3 e1, e2;
            {
                int axis = 0;
                for (int d = 1; d < 3; ++d) {
                    if (std::abs(normal[static_cast<ptrdiff_t>(d)]) <
                        std::abs(normal[static_cast<ptrdiff_t>(axis)])) {
                        axis = d;
                    }
                }
                e1 = mortar::Vec3::Zero();
                e1[static_cast<ptrdiff_t>(axis)] = 1.0;
                e1 -= normal * normal.dot(e1);
                e1.normalize();
                e2 = normal.cross(e1);
            }
            double covered_area = 0.0;
            for (const auto& sample : samples) {
                const double w = sample.second;
                double Ns[8];
                tie_facet_shape(fk_t, sample.first, Ns);

                mortar::Vec3 x = mortar::Vec3::Zero();
                if (fk_t.nnodes == 6) {
                    // Research parameters of the same physical point:
                    // (u,v) = (s, a + j' h) with j' = 8 - i - j, evaluated
                    // from the lattice so the permuted sum reproduces the
                    // reference point bit for bit (deriving v = 1-s-t is one
                    // ULP off and changes shared-edge choices).
                    const double s = sample.first.x();
                    const int li = static_cast<int>(
                        std::lround((s - kT6RuleA) / kT6RuleH));
                    const int lj = static_cast<int>(
                        std::lround((sample.first.y() - kT6RuleA) / kT6RuleH));
                    const double v =
                        kT6RuleA + static_cast<double>(8 - li - lj) * kT6RuleH;
                    const double tg = (1.0 - s) - v;
                    const double sh[6] = {(tg + tg) * (tg - 0.5),
                                          (s - 0.5) * (2.0 * s),
                                          (v - 0.5) * (2.0 * v),
                                          s * (4.0 * tg),
                                          v * (4.0 * s),
                                          tg * (4.0 * v)};
                    for (int k = 0; k < 6; ++k) {
                        x += sh[k] *
                             fk_t.x[static_cast<size_t>(kT6SamplePerm[k])];
                    }
                } else {
                    for (int A = 0; A < fk_t.nnodes; ++A) {
                        x += Ns[A] * fk_t.x[static_cast<size_t>(A)];
                    }
                }

                bool use_distance = false;
                if (fk_t.nnodes == 6) {
                    for (size_t l = 0; l < master_facets.size(); ++l) {
                        if (!bbox_overlap(bk, master_bbox[l])) {
                            continue;
                        }
                        use_distance = std::abs(
                                           normal.dot(master_facets[l].x[0] -
                                                      origin)) > 0.0;
                        break;
                    }
                }
                size_t chosen = master_facets.size();
                double chosen_dist = 0.0;
                if (use_distance) {
                    const double u = sample.first.x();
                    const int li = static_cast<int>(
                        std::lround((u - kT6RuleA) / kT6RuleH));
                    const int lj = static_cast<int>(
                        std::lround((sample.first.y() - kT6RuleA) / kT6RuleH));
                    const double v =
                        kT6RuleA + static_cast<double>(8 - li - lj) * kT6RuleH;
                    const double tg = (1.0 - u) - v;
                    const double du[6] = {1.0 - 4.0 * tg,
                                          4.0 * u - 1.0,
                                          0.0,
                                          ((1.0 - 2.0 * u) - v) * 4.0,
                                          4.0 * v,
                                          -4.0 * v};
                    const double dv[6] = {1.0 - 4.0 * tg,
                                          0.0,
                                          4.0 * v - 1.0,
                                          -4.0 * u,
                                          4.0 * u,
                                          ((1.0 - u) - 2.0 * v) * 4.0};
                    mortar::Vec3 tu = mortar::Vec3::Zero();
                    mortar::Vec3 tv = mortar::Vec3::Zero();
                    for (int k = 0; k < 6; ++k) {
                        const mortar::Vec3& p =
                            fk_t.x[static_cast<size_t>(kT6SamplePerm[k])];
                        tu += du[k] * p;
                        tv += dv[k] * p;
                    }
                    mortar::Vec3 dir = tie_normalize_fma(tu.cross(tv));
                    // Candidate screen of the reference chain: the sample must
                    // fall inside the in-plane bounding box of the facet with a
                    // 0.5e-6 margin. The plane coordinates (e1,e2) equal (x,y)
                    // for the S56 interface, so the screen reproduces the
                    // reference candidate list (and therefore the per-candidate
                    // direction renormalization below).
                    const double qa = (x - origin).dot(e1);
                    const double qb = (x - origin).dot(e2);
                    for (size_t l = 0; l < master_facets.size(); ++l) {
                        // Padded 3D screen (as in the fallback and linear
                        // branches): a facet whose retained gap exceeds
                        // screen_tolerance must not become a candidate, so a
                        // distant parallel master cannot take the samples that
                        // nearby facets leave uncovered.
                        if (!bbox_overlap(bk, master_bbox[l])) {
                            continue;
                        }
                        double lo1 = std::numeric_limits<double>::infinity();
                        double hi1 = -std::numeric_limits<double>::infinity();
                        double lo2 = lo1;
                        double hi2 = hi1;
                        for (int k = 0; k < master_facets[l].nnodes; ++k) {
                            const mortar::Vec3 d =
                                master_facets[l].x[static_cast<size_t>(k)] -
                                origin;
                            const double a = d.dot(e1);
                            const double b = d.dot(e2);
                            lo1 = std::min(lo1, a);
                            hi1 = std::max(hi1, a);
                            lo2 = std::min(lo2, b);
                            hi2 = std::max(hi2, b);
                        }
                        if (!(qa >= lo1 - 0.5e-6 && qa <= hi1 + 0.5e-6 &&
                              qb >= lo2 - 0.5e-6 && qb <= hi2 + 0.5e-6)) {
                            continue;
                        }
                        const TieFacet& ml = master_facets[l];
                        if (ml.nnodes != 6) {
                            use_distance = false;
                            chosen = master_facets.size();
                            break;
                        }
                        if (std::abs(normal.dot(master_plane_normal[l])) <
                            1.0 - 1e-10) {
                            result.error =
                                "equal_weight requires parallel planar facets";
                            return result;
                        }
                        const mortar::Vec3 cand_normal = tie_normalize_fma(dir);
                        double dist = 0.0;
                        const bool ok =
                            t6_projection_distance(ml, x, cand_normal, dist);
                        dir = tie_normalize_fma(dir);
                        if (!ok) {
                            continue;
                        }
                        if (chosen == master_facets.size() ||
                            std::abs(chosen_dist) > 2.22e-16 + std::abs(dist)) {
                            chosen = l;
                            chosen_dist = dist;
                        } else if (std::abs(std::abs(chosen_dist) -
                                            std::abs(dist)) <= 2.22e-16 &&
                                   chosen_dist < 0.0 && dist > 0.0) {
                            chosen = l;
                            chosen_dist = dist;
                        }
                    }
                }
                if (!use_distance) {
                    for (size_t l = 0; l < master_facets.size(); ++l) {
                        if (!bbox_overlap(bk, master_bbox[l])) {
                            continue;
                        }
                        const TieFacet& ml = master_facets[l];
                        if (std::abs(normal.dot(master_plane_normal[l])) <
                            1.0 - 1e-10) {
                            result.error =
                                "equal_weight requires parallel planar facets";
                            return result;
                        }
                        double Nm_test[8];
                        mortar::Vec3 gm_test[8];
                        mortar::Vec2 xi_test = mortar::Vec2::Zero();
                        if (!projected_master_shape_quad(
                                ml, x, origin, normal, Nm_test, gm_test,
                                &xi_test)) {
                            continue;
                        }
                        chosen = l;
                        break;
                    }
                }
                if (chosen == master_facets.size()) {
                    result.error = "equal_weight sample has no master facet";
                    return result;
                }
                {
                    const size_t l = chosen;
                    const TieFacet& m = master_facets[l];
                    if (std::abs(normal.dot(master_plane_normal[l])) <
                        1.0 - 1e-10) {
                        result.error =
                            "equal_weight requires parallel planar facets";
                        return result;
                    }
                    double Nm[8];
                    mortar::Vec3 gm[8];
                    mortar::Vec2 xi = mortar::Vec2::Zero();
                    if (!projected_master_shape_quad(m, x, origin, normal, Nm,
                                                     gm, &xi)) {
                        result.error =
                            "equal_weight sample cannot be projected onto the "
                            "selected master facet";
                        return result;
                    }
                    // Retained master->slave plane gap (zero for touching
                    // facets): quadratic masters use their corner-node linear
                    // gradient for the coupling while Nm stays quadratic
                    // (Q8 -> Q4 corners, S55; T6 -> T3 corners, S56); other
                    // facet types keep their own interpolation and gradient.
                    mortar::Vec3 gap_gm[8] = {};
                    if (!facet_corner_gap_gradient(m, xi, origin, normal,
                                                   gap_gm)) {
                        for (int B = 0; B < m.nnodes; ++B) gap_gm[B] = gm[B];
                    }
                    const double h = normal.dot(m.x[0] - origin);
                    const double gap = std::abs(h);
                    const mortar::Vec3 n_ms = (h <= 0.0) ? normal : -normal;
                    for (int A = 0; A < fk_t.nnodes; ++A) {
                        const int sA =
                            slave_nodes[k][static_cast<size_t>(A)];
                        double nhat = 0.0;
                        for (int C = 0; C < fk_t.nnodes; ++C) {
                            nhat += a(A, C) * Ns[C];
                        }
                        for (int B = 0; B < m.nnodes; ++B) {
                            n2[sA][master_nodes[l][static_cast<size_t>(B)]] +=
                                w * nhat * Nm[B];
                        }
                        if (gap > 0.0) {
                            auto& rowmap = n_offset[sA];
                            for (int B = 0; B < m.nnodes; ++B) {
                                const int mB =
                                    master_nodes[l][static_cast<size_t>(B)];
                                auto it = rowmap.find(mB);
                                if (it == rowmap.end()) {
                                    it = rowmap
                                             .emplace(mB,
                                                      Eigen::Matrix3d::Zero())
                                             .first;
                                }
                                for (int c = 0; c < 3; ++c) {
                                    for (int d = 0; d < 3; ++d) {
                                        it->second(c, d) +=
                                            w * nhat * (-gap) * gap_gm[B](c) *
                                            n_ms(d);
                                    }
                                }
                            }
                            GapRotationSample<int> gs;
                            gs.nmaster = m.nnodes;
                            for (int B = 0; B < m.nnodes; ++B) {
                                gs.master_nodes[static_cast<size_t>(B)] =
                                    master_nodes[l][static_cast<size_t>(B)];
                                gs.dn1[static_cast<size_t>(B)] =
                                    gap_gm[B].dot(e1);
                                gs.dn2[static_cast<size_t>(B)] =
                                    gap_gm[B].dot(e2);
                            }
                            gs.beta = w * nhat * gap *
                                      ((h <= 0.0) ? 1.0 : -1.0);
                            gs.e1 = e1;
                            gs.e2 = e2;
                            n_gap_samples[sA].push_back(std::move(gs));
                        }
                    }
                }
                covered_area += w;  // do not count shared edges twice
            }
            if (std::abs(covered_area - area) > 1e-7 * area) {
                result.error =
                    "equal_weight requires complete, non-overlapping slave coverage";
                return result;
            }
            continue;
        }

        // -------------------------------------------------------------------
        // Linear slave facets (T3/Q4): overlap integration (unchanged).
        // -------------------------------------------------------------------
        const Facet fk = to_linear_facet(fk_t);
        Eigen::Matrix4d a;
        if (!build_dual_basis(fk, a)) {
            result.degenerate_facets.push_back(k);
            continue;
        }
        double covered_area = 0.0;
        bool all_linear_masters = true;

        for (size_t l = 0; l < master_facets.size(); ++l) {
            if (!bbox_overlap(bk, master_bbox[l])) {
                continue;  // rough screen (§2.2 step i-ii)
            }
            if (master_facets[l].nnodes > 4) {
                all_linear_masters = false;  // clip coverage undefined
                if (!equal_weight) {
                    result.error =
                        "quadratic master facets (T6/Q8) require equal_weight "
                        "integration; the overlap branch supports linear facets only";
                    return result;
                }
            }
            // Overlap integration is a linear-facet kernel; a quadratic master
            // keeps its own (sampling) interpolation in the equal-weight branch.
            const Facet m_lin = master_facets[l].nnodes <= 4
                                    ? to_linear_facet(master_facets[l])
                                    : Facet{};
            mortar::PairWeights pw;
            if (master_facets[l].nnodes > 4) {
                pw = mortar::PairWeights{};  // no clip integral for Q8/T6
            } else if (!mortar::integrate_segment_pair(fk, m_lin, n_gauss, pw)) {
                continue;  // no (or degenerate) overlap
            }
            if (equal_weight) {
                mortar::Vec3 xs, ns;
                if (!mortar::facet_plane(fk, xs, ns) ||
                    std::abs(ns.dot(master_plane_normal[l])) < 1.0 - 1e-10) {
                    result.error = "equal_weight requires parallel planar facets";
                    return result;
                }
            }
            covered_area += pw.area;
            // Dual transform (Eq. 18 applied to Eqs. 6-7):
            //   n1_dual[A][B] = sum_C a_AC (n^1)_[C][B]
            //   n2_dual[A][C] = sum_B a_AB (n^2)_[B][C]
            for (int A = 0; A < fk.nnodes; ++A) {
                const int sA = slave_nodes[k][static_cast<size_t>(A)];
                for (int B = 0; B < fk.nnodes; ++B) {
                    double v = 0.0;
                    for (int C = 0; C < fk.nnodes; ++C) {
                        v += a(A, C) * pw.n1[C][B];
                    }
                    n1[sA][slave_nodes[k][static_cast<size_t>(B)]] += v;
                }
                if (equal_weight) continue;  // exact n2 replaced by sampling
                const int nl = master_facets[l].nnodes;
                for (int C = 0; C < nl; ++C) {
                    double v = 0.0;
                    for (int B = 0; B < fk.nnodes; ++B) {
                        v += a(A, B) * pw.n2[B][C];
                    }
                    n2[sA][master_nodes[l][static_cast<size_t>(C)]] += v;
                }
            }
        }
        if (equal_weight) {
            mortar::Vec3 origin, normal;
            if (!mortar::facet_plane(fk, origin, normal) ||
                (fk.nnodes != 3 && fk.nnodes != 4)) {
                result.error = "equal_weight requires planar T3 or Q4 slave facets";
                return result;
            }
            const bool triangle = fk.nnodes == 3;
            const double area = triangle ?
                0.5 * (fk.x[1] - fk.x[0]).cross(fk.x[2] - fk.x[0]).norm() :
                quad_area(fk);
            // Clip-based completeness is only defined for linear master faces;
            // with a quadratic master every sample must find one of its facets.
            const bool complete_coverage =
                all_linear_masters &&
                std::abs(covered_area - area) <= 1e-7 * area;
            // Deterministic orthonormal in-plane reference directions of the
            // interface plane (e1 x e2 = normal): the nonlinear gap-rotation
            // samples project the master shape gradients on this basis.
            mortar::Vec3 e1, e2;
            {
                int axis = 0;
                for (int d = 1; d < 3; ++d) {
                    if (std::abs(normal[static_cast<ptrdiff_t>(d)]) <
                        std::abs(normal[static_cast<ptrdiff_t>(axis)])) {
                        axis = d;
                    }
                }
                e1 = mortar::Vec3::Zero();
                e1[static_cast<ptrdiff_t>(axis)] = 1.0;
                e1 -= normal * normal.dot(e1);
                e1.normalize();
                e2 = normal.cross(e1);
            }
            // Equal-weight sample rule (S49 triangles, S06/S64_1 quads).
            // Point weights follow the bilinear surface Jacobian, 4|J(q)|/49
            // (constant A/49 for parallelograms; the s42-identified native
            // rule for general planar quads).
            struct Sample {
                double Ns[4];
                double weight;
            };
            std::vector<Sample> samples;
            if (triangle) {
                const double alpha = std::sqrt(2.0 / 3.0);
                samples.reserve(28);
                for (int j = 0; j <= 6; ++j) {
                    for (int i = 0; i <= 6 - j; ++i) {
                        Sample s{};
                        s.Ns[0] = (1.0-alpha)/3.0 + alpha*(6-i-j)/6.0;
                        s.Ns[1] = (1.0-alpha)/3.0 + alpha*i/6.0;
                        s.Ns[2] = (1.0-alpha)/3.0 + alpha*j/6.0;
                        s.Ns[3] = 0.0;
                        s.weight = area / 28.0;
                        samples.push_back(s);
                    }
                }
            } else {
                const double scale = std::sqrt(3.0) / 2.0;
                samples.reserve(49);
                for (int j = 0; j < 7; ++j) {
                    for (int i = 0; i < 7; ++i) {
                        const mortar::Vec2 xi(scale * (i - 3) / 3.0,
                                              scale * (j - 3) / 3.0);
                        Sample s{};
                        mortar::facet_shape(fk, xi, s.Ns);
                        s.weight = 4.0 * quad_point_jacobian(fk, xi) / 49.0;
                        samples.push_back(s);
                    }
                }
            }
            // Locate the master facet of every sample first. A sample outside
            // the master surface belongs to a partially covered slave facet
            // (S64_1): it contributes neither coupling nor node area.
            struct SampleHit {
                bool found = false;
                size_t master = 0;
                double Nm[8] = {};
                mortar::Vec3 gap_gm[8] = {};
                double h = 0.0;
            };
            std::vector<SampleHit> hits(samples.size());
            size_t n_hit = 0;
            for (size_t q = 0; q < samples.size(); ++q) {
                const Sample& s = samples[q];
                mortar::Vec3 x = mortar::Vec3::Zero();
                for (int A = 0; A < fk.nnodes; ++A) x += s.Ns[A] * fk.x[A];
                for (size_t l = 0; l < master_facets.size(); ++l) {
                    if (!bbox_overlap(bk, master_bbox[l])) continue;
                    const TieFacet& m = master_facets[l];
                    double Nm[8] = {};
                    mortar::Vec3 gm[8];
                    mortar::Vec2 xi = mortar::Vec2::Zero();
                    if (!projected_master_shape_quad(m, x, origin, normal, Nm,
                                                     gm, &xi)) {
                        continue;  // outside this master facet
                    }
                    // Retained master->slave plane gap along the master->slave
                    // normal (zero for touching facets): a master-surface
                    // rotation drags the retained gap vector with the surface
                    // normal, so the constraint gains a tangential term
                    // -g * grad N_B (outer) n_ms (s41 candidate). Quadratic
                    // masters use their corner-node linear gradient (Q8 -> Q4
                    // corners, S55; T6 -> T3 corners, S56); Nm stays quadratic.
                    SampleHit& hit = hits[q];
                    hit.found = true;
                    hit.master = l;
                    for (int B = 0; B < 8; ++B) hit.Nm[B] = Nm[B];
                    if (!facet_corner_gap_gradient(m, xi, origin, normal,
                                                   hit.gap_gm)) {
                        for (int B = 0; B < m.nnodes; ++B) hit.gap_gm[B] = gm[B];
                    }
                    hit.h = normal.dot(m.x[0] - origin);
                    ++n_hit;
                    break;  // do not count shared master edges twice
                }
            }
            if (n_hit < samples.size() && !all_linear_masters) {
                result.error = "equal_weight sample has no master facet";
                return result;
            }
            if (n_hit == 0) {
                result.degenerate_facets.push_back(k);  // no master coverage
                continue;
            }
            // Local dual transform of the covered part: the analytic facet
            // dual basis with complete coverage (unchanged), otherwise M and d
            // are the discrete integrals of the hitting samples only (S64_1
            // native). The signed weights of nodes outside the coverage come
            // from this partial local transform, not from the full facet.
            Eigen::Matrix4d a_local = Eigen::Matrix4d::Zero();
            const bool sampled_dual =
                n_hit < samples.size() ||
                (all_linear_masters && !complete_coverage);
            if (sampled_dual) {
                Eigen::Matrix4d m_sampled = Eigen::Matrix4d::Zero();
                Eigen::Vector4d d_sampled = Eigen::Vector4d::Zero();
                for (size_t q = 0; q < samples.size(); ++q) {
                    if (!hits[q].found) continue;
                    const Sample& s = samples[q];
                    for (int A = 0; A < fk.nnodes; ++A) {
                        d_sampled[A] += s.weight * s.Ns[A];
                        for (int B = 0; B < fk.nnodes; ++B) {
                            m_sampled(A, B) += s.weight * s.Ns[A] * s.Ns[B];
                        }
                    }
                }
                const Eigen::MatrixXd active =
                    m_sampled.topLeftCorner(fk.nnodes, fk.nnodes);
                Eigen::FullPivLU<Eigen::MatrixXd> lu(active);
                lu.setThreshold(kMassEps);
                if (!active.allFinite() || lu.rank() != fk.nnodes) {
                    result.degenerate_facets.push_back(k);
                    continue;
                }
                a_local.topLeftCorner(fk.nnodes, fk.nnodes) =
                    d_sampled.head(fk.nnodes).asDiagonal() * lu.inverse();
            }
            const Eigen::Matrix4d& a_used = sampled_dual ? a_local : a;
            for (size_t q = 0; q < samples.size(); ++q) {
                if (!hits[q].found) continue;  // uncovered part of the facet
                const Sample& s = samples[q];
                const size_t l = hits[q].master;
                const TieFacet& m = master_facets[l];
                const double h = hits[q].h;
                const double gap = std::abs(h);
                const mortar::Vec3 n_ms = (h <= 0.0) ? normal : -normal;
                for (int A = 0; A < fk.nnodes; ++A) {
                    const int sA = slave_nodes[k][static_cast<size_t>(A)];
                    sampling_area[sA] += s.weight * s.Ns[A];
                    double nhat = 0.0;
                    for (int C = 0; C < fk.nnodes; ++C) {
                        nhat += a_used(A, C) * s.Ns[C];
                    }
                    for (int B = 0; B < m.nnodes; ++B) {
                        n2[sA][master_nodes[l][static_cast<size_t>(B)]] +=
                            s.weight * nhat * hits[q].Nm[B];
                    }
                    if (gap > 0.0) {
                        auto& rowmap = n_offset[sA];
                        for (int B = 0; B < m.nnodes; ++B) {
                            const int mB = master_nodes[l][static_cast<size_t>(B)];
                            auto it = rowmap.find(mB);
                            if (it == rowmap.end()) {
                                it = rowmap.emplace(mB, Eigen::Matrix3d::Zero()).first;
                            }
                            for (int c = 0; c < 3; ++c) {
                                for (int d = 0; d < 3; ++d) {
                                    it->second(c, d) +=
                                        s.weight * nhat * (-gap) *
                                        hits[q].gap_gm[B](c) * n_ms(d);
                                }
                            }
                        }
                        // Nonlinear (NLGEOM) form of the same coupling:
                        // the retained gap vector follows the deformed
                        // master normal; first order == offset block.
                        GapRotationSample<int> gs;
                        gs.nmaster = m.nnodes;
                        for (int B = 0; B < m.nnodes; ++B) {
                            gs.master_nodes[static_cast<size_t>(B)] =
                                master_nodes[l][static_cast<size_t>(B)];
                            gs.dn1[static_cast<size_t>(B)] =
                                hits[q].gap_gm[B].dot(e1);
                            gs.dn2[static_cast<size_t>(B)] =
                                hits[q].gap_gm[B].dot(e2);
                        }
                        gs.beta = s.weight * nhat * gap *
                                  ((h <= 0.0) ? 1.0 : -1.0);
                        gs.e1 = e1;
                        gs.e2 = e2;
                        n_gap_samples[sA].push_back(std::move(gs));
                    }
                }
            }
        }
    }

    // Rows in slave-facet iteration order (deterministic; dedup by node).
    std::unordered_set<int> emitted;
    for (size_t k = 0; k < slave_facets.size(); ++k) {
        const int nn = slave_facets[k].nnodes;
        for (int i = 0; i < nn; ++i) {
            const int s = slave_nodes[k][static_cast<size_t>(i)];
            if (s < 0 || !emitted.insert(s).second) {
                continue;
            }
            auto it1 = n1.find(s);
            auto it2 = n2.find(s);
            double diag =
                (it1 != n1.end() && it1->second.count(s)) ? it1->second[s] : 0.0;
            if (equal_weight) {
                // Native normalization (s42 evidence): geometric node areas
                // accumulated from the sample weights. The overlap-assembled
                // n1 diagonal carries clip+Gauss quadrature error on
                // distorted (non-parallelogram) quads.
                auto ia = sampling_area.find(s);
                if (ia != sampling_area.end()) {
                    diag = ia->second;
                }
            }
            // |D_A| guards degenerate coverage. The sign is kept: a Q8
            // serendipity corner has D_A = -A/12 (the midnodes carry +A/3),
            // which is a valid dual normalization (the sign cancels in
            // n2 / D_A), so only the magnitude decides "untied".
            if (std::abs(diag) <= mass_eps) {
                result.untied.push_back(s);  // no coverage of this node's support
                continue;
            }
            TieWeightRow row;
            row.slave = s;
            row.diag_mass = diag;
            if (it1 != n1.end()) {
                for (const auto& [b, v] : it1->second) {
                    if (b != s) {
                        row.offdiag_mass += std::abs(v);
                    }
                }
            }
            // Thresholds use |D_A|: a Q8 corner has a negative D_A and a signed
            // threshold would keep every round-off entry of its row.
            const double weight_tol = kWeightEps * std::abs(diag);
            if (it2 != n2.end()) {
                for (const auto& [m, v] : it2->second) {  // std::map: masters sorted
                    if (std::abs(v) > weight_tol) {
                        row.masters.push_back(m);
                        row.weights.push_back(v / diag);  // Eq. 22
                    }
                }
            }
            auto ito = n_offset.find(s);
            if (ito != n_offset.end()) {
                for (const auto& [m, M] : ito->second) {  // std::map: sorted
                    if (M.cwiseAbs().maxCoeff() > weight_tol) {
                        row.offset_masters.push_back(m);
                        row.offset_weights.push_back(M / diag);  // same D_A as Eq. 22
                    }
                }
            }
            auto itg = n_gap_samples.find(s);
            if (itg != n_gap_samples.end()) {
                row.gap_samples = std::move(itg->second);
                for (auto& gs : row.gap_samples) {
                    gs.beta /= diag;  // same D_A normalization as Eq. 22
                }
            }
            result.rows.push_back(std::move(row));
        }
    }
    // A sampled interface without any covered slave node would silently tie
    // nothing; partial coverage is supported (S64_1), empty coverage is not.
    if (equal_weight && result.rows.empty()) {
        result.error = "equal_weight tie has no covered slave nodes";
        return result;
    }
    return result;
}

// Linear-facet entry point (kept for the existing contact/tie callers and
// tests): all facets are promoted to tie facets and run through the same
// assembly, so the linear numerics are unchanged.
TieWeights assemble_tie_weights(
    const std::vector<Facet>& slave_facets,
    const std::vector<std::array<int, 4>>& slave_nodes,
    const std::vector<Facet>& master_facets,
    const std::vector<std::array<int, 4>>& master_nodes,
    int n_gauss,
    double screen_tolerance,
    bool equal_weight) {
    auto promote_facets = [](const std::vector<Facet>& in) {
        std::vector<TieFacet> out;
        out.reserve(in.size());
        for (const Facet& f : in) {
            TieFacet g;
            g.nnodes = f.nnodes;
            for (int i = 0; i < f.nnodes; ++i) {
                g.x[static_cast<size_t>(i)] = f.x[static_cast<size_t>(i)];
            }
            out.push_back(g);
        }
        return out;
    };
    auto promote_nodes = [](const std::vector<std::array<int, 4>>& in) {
        std::vector<std::array<int, 8>> out;
        out.reserve(in.size());
        for (const auto& ids : in) {
            std::array<int, 8> wide{};
            for (size_t i = 0; i < ids.size(); ++i) {
                wide[i] = ids[i];
            }
            out.push_back(wide);
        }
        return out;
    };
    return assemble_tie_weights(promote_facets(slave_facets),
                                promote_nodes(slave_nodes),
                                promote_facets(master_facets),
                                promote_nodes(master_nodes), n_gauss,
                                screen_tolerance, equal_weight);
}

// ---------------------------------------------------------------------------
// Mesh initialization (Section 3.4, Eq. 26)
// ---------------------------------------------------------------------------

bool relocate_slave_nodes(const TieWeights& w,
                          std::vector<mortar::Vec3>& positions,
                          RelocationStats& stats) {
    // Validate first: on any caller error the positions stay unmodified.
    std::unordered_set<int> seen_slave;
    for (const TieWeightRow& row : w.rows) {
        if (row.masters.empty()) {
            return false;
        }
        if (row.slave < 0 ||
            static_cast<size_t>(row.slave) >= positions.size()) {
            return false;
        }
        if (!seen_slave.insert(row.slave).second) {
            return false;  // duplicate slave row
        }
        for (int m : row.masters) {
            if (m < 0 || static_cast<size_t>(m) >= positions.size()) {
                return false;
            }
        }
    }

    stats = RelocationStats{};
    for (const TieWeightRow& row : w.rows) {
        mortar::Vec3 target = mortar::Vec3::Zero();
        for (size_t i = 0; i < row.masters.size(); ++i) {
            target += row.weights[i] *
                     positions[static_cast<size_t>(row.masters[i])];
        }
        stats.max_move = std::max(
            stats.max_move, (target - positions[static_cast<size_t>(row.slave)]).norm());
        positions[static_cast<size_t>(row.slave)] = target;  // Eq. 26, alpha=1
        ++stats.relocated;
    }
    return true;
}

// ---------------------------------------------------------------------------
// DOF elimination (Eqs. 22-25)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Reusable elimination transform (Eqs. 22-25, Newton form)
// ---------------------------------------------------------------------------

bool TieEliminationTransform::init(int ndof, const std::vector<TieRow>& rows,
                                   const std::vector<int>& prescribed_dofs) {
    if (ndof < 0) {
        return false;  // caller error
    }
    ndof_ = ndof;
    is_prescribed_.assign(static_cast<size_t>(ndof), 0);
    for (int d : prescribed_dofs) {
        if (d < 0 || d >= ndof) {
            return false;
        }
        is_prescribed_[static_cast<size_t>(d)] = 1;
    }

    // Slave bookkeeping. SPC wins: rows on prescribed slave dofs are dropped.
    kept_rows_.clear();
    slave_row_.clear();
    kept_rows_.reserve(rows.size());
    for (const TieRow& r : rows) {
        if (r.slave < 0 || r.slave >= ndof) {
            return false;
        }
        if (is_prescribed_[static_cast<size_t>(r.slave)]) {
            continue;  // SPC priority
        }
        kept_rows_.push_back(r);
    }
    for (const TieRow& r : kept_rows_) {
        if (!slave_row_.emplace(r.slave, &r).second) {
            return false;  // duplicate slave dof
        }
    }
    // Chained ties are unsupported (a master dof must not be a slave dof).
    for (const auto& [s, r] : slave_row_) {
        for (const auto& [m, w] : r->masters) {
            if (m < 0 || m >= ndof) {
                return false;
            }
            if (slave_row_.count(m) != 0) {
                return false;  // chained tie
            }
        }
    }

    // Retained dofs (columns of T): non-prescribed, non-slave.
    dof_to_q_.assign(static_cast<size_t>(ndof), -1);
    q_to_dof_.clear();
    q_to_dof_.reserve(static_cast<size_t>(ndof));
    for (int d = 0; d < ndof; ++d) {
        const bool slave = slave_row_.count(d) != 0;
        if (!is_prescribed_[static_cast<size_t>(d)] && !slave) {
            dof_to_q_[static_cast<size_t>(d)] = static_cast<int>(q_to_dof_.size());
            q_to_dof_.push_back(d);
        }
    }
    return true;
}

std::vector<std::pair<int, double>> TieEliminationTransform::t_columns(int a) const {
    std::vector<std::pair<int, double>> cols;
    auto it = slave_row_.find(a);
    if (it != slave_row_.end()) {
        for (const auto& [m, w] : it->second->masters) {
            const int qm = dof_to_q_[static_cast<size_t>(m)];
            if (qm >= 0) {
                cols.emplace_back(qm, w);
            }
        }
    } else if (!is_prescribed_[static_cast<size_t>(a)]) {
        cols.emplace_back(dof_to_q_[static_cast<size_t>(a)], 1.0);
    }
    return cols;
}

Eigen::VectorXd TieEliminationTransform::apply_residual(
    const Eigen::VectorXd& R) const {
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nretained());
    for (int a = 0; a < ndof_; ++a) {
        for (const auto& [qi, w] : t_columns(a)) {
            rhs[qi] += w * R[a];
        }
    }
    return rhs;
}

Eigen::SparseMatrix<double, Eigen::RowMajor> TieEliminationTransform::apply_tangent(
    const Eigen::SparseMatrix<double, Eigen::RowMajor>& K) const {
    const int nfree = nretained();
    // K' = T^T K T from triplets (setFromTriplets sums duplicates).
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(static_cast<size_t>(K.nonZeros()));
    for (int a = 0; a < K.outerSize(); ++a) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(K, a);
             it; ++it) {
            const int b = static_cast<int>(it.col());
            const double v = it.value();
            for (const auto& [qi, wa] : t_columns(a)) {
                for (const auto& [qj, wb] : t_columns(b)) {
                    triplets.emplace_back(qi, qj, wa * v * wb);
                }
            }
        }
    }
    Eigen::SparseMatrix<double, Eigen::RowMajor> Kt(nfree, nfree);
    Kt.setFromTriplets(triplets.begin(), triplets.end());
    return Kt;
}

Eigen::VectorXd TieEliminationTransform::recover_update(
    const Eigen::VectorXd& dq) const {
    Eigen::VectorXd du = Eigen::VectorXd::Zero(ndof_);
    for (int d = 0; d < ndof_; ++d) {
        const int qd = dof_to_q_[static_cast<size_t>(d)];
        if (qd >= 0) {
            du[d] = dq[qd];
        }
    }
    for (const auto& [s, r] : slave_row_) {
        double acc = 0.0;
        for (const auto& [m, w] : r->masters) {
            const int qm = dof_to_q_[static_cast<size_t>(m)];
            if (qm >= 0) {
                acc += w * dq[qm];
            }
        }
        du[s] = acc;
    }
    return du;
}

void TieEliminationTransform::enforce_rows(Eigen::VectorXd& u) const {
    // Each slave writes only its own entry and masters are never slaves
    // (chained ties rejected by init), so the map order is irrelevant.
    for (const auto& [s, r] : slave_row_) {
        double acc = 0.0;
        for (const auto& [m, w] : r->masters) {
            acc += w * u[m];
        }
        u[s] = acc;
    }
}

// ---------------------------------------------------------------------------
// DOF elimination (Section 3.3, Eqs. 22-25)
// ---------------------------------------------------------------------------

bool solve_with_tie_elimination(
    const Eigen::SparseMatrix<double, Eigen::RowMajor>& K,
    const Eigen::VectorXd& F,
    const std::vector<TieRow>& rows,
    const std::vector<int>& prescribed_dofs,
    const Eigen::VectorXd& prescribed_values,
    Eigen::VectorXd& u_out) {
    const int ndof = static_cast<int>(K.rows());
    if (K.cols() != K.rows() || F.size() != ndof ||
        prescribed_dofs.size() != static_cast<size_t>(prescribed_values.size())) {
        return false;  // caller error: size mismatch
    }

    TieEliminationTransform tf;
    if (!tf.init(ndof, rows, prescribed_dofs)) {
        return false;  // invalid rows (duplicate/chained slave, bad dof)
    }
    const int nfree = tf.nretained();

    // u0: prescribed values plus the kept slave rows' prescribed-master
    // contributions (Eq. 22 evaluated at the prescribed values).
    Eigen::VectorXd u0 = Eigen::VectorXd::Zero(ndof);
    for (size_t i = 0; i < prescribed_dofs.size(); ++i) {
        u0[prescribed_dofs[i]] = prescribed_values[i];
    }
    for (const auto& [s, r] : tf.slave_rows()) {
        double acc = 0.0;
        for (const auto& [m, w] : r->masters) {
            if (tf.is_prescribed(m)) {
                acc += w * u0[m];
            }
        }
        u0[s] = acc;
    }

    // rhs = T^T (F - K u0); K' = T^T K T.
    const Eigen::VectorXd rhs = tf.apply_residual(F - K * u0);
    Eigen::SparseMatrix<double> Kt;
    Kt = tf.apply_tangent(K);

    // Solve (LDLT with METIS ordering + AMD/SparseLU fallbacks, same policy
    // family as linearstatic_runner). METIS nested dissection cuts fill-in
    // on 3D meshes (~2x less factorization time than the AMD default).
    Eigen::VectorXd q = Eigen::VectorXd::Zero(nfree);
    bool solved = false;
    if (nfree > 0) {
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower,
                             Eigen::MetisOrdering<int>>
            ldlt;
        ldlt.compute(Kt);
        if (ldlt.info() == Eigen::Success) {
            q = ldlt.solve(rhs);
            solved = (ldlt.info() == Eigen::Success);
        }
        if (!solved) {
            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt_amd;
            ldlt_amd.compute(Kt);
            if (ldlt_amd.info() == Eigen::Success) {
                q = ldlt_amd.solve(rhs);
                solved = (ldlt_amd.info() == Eigen::Success);
            }
        }
        if (!solved) {
            Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
            lu.analyzePattern(Kt);
            lu.factorize(Kt);
            if (lu.info() == Eigen::Success) {
                q = lu.solve(rhs);
                solved = (lu.info() == Eigen::Success);
            }
        }
        if (!solved) {
            return false;
        }
    }

    // Recover u = u0 + T q.
    u_out = u0 + tf.recover_update(q);
    return true;
}

}  // namespace tiemortar
