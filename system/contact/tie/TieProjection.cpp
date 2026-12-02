// system/contact/tie/TieProjection.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Facet projection helpers of the tie kernel: master-shape projection onto
// the slave plane, retained-gap corner gradients and the T6 line/plane
// intersection. Moved verbatim out of contact/TieMortar.cpp.

#include <cmath>
#include <limits>

#include "contact/tie/TieDetail.h"

namespace tiemortar {
namespace detail {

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
                            mortar::Vec3 grad[4]) {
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
                                 mortar::Vec3 grad[8],
                                 mortar::Vec2* xi_out) {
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

}  // namespace detail
}  // namespace tiemortar
