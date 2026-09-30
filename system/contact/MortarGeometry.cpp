// system/contact/MortarGeometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Mortar segment-to-segment geometry kernel (Puso & Laursen 2003, Section 3 /
// Appendix B). Pure geometry — no entt dependency (see MortarGeometry.h).

#include "contact/MortarGeometry.h"

#include <algorithm>
#include <cmath>

namespace mortar {

namespace {

constexpr int kNewtonMaxIter = 50;
constexpr double kParentEps = 1e-13;   // parent-coordinate convergence
constexpr double kAreaEps = 1e-13;     // degenerate polygon guard (scaled)
constexpr double kPlaneEps = 1e-12;    // degenerate plane guard

// Gauss-Radau triangle rules in area coordinates (L1, L2, L3) with weights
// summing to 1: contribution = A_p * sum_g w_g f(L_g). Rules: 1-point
// (centroid, degree 1), 3-point (edge midpoints, degree 2, exact for tet
// interfaces) and 7-point (degree 5, Cowper [17], the paper's default).
struct TriPoint {
    double L[3];
    double w;
};

int triangle_rule(int n_gauss, TriPoint pts[7]) {
    if (n_gauss == 1) {
        pts[0] = {{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}, 1.0};
        return 1;
    }
    if (n_gauss == 3) {
        for (int i = 0; i < 3; ++i) {
            pts[i].L[0] = pts[i].L[1] = pts[i].L[2] = 1.0 / 6.0;
            pts[i].L[static_cast<size_t>(i)] = 2.0 / 3.0;
            pts[i].w = 1.0 / 3.0;
        }
        return 3;
    }
    if (n_gauss == 7) {
        constexpr double a1 = 0.470142064105115;
        constexpr double b1 = 0.059715871789770;
        constexpr double w1 = 0.132394152788506;
        constexpr double a2 = 0.101286507323456;
        constexpr double b2 = 0.797426985353087;
        constexpr double w2 = 0.125939180544827;
        pts[0] = {{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}, 0.225};
        pts[1] = {{a1, a1, b1}, w1};
        pts[2] = {{a1, b1, a1}, w1};
        pts[3] = {{b1, a1, a1}, w1};
        pts[4] = {{a2, a2, b2}, w2};
        pts[5] = {{a2, b2, a2}, w2};
        pts[6] = {{b2, a2, a2}, w2};
        return 7;
    }
    return 0;
}

double triangle_area(const Vec3& a, const Vec3& b, const Vec3& c) {
    return 0.5 * (b - a).cross(c - a).norm();
}

// Newell area vector: 2 * signed area, normal-aligned (translation invariant).
Vec3 polygon_area_vector(const std::vector<Vec3>& poly) {
    Vec3 s = Vec3::Zero();
    const int n = static_cast<int>(poly.size());
    for (int i = 0; i < n; ++i) {
        s += poly[static_cast<size_t>(i)].cross(poly[static_cast<size_t>((i + 1) % n)]);
    }
    return 0.5 * s;
}

}  // namespace

// ---------------------------------------------------------------------------
// Shape functions
// ---------------------------------------------------------------------------

void facet_shape(const Facet& f, const Vec2& xi, double N[4]) {
    if (f.nnodes == 3) {
        N[0] = 1.0 - xi.x() - xi.y();
        N[1] = xi.x();
        N[2] = xi.y();
        N[3] = 0.0;
        return;
    }
    const double s = xi.x();
    const double t = xi.y();
    N[0] = (1.0 - s) * (1.0 - t) * 0.25;
    N[1] = (1.0 + s) * (1.0 - t) * 0.25;
    N[2] = (1.0 + s) * (1.0 + t) * 0.25;
    N[3] = (1.0 - s) * (1.0 + t) * 0.25;
}

void facet_shape_grad(const Facet& f, const Vec2& xi, Vec2 dN[4]) {
    if (f.nnodes == 3) {
        dN[0] = Vec2(-1.0, -1.0);
        dN[1] = Vec2(1.0, 0.0);
        dN[2] = Vec2(0.0, 1.0);
        dN[3].setZero();
        return;
    }
    const double s = xi.x();
    const double t = xi.y();
    dN[0] = Vec2(-(1.0 - t), -(1.0 - s)) * 0.25;
    dN[1] = Vec2((1.0 - t), -(1.0 + s)) * 0.25;
    dN[2] = Vec2((1.0 + t), (1.0 + s)) * 0.25;
    dN[3] = Vec2(-(1.0 + t), (1.0 - s)) * 0.25;
}

// ---------------------------------------------------------------------------
// Plane projection (Appendix B)
// ---------------------------------------------------------------------------

bool facet_plane(const Facet& f, Vec3& x0, Vec3& n) {
    const int nn = f.nnodes;
    double N[4];
    facet_shape(f, Vec2(0.0, 0.0), N);
    x0 = Vec3::Zero();
    for (int a = 0; a < nn; ++a) {
        x0 += N[a] * f.x[static_cast<size_t>(a)];
    }
    Vec2 dN[4];
    facet_shape_grad(f, Vec2(0.0, 0.0), dN);
    Vec3 t = Vec3::Zero();
    Vec3 s = Vec3::Zero();
    for (int a = 0; a < nn; ++a) {
        t += dN[a].x() * f.x[static_cast<size_t>(a)];
        s += dN[a].y() * f.x[static_cast<size_t>(a)];
    }
    const Vec3 n_un = t.cross(s);
    const double len = n_un.norm();
    if (len < kPlaneEps) {
        return false;  // degenerate facet
    }
    n = n_un / len;
    return true;
}

Facet project_facet(const Facet& f, const Vec3& x0, const Vec3& n) {
    Facet g = f;
    for (int a = 0; a < f.nnodes; ++a) {
        const Vec3& x = f.x[static_cast<size_t>(a)];
        g.x[static_cast<size_t>(a)] = x - (x - x0).dot(n) * n;
    }
    return g;
}

// ---------------------------------------------------------------------------
// Convex polygon clipping
// ---------------------------------------------------------------------------

double polygon_area(const std::vector<Vec3>& poly) {
    return polygon_area_vector(poly).norm();
}

std::vector<Vec3> clip_convex(const std::vector<Vec3>& subject,
                              const std::vector<Vec3>& clip) {
    if (subject.size() < 3 || clip.size() < 3) {
        return {};
    }
    // Clip orientation defines "inside" (right-hand rule). Orient the subject
    // consistently so opposite facet orientations clip correctly.
    const Vec3 n_clip = polygon_area_vector(clip);
    if (n_clip.norm() < kAreaEps) {
        return {};
    }
    std::vector<Vec3> poly = subject;
    if (polygon_area_vector(poly).dot(n_clip) < 0.0) {
        std::reverse(poly.begin(), poly.end());
    }

    const Vec3 n = n_clip.normalized();
    const int nc = static_cast<int>(clip.size());
    for (int e = 0; e < nc && !poly.empty(); ++e) {
        const Vec3 a = clip[static_cast<size_t>(e)];
        const Vec3 b = clip[static_cast<size_t>((e + 1) % nc)];
        const Vec3 edge = b - a;
        auto inside = [&](const Vec3& p) {
            return edge.cross(p - a).dot(n) >= 0.0;
        };
        std::vector<Vec3> out;
        const int ns = static_cast<int>(poly.size());
        for (int i = 0; i < ns; ++i) {
            const Vec3 s = poly[static_cast<size_t>(i)];
            const Vec3 t = poly[static_cast<size_t>((i + 1) % ns)];
            const bool s_in = inside(s);
            const bool t_in = inside(t);
            if (t_in) {
                if (!s_in) {
                    // Eq. B.9: segment/line intersection parametric form.
                    const Vec3 ds = t - s;
                    const double denom = ds.cross(edge).dot(n);
                    if (std::abs(denom) > 0.0) {
                        const double tau = (a - s).cross(edge).dot(n) / denom;
                        out.push_back(s + tau * ds);
                    }
                }
                out.push_back(t);
            } else if (s_in) {
                const Vec3 ds = t - s;
                const double denom = ds.cross(edge).dot(n);
                if (std::abs(denom) > 0.0) {
                    const double tau = (a - s).cross(edge).dot(n) / denom;
                    out.push_back(s + tau * ds);
                }
            }
        }
        poly = std::move(out);
    }
    return poly;
}

// ---------------------------------------------------------------------------
// Inverse mapping (Eq. 19)
// ---------------------------------------------------------------------------

bool facet_inverse(const Facet& f, const Vec3& x, Vec2& xi) {
    const int nn = f.nnodes;
    if (nn == 3) {
        // Closed form: x = x0 + xi*(x1-x0) + eta*(x2-x0) (least squares on the
        // 3x2 basis; the point lies in the facet plane in real usage).
        const Vec3 e1 = f.x[1] - f.x[0];
        const Vec3 e2 = f.x[2] - f.x[0];
        const Vec3 r = x - f.x[0];
        const Eigen::Matrix2d A = Eigen::Matrix2d{
            {e1.dot(e1), e1.dot(e2)},
            {e1.dot(e2), e2.dot(e2)}};
        const Eigen::Vector2d b(r.dot(e1), r.dot(e2));
        const Eigen::Matrix2d Ainv = A.inverse();
        if (!A.allFinite() || !Ainv.allFinite()) {
            return false;
        }
        const Eigen::Vector2d dxi = Ainv * b;
        xi = dxi;
        return true;
    }

    // Quad: damped-free Newton on the bilinear map with a 3x2 least-squares
    // step (the target lies on the facet plane, so the residual can vanish).
    xi = Vec2(0.0, 0.0);
    for (int it = 0; it < kNewtonMaxIter; ++it) {
        double N[4];
        facet_shape(f, xi, N);
        Vec2 dN[4];
        facet_shape_grad(f, xi, dN);
        Vec3 r = Vec3::Zero();
        Vec3 dx_xi = Vec3::Zero();
        Vec3 dx_eta = Vec3::Zero();
        for (int a = 0; a < nn; ++a) {
            const Vec3& xa = f.x[static_cast<size_t>(a)];
            r += N[a] * xa;
            dx_xi += dN[a].x() * xa;
            dx_eta += dN[a].y() * xa;
        }
        r -= x;
        Eigen::Matrix2d JtJ = Eigen::Matrix2d{
            {dx_xi.dot(dx_xi), dx_xi.dot(dx_eta)},
            {dx_xi.dot(dx_eta), dx_eta.dot(dx_eta)}};
        const Eigen::Vector2d rhs(-(dx_xi.dot(r)), -(dx_eta.dot(r)));
        const Eigen::Matrix2d JtJinv = JtJ.inverse();
        if (!JtJinv.allFinite()) {
            return false;  // degenerate Jacobian
        }
        const Eigen::Vector2d step = JtJinv * rhs;
        xi += step;
        if (step.norm() < kParentEps && r.norm() < 1e-9) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Nodal averaged normal (Appendix A, Eqs. A.2-A.4)
// ---------------------------------------------------------------------------

Vec3 averaged_normal(const std::vector<std::pair<Vec3, Vec3>>& corner_edges,
                     const std::vector<std::pair<Vec3, Vec3>>& ref_corner_edges) {
    const size_t nc = corner_edges.size();
    if (nc == 0 || ref_corner_edges.size() != nc) {
        return Vec3::Zero();
    }
    // Eq. A.3: n'_j(t) = v_j(t) x v_{j+1}(t) / ||v_j(0) x v_{j+1}(0)||.
    Vec3 sum_cur = Vec3::Zero();  // sum_j n'_j(t)
    Vec3 sum_ref = Vec3::Zero();  // sum_j n'_j(0) (denominator of Eq. A.4)
    for (size_t j = 0; j < nc; ++j) {
        const Vec3 cross_cur = corner_edges[j].first.cross(corner_edges[j].second);
        const Vec3 cross_ref = ref_corner_edges[j].first.cross(ref_corner_edges[j].second);
        const double ref_norm = cross_ref.norm();
        if (ref_norm <= 0.0) {
            return Vec3::Zero();  // degenerate reference corner
        }
        sum_cur += cross_cur / ref_norm;
        sum_ref += cross_ref / ref_norm;
    }
    const double denom = sum_ref.norm();
    if (denom <= 0.0) {
        return Vec3::Zero();
    }
    return sum_cur / denom;  // Eq. A.4
}

// ---------------------------------------------------------------------------
// Segment-pair integration (Section 3.1, Eqs. 16-22)
// ---------------------------------------------------------------------------

bool integrate_segment_pair(const Facet& k, const Facet& l, int n_gauss,
                            PairWeights& out, PairTangentData* tangent) {
    out = PairWeights{};
    if (tangent != nullptr) {
        *tangent = PairTangentData{};
        // Eigen fixed-size members are NOT zero-initialized by default; the
        // assembly below accumulates with +=, so clear them explicitly.
        for (int a = 0; a < 4; ++a) {
            tangent->Gmap[a].setZero();
            for (int b = 0; b < 4; ++b) {
                tangent->P1[a][b].setZero();
                tangent->P2[a][b].setZero();
            }
        }
        tangent->E1.setZero();
        tangent->E2.setZero();
    }
    TriPoint rule[7];
    const int ng = triangle_rule(n_gauss, rule);
    if (ng == 0) {
        return false;  // unsupported rule
    }

    // Step 1(a)-(b): plane of the non-mortar facet k and projection of both
    // facets onto it (Eqs. B.1-B.3).
    Vec3 x0, n;
    if (!facet_plane(k, x0, n)) {
        return false;
    }
    const Facet k_flat = project_facet(k, x0, n);
    const Facet l_flat = project_facet(l, x0, n);

    // Step 1(c)(i)-(iv): rough screen + clipping of the projected facets.
    std::vector<Vec3> sub(k_flat.nnodes);
    std::vector<Vec3> clp(l_flat.nnodes);
    for (int a = 0; a < k_flat.nnodes; ++a) {
        sub[static_cast<size_t>(a)] = k_flat.x[static_cast<size_t>(a)];
    }
    for (int c = 0; c < l_flat.nnodes; ++c) {
        clp[static_cast<size_t>(c)] = l_flat.x[static_cast<size_t>(c)];
    }
    const std::vector<Vec3> poly_raw = clip_convex(sub, clp);
    if (poly_raw.size() < 3) {
        return false;
    }
    const double poly_area = polygon_area(poly_raw);
    if (poly_area < kAreaEps) {
        return false;  // empty / degenerate overlap
    }
    // Orient the polygon CCW w.r.t. k's plane normal so pallet signed areas
    // (and hence the area-variation vectors J_p) are positive.
    std::vector<Vec3> poly = poly_raw;
    if (tangent != nullptr &&
        polygon_area_vector(poly).dot(n) < 0.0) {
        std::reverse(poly.begin(), poly.end());
    }

    // ---- Exact linearization setup (Appendix B; Section 4) -----------------
    // All operators are affine in dPhi = [dx^1_1..4 ; dx^2_1..4] (24), so each
    // is assembled exactly by evaluating the defining formula on the 24 unit
    // directions (frozen overlap combinatorics, per Section 4).
    using M24 = Eigen::Matrix<double, 24, 1>;
    Eigen::Matrix<double, 3, 24> Dn;    // dn = Dn * dPhi (center normal of k)
    if (tangent != nullptr) {
        auto& E1 = tangent->E1;
        auto& E2 = tangent->E2;
        // Reference quantities of the linearization point.
        double Nc_k[4];
        facet_shape(k, Vec2(0.0, 0.0), Nc_k);
        Vec2 dNc_k[4];
        facet_shape_grad(k, Vec2(0.0, 0.0), dNc_k);
        Vec3 t = Vec3::Zero();
        Vec3 s = Vec3::Zero();
        for (int b = 0; b < k.nnodes; ++b) {
            t += dNc_k[b].x() * k.x[static_cast<size_t>(b)];
            s += dNc_k[b].y() * k.x[static_cast<size_t>(b)];
        }
        const double ts_norm = t.cross(s).norm();

        auto delta_n = [&](const M24& d) -> Vec3 {
            Vec3 dt = Vec3::Zero();
            Vec3 ds = Vec3::Zero();
            for (int b = 0; b < k.nnodes; ++b) {
                dt += dNc_k[b].x() * d.segment<3>(3 * b);
                ds += dNc_k[b].y() * d.segment<3>(3 * b);
            }
            return (Eigen::Matrix3d::Identity() - n * n.transpose()) *
                   ((dt.cross(s) + t.cross(ds)) / ts_norm);
        };
        auto delta_xflat = [&](int side, int a, const M24& d) -> Vec3 {
            // Exact differential of x~_A = x_A - ((x_A - x0).n) n:
            //   dx~ = (I - nn^T) dx_a + nn^T dx0 - n (r.dn) - (r.n) dn
            // with r = x_A - x0 (the paper's Eq. B.4, completed: the last
            // term survives because r has an out-of-plane component).
            const int base = (side == 1) ? 3 * a : 12 + 3 * a;
            const Vec3 dx_a = d.segment<3>(base);
            Vec3 dx0 = Vec3::Zero();
            for (int b = 0; b < k.nnodes; ++b) {
                dx0 += Nc_k[b] * d.segment<3>(3 * b);
            }
            const Vec3 r = (side == 1 ? k.x[static_cast<size_t>(a)]
                                      : l.x[static_cast<size_t>(a)]) - x0;
            const Vec3 dn = delta_n(d);
            return (Eigen::Matrix3d::Identity() - n * n.transpose()) * dx_a +
                   n * n.dot(dx0) - n * r.dot(dn) - r.dot(n) * dn;
        };
        for (int c = 0; c < 24; ++c) {
            M24 e = M24::Zero();
            e[c] = 1.0;
            Dn.col(c) = delta_n(e);
            for (int a = 0; a < 4; ++a) {
                E1.block<3, 1>(3 * a, c) = delta_xflat(1, a, e);
                E2.block<3, 1>(3 * a, c) = delta_xflat(2, a, e);
            }
        }
    }

    // Polygon vertex provenance (geometric classification; Fig. 27):
    //   kind 0: non-mortar facet node a        (d-row = E1 row a,   Eq. B.7)
    //   kind 1: mortar facet node b            (d-row = E2 row b)
    //   kind 2: intersection of k-edge a and l-edge b (E_int, Eqs. B.9-B.10)
    struct Prov { int kind; int a; int b; };
    std::vector<Prov> prov;
    std::vector<Eigen::Matrix<double, 3, 24>> drow;  // per polygon vertex
    if (tangent != nullptr) {
        const auto& E1 = tangent->E1;
        const auto& E2 = tangent->E2;
        const double scale = std::max(1.0, poly_area);
        const double tol = 1e-9 * scale;
        auto seg_dist2 = [](const Vec3& p, const Vec3& a, const Vec3& b) {
            const Vec3 ab = b - a;
            const double tt =
                std::clamp((p - a).dot(ab) / ab.squaredNorm(), 0.0, 1.0);
            return (p - (a + tt * ab)).squaredNorm();
        };
        prov.resize(poly.size());
        drow.resize(poly.size());
        for (size_t v = 0; v < poly.size(); ++v) {
            const Vec3& x = poly[v];
            Prov pr{-1, -1, -1};
            for (int a = 0; a < k.nnodes && pr.kind < 0; ++a) {
                if ((x - k_flat.x[static_cast<size_t>(a)]).norm() < tol) {
                    pr = {0, a, -1};
                }
            }
            for (int b = 0; b < l.nnodes && pr.kind < 0; ++b) {
                if ((x - l_flat.x[static_cast<size_t>(b)]).norm() < tol) {
                    pr = {1, -1, b};
                }
            }
            if (pr.kind < 0) {
                // Intersection: nearest supporting edges (Eq. B.9).
                int ei = -1;
                int ej = -1;
                double di = tol * tol;
                double dj = tol * tol;
                for (int i = 0; i < k.nnodes; ++i) {
                    const double d2 = seg_dist2(
                        x, k_flat.x[static_cast<size_t>(i)],
                        k_flat.x[static_cast<size_t>((i + 1) % k.nnodes)]);
                    if (d2 < di) {
                        di = d2;
                        ei = i;
                    }
                }
                for (int j = 0; j < l.nnodes; ++j) {
                    const double d2 = seg_dist2(
                        x, l_flat.x[static_cast<size_t>(j)],
                        l_flat.x[static_cast<size_t>((j + 1) % l.nnodes)]);
                    if (d2 < dj) {
                        dj = d2;
                        ej = j;
                    }
                }
                pr = {2, ei, ej};
            }
            prov[v] = pr;

            // d-row of this vertex.
            Eigen::Matrix<double, 3, 24> row = Eigen::Matrix<double, 3, 24>::Zero();
            if (pr.kind == 0) {
                row = E1.block<3, 24>(3 * pr.a, 0);
            } else if (pr.kind == 1) {
                row = E2.block<3, 24>(3 * pr.b, 0);
            } else {
                // E_int: exact directional derivative of Eq. B.9 (B.10).
                const int a = pr.a;
                const int b = pr.b;
                const Vec3 xa = k_flat.x[static_cast<size_t>(a)];
                const Vec3 xab = k_flat.x[static_cast<size_t>((a + 1) % k.nnodes)];
                const Vec3 xb = l_flat.x[static_cast<size_t>(b)];
                const Vec3 xbb = l_flat.x[static_cast<size_t>((b + 1) % l.nnodes)];
                const Vec3 e1v = xab - xa;
                const Vec3 e2v = xbb - xb;
                const Vec3 wv = xb - xa;
                const Vec3 cnum = wv.cross(e2v);
                const Vec3 cden = e1v.cross(e2v);
                const double num = cnum.dot(n);
                const double den = cden.dot(n);
                const double tau = num / den;
                auto delta_xint = [&](const M24& d) -> Vec3 {
                    const Vec3 dxa = E1.block<3, 24>(3 * a, 0) * d;
                    const Vec3 dxab = E1.block<3, 24>(3 * ((a + 1) % k.nnodes), 0) * d;
                    const Vec3 dxb = E2.block<3, 24>(3 * b, 0) * d;
                    const Vec3 dxbb = E2.block<3, 24>(3 * ((b + 1) % l.nnodes), 0) * d;
                    const Vec3 dn = Dn * d;
                    const Vec3 dw = dxb - dxa;
                    const Vec3 de1 = dxab - dxa;
                    const Vec3 de2 = dxbb - dxb;
                    const double dnum = (dw.cross(e2v) + wv.cross(de2)).dot(n) +
                                        cnum.dot(dn);
                    const double dden = (de1.cross(e2v) + e1v.cross(de2)).dot(n) +
                                        cden.dot(dn);
                    const double dtau = (dnum - tau * dden) / den;
                    // x_int = xa + tau * e1 (matching clip_convex, Eq. B.9
                    // with this implementation's edge orientations).
                    return dxa + (dtau * e1v + tau * de1);
                };
                for (int c = 0; c < 24; ++c) {
                    M24 e = M24::Zero();
                    e[c] = 1.0;
                    row.col(c) = delta_xint(e);
                }
            }
            drow[v] = row;
            tangent->Drows.push_back(row);
        }
    }

    // Step 1(c)(v): pallet triangulation from the geometric center.
    Vec3 xc = Vec3::Zero();
    for (const Vec3& p : poly) {
        xc += p;
    }
    xc /= static_cast<double>(poly.size());

    // Center d-row (Eq. B.6/B.11): mean of the boundary vertex d-rows.
    Eigen::Matrix<double, 3, 24> dxc_row = Eigen::Matrix<double, 3, 24>::Zero();
    if (tangent != nullptr) {
        for (size_t v = 0; v < poly.size(); ++v) {
            dxc_row += drow[v];
        }
        dxc_row /= static_cast<double>(poly.size());
    }

    // Steps 1(c)(vi)-(ix): Gauss points, inverse mappings, weight assembly.
    const int np = static_cast<int>(poly.size());
    for (int p = 0; p < np; ++p) {
        const Vec3 v0 = poly[static_cast<size_t>(p)];
        const Vec3 v1 = poly[static_cast<size_t>((p + 1) % np)];
        const Vec3 v2 = xc;
        const double Ap = triangle_area(v0, v1, v2);
        if (Ap < kAreaEps) {
            continue;  // degenerate pallet (duplicated clip vertex)
        }
        out.area += Ap;

        // Pallet operators (Section 4): D_p rows = [d(v_p); d(v_p+1); d(x_c)].
        Eigen::Matrix<double, 9, 24> Dp;
        Vec3 verts[3] = {v0, v1, v2};
        if (tangent != nullptr) {
            Dp.block<3, 24>(0, 0) = drow[static_cast<size_t>(p)];
            Dp.block<3, 24>(3, 0) = drow[static_cast<size_t>((p + 1) % np)];
            Dp.block<3, 24>(6, 0) = dxc_row;
        }
        // J_p: dA^p = J_p . [dv0; dv1; dv2] (Eq. 36-38); grad of the triangle
        // area w.r.t. its vertices: 0.5 n x (x_k - x_j), cyclic.
        Eigen::Matrix<double, 9, 1> Jp;
        if (tangent != nullptr) {
            // dA/dv_i = 0.5 n x (v_k - v_j), (i,j,k) cyclic (verified against
            // the direct derivative of 0.5 (v1-v0) x (v2-v0) . n).
            const Vec3 g0 = 0.5 * n.cross(verts[2] - verts[1]);
            const Vec3 g1 = 0.5 * n.cross(verts[0] - verts[2]);
            const Vec3 g2 = 0.5 * n.cross(verts[1] - verts[0]);
            Jp << g0, g1, g2;
        }
        // Paper's Eq. 38 convention: dA^p/A^p = J_p^T D_p dPhi, i.e. the
        // RELATIVE area variation -- divide the absolute gradient by A_p.
        const M24 DpT_Jp = (tangent != nullptr)
                               ? M24(Dp.transpose() * Jp / Ap)
                               : M24::Zero();

        // Per-pallet weight-variation vectors (Eq. 40), summed over the
        // pallet's gauss points; needed for the pair totals AND for the
        // N_p' term of the gap map (Eq. 43).
        M24 P1p[4][4];
        M24 P2p[4][4];
        if (tangent != nullptr) {
            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    P1p[a][b].setZero();
                    P2p[a][b].setZero();
                }
            }
        }

        for (int g = 0; g < ng; ++g) {
            // Physical gauss point on the pallet (Eq. 18, barycentric form).
            const Vec3 xp = rule[g].L[0] * v0 + rule[g].L[1] * v1 +
                            rule[g].L[2] * v2;
            // Inverse mappings to both parent domains (Eq. 19).
            Vec2 xi1, xi2;
            if (!facet_inverse(k_flat, xp, xi1)) {
                return false;
            }
            if (!facet_inverse(l_flat, xp, xi2)) {
                return false;
            }
            double N1[4];
            double N2[4];
            facet_shape(k, xi1, N1);
            facet_shape(l, xi2, N2);
            const double dw = rule[g].w * Ap;
            for (int a = 0; a < k.nnodes; ++a) {
                for (int b = 0; b < k.nnodes; ++b) {
                    out.n1[a][b] += dw * N1[a] * N1[b];
                }
                for (int c = 0; c < l.nnodes; ++c) {
                    out.n2[a][c] += dw * N1[a] * N2[c];
                }
            }

            if (tangent == nullptr) {
                continue;
            }
            // Shape function gradients and covariant bases of the projected
            // facets at the gauss points (Eq. 30-32).
            Vec2 dN1[4];
            Vec2 dN2[4];
            facet_shape_grad(k, xi1, dN1);
            facet_shape_grad(l, xi2, dN2);
            Vec3 tau1[2] = {Vec3::Zero(), Vec3::Zero()};
            Vec3 tau2[2] = {Vec3::Zero(), Vec3::Zero()};
            for (int a = 0; a < k.nnodes; ++a) {
                tau1[0] += dN1[a].x() * k_flat.x[static_cast<size_t>(a)];
                tau1[1] += dN1[a].y() * k_flat.x[static_cast<size_t>(a)];
            }
            for (int c = 0; c < l.nnodes; ++c) {
                tau2[0] += dN2[c].x() * l_flat.x[static_cast<size_t>(c)];
                tau2[1] += dN2[c].y() * l_flat.x[static_cast<size_t>(c)];
            }
            Eigen::Matrix2d m1, m2;
            m1 << tau1[0].dot(tau1[0]), tau1[0].dot(tau1[1]),
                  tau1[1].dot(tau1[0]), tau1[1].dot(tau1[1]);
            m2 << tau2[0].dot(tau2[0]), tau2[0].dot(tau2[1]),
                  tau2[1].dot(tau2[0]), tau2[1].dot(tau2[1]);
            const Eigen::Matrix2d minv1 = m1.inverse();
            const Eigen::Matrix2d minv2 = m2.inverse();

            // Per-side P vectors at this gauss point (Eqs. 34-35).
            M24 Pc1[4] = {M24::Zero(), M24::Zero(), M24::Zero(), M24::Zero()};
            M24 Pc2[4] = {M24::Zero(), M24::Zero(), M24::Zero(), M24::Zero()};
            for (int beta = 0; beta < 2; ++beta) {
                // Eq. 35: T_beta^i = D_p^T [N_I(xi_g) tau_beta^i]_{I=1..3} --
                // each side uses its OWN covariant basis.
                Eigen::Matrix<double, 9, 1> tb1;
                Eigen::Matrix<double, 9, 1> tb2;
                for (int I = 0; I < 3; ++I) {
                    tb1.segment<3>(3 * I) = rule[g].L[I] * tau1[beta];
                    tb2.segment<3>(3 * I) = rule[g].L[I] * tau2[beta];
                }
                const M24 T_beta1 = Dp.transpose() * tb1;
                const M24 T_beta2 = Dp.transpose() * tb2;
                Eigen::Matrix<double, 12, 1> tt1;
                Eigen::Matrix<double, 12, 1> tt2;
                for (int a = 0; a < 4; ++a) {
                    tt1.segment<3>(3 * a) = N1[a] * tau1[beta];
                    tt2.segment<3>(3 * a) = N2[a] * tau2[beta];
                }
                const M24 Tt1_beta = tangent->E1.transpose() * tt1;
                const M24 Tt2_beta = tangent->E2.transpose() * tt2;
                const M24 dT1 = T_beta1 - Tt1_beta;
                const M24 dT2 = T_beta2 - Tt2_beta;
                for (int a = 0; a < k.nnodes; ++a) {
                    Pc1[a] += dN1[a].x() * minv1(0, beta) * dT1 +
                              dN1[a].y() * minv1(1, beta) * dT1;
                }
                for (int c = 0; c < l.nnodes; ++c) {
                    Pc2[c] += dN2[c].x() * minv2(0, beta) * dT2 +
                              dN2[c].y() * minv2(1, beta) * dT2;
                }
            }

            // Per-pallet weight-variation accumulation (Eq. 40) and the N_p
            // part of the gap map (Eqs. 42-43).
            for (int a = 0; a < k.nnodes; ++a) {
                for (int b = 0; b < k.nnodes; ++b) {
                    P1p[a][b] += dw * (N1[b] * Pc1[a] + N1[a] * Pc1[b]) +
                                 (dw * N1[a] * N1[b]) * DpT_Jp;
                }
                for (int c = 0; c < l.nnodes; ++c) {
                    P2p[a][c] += dw * (N2[c] * Pc1[a] + N1[a] * Pc2[c]) +
                                 (dw * N1[a] * N2[c]) * DpT_Jp;
                }
                for (int d = 0; d < k.nnodes; ++d) {
                    tangent->Gmap[a].block<3, 3>(0, 3 * d) +=
                        dw * N1[a] * N1[d] * Eigen::Matrix3d::Identity();
                }
                for (int d = 0; d < l.nnodes; ++d) {
                    tangent->Gmap[a].block<3, 3>(0, 12 + 3 * d) -=
                        dw * N1[a] * N2[d] * Eigen::Matrix3d::Identity();
                }
            }
        }

        // Pair totals (Eq. 40) and the N_p' gap-map term (Eq. 43): the full
        // outer products x_D x P_AD over the 24 pair dofs.
        if (tangent != nullptr) {
            for (int a = 0; a < k.nnodes; ++a) {
                for (int d = 0; d < k.nnodes; ++d) {
                    tangent->P1[a][d] += P1p[a][d];
                    tangent->Gmap[a] += k.x[static_cast<size_t>(d)] *
                                        P1p[a][d].transpose();
                }
                for (int d = 0; d < l.nnodes; ++d) {
                    tangent->P2[a][d] += P2p[a][d];
                    tangent->Gmap[a] -= l.x[static_cast<size_t>(d)] *
                                        P2p[a][d].transpose();
                }
            }
        }
    }
    return out.area > kAreaEps;
}

}  // namespace mortar
