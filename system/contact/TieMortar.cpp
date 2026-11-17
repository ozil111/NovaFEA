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

}  // namespace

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

// ---------------------------------------------------------------------------
// Weight assembly (Eqs. 5-8 + 18-22)
// ---------------------------------------------------------------------------

TieWeights assemble_tie_weights(
    const std::vector<Facet>& slave_facets,
    const std::vector<std::array<int, 4>>& slave_nodes,
    const std::vector<Facet>& master_facets,
    const std::vector<std::array<int, 4>>& master_nodes,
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
    // slave node, one entry per 49/28-point sample for the deformed-normal
    // gap-rotation term (NLGEOM; see TieMortar.h GapRotationSampleT).
    std::unordered_map<int, std::vector<GapRotationSample<int>>> n_gap_samples;
    // Geometric node areas (equal_weight branch only): sum_q w_q N_A(q),
    // the native (s42-identified) normalization of the sampled weights.
    std::unordered_map<int, double> sampling_area;

    std::vector<BBox> master_bbox(master_facets.size());
    for (size_t l = 0; l < master_facets.size(); ++l) {
        master_bbox[l] = facet_bbox(master_facets[l]);
        if (screen_tolerance > 0.0) {
            const mortar::Vec3 pad =
                mortar::Vec3::Constant(screen_tolerance);
            master_bbox[l].lo -= pad;
            master_bbox[l].hi += pad;
        }
    }

    // Coverage scale for the degenerate-mass threshold.
    double area_scale = 0.0;
    for (const Facet& f : slave_facets) {
        mortar::Vec3 x0, n;
        if (mortar::facet_plane(f, x0, n)) {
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
        const Facet& fk = slave_facets[k];
        Eigen::Matrix4d a;
        if (!build_dual_basis(fk, a)) {
            result.degenerate_facets.push_back(k);
            continue;
        }
        const BBox bk = facet_bbox(fk);
        double covered_area = 0.0;

        for (size_t l = 0; l < master_facets.size(); ++l) {
            if (!bbox_overlap(bk, master_bbox[l])) {
                continue;  // rough screen (§2.2 step i-ii)
            }
            mortar::PairWeights pw;
            if (!mortar::integrate_segment_pair(fk, master_facets[l],
                                                n_gauss, pw)) {
                continue;  // no (or degenerate) overlap
            }
            if (equal_weight) {
                mortar::Vec3 xs, ns, xm, nm;
                const Facet& m = master_facets[l];
                if (!mortar::facet_plane(fk, xs, ns) ||
                    !mortar::facet_plane(m, xm, nm) ||
                    std::abs(ns.dot(nm)) < 1.0 - 1e-10) {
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
            if (std::abs(covered_area - area) > 1e-7 * area) {
                result.error = "equal_weight requires complete, non-overlapping slave coverage";
                return result;
            }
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
            auto accumulate_sample = [&](const double Ns[4], double weight) {
                mortar::Vec3 x = mortar::Vec3::Zero();
                for (int A = 0; A < fk.nnodes; ++A) {
                    x += Ns[A] * fk.x[A];
                    sampling_area[slave_nodes[k][static_cast<size_t>(A)]] +=
                        weight * Ns[A];
                }
                for (size_t l = 0; l < master_facets.size(); ++l) {
                    if (!bbox_overlap(bk, master_bbox[l])) continue;
                    const Facet& m = master_facets[l];
                    double Nm[4] = {};
                    mortar::Vec3 gm[4];
                    if (!projected_master_shape(m, x, origin, normal, Nm, gm)) continue;
                    // Retained master->slave plane gap along the master->slave
                    // normal (zero for touching facets): a master-surface
                    // rotation drags the retained gap vector with the surface
                    // normal, so the constraint gains a tangential term
                    // -g * grad N_B (outer) n_ms (s41 candidate).
                    const double h = normal.dot(m.x[0] - origin);
                    const double gap = std::abs(h);
                    const mortar::Vec3 n_ms = (h <= 0.0) ? normal : -normal;
                    for (int A = 0; A < fk.nnodes; ++A) {
                        double nhat = 0.0;
                        for (int C = 0; C < fk.nnodes; ++C) nhat += a(A, C) * Ns[C];
                        for (int B = 0; B < m.nnodes; ++B) {
                            n2[slave_nodes[k][A]][master_nodes[l][B]] += weight * nhat * Nm[B];
                        }
                        if (gap > 0.0) {
                            auto& rowmap = n_offset[slave_nodes[k][A]];
                            for (int B = 0; B < m.nnodes; ++B) {
                                const int mB = master_nodes[l][B];
                                auto it = rowmap.find(mB);
                                if (it == rowmap.end()) {
                                    it = rowmap.emplace(mB, Eigen::Matrix3d::Zero()).first;
                                }
                                for (int c = 0; c < 3; ++c) {
                                    for (int d = 0; d < 3; ++d) {
                                        it->second(c, d) +=
                                            weight * nhat * (-gap) * gm[B](c) * n_ms(d);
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
                                gs.dn1[static_cast<size_t>(B)] = gm[B].dot(e1);
                                gs.dn2[static_cast<size_t>(B)] = gm[B].dot(e2);
                            }
                            gs.beta = weight * nhat * gap *
                                      ((h <= 0.0) ? 1.0 : -1.0);
                            gs.e1 = e1;
                            gs.e2 = e2;
                            n_gap_samples[slave_nodes[k][A]].push_back(
                                std::move(gs));
                        }
                    }
                    return true;  // do not count shared master edges twice
                }
                result.error = "equal_weight sample has no master facet";
                return false;
            };
            if (triangle) {
                const double alpha = std::sqrt(2.0 / 3.0);
                for (int j = 0; j <= 6; ++j) {
                    for (int i = 0; i <= 6 - j; ++i) {
                        const double Ns[4] = {(1.0-alpha)/3.0 + alpha*(6-i-j)/6.0,
                                              (1.0-alpha)/3.0 + alpha*i/6.0,
                                              (1.0-alpha)/3.0 + alpha*j/6.0, 0.0};
                        if (!accumulate_sample(Ns, area / 28.0)) return result;
                    }
                }
            } else {
                // Per direction sqrt(3)/2 * {-1,-2/3,...,1}. Point weights
                // follow the bilinear surface Jacobian, 4|J(q)|/49 (constant
                // A/49 for parallelograms; the s42-identified native rule for
                // general planar quads).
                const double scale = std::sqrt(3.0) / 2.0;
                for (int j = 0; j < 7; ++j) {
                    for (int i = 0; i < 7; ++i) {
                        const mortar::Vec2 xi(scale * (i - 3) / 3.0,
                                              scale * (j - 3) / 3.0);
                        double Ns[4];
                        mortar::facet_shape(fk, xi, Ns);
                        if (!accumulate_sample(
                                Ns, 4.0 * quad_point_jacobian(fk, xi) / 49.0)) {
                            return result;
                        }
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
            if (diag <= mass_eps) {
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
            if (it2 != n2.end()) {
                for (const auto& [m, v] : it2->second) {  // std::map: masters sorted
                    if (std::abs(v) > kWeightEps * diag) {
                        row.masters.push_back(m);
                        row.weights.push_back(v / diag);  // Eq. 22
                    }
                }
            }
            auto ito = n_offset.find(s);
            if (ito != n_offset.end()) {
                for (const auto& [m, M] : ito->second) {  // std::map: sorted
                    if (M.cwiseAbs().maxCoeff() > kWeightEps * diag) {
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
    return result;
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
