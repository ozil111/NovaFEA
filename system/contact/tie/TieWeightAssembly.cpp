// system/contact/tie/TieWeightAssembly.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Weight assembly of the dual mortar tie (Puso 2004, Eqs. 5-8 + 18-22).
// The driver screens slave facets; each face type owns its own contribution
// (quadratic sampling, linear overlap, linear equal-weight sampling) and the
// constraint rows are emitted once at the end.

#include <algorithm>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "contact/tie/TieDetail.h"

namespace tiemortar {

using detail::bbox_overlap;
using detail::BBox;
using detail::facet_corner_gap_gradient;
using detail::kMassEps;
using detail::kT6RuleA;
using detail::kT6RuleH;
using detail::kT6SamplePerm;
using detail::kWeightEps;
using detail::projected_master_shape_quad;
using detail::quad_area;
using detail::quad_point_jacobian;
using detail::t6_projection_distance;
using detail::tie_facet_bbox;
using detail::tie_normalize_fma;
using detail::to_linear_facet;

namespace {

// Assembled dual integrals (Eq. 5 with N_hat multipliers):
//   n1[A][B]: slave-slave mass, diagonal (== D_AA) for complete coverage
//   n2[A][C]: slave-master coupling
struct Accumulator {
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
    std::vector<size_t> degenerate_facets;  // slave facets whose dual basis failed
    std::string error;                      // sampling branch unsupported or incomplete
};

// Quadratic slave facets (T6/Q8): equal-weight sampling only.
bool assemble_quadratic_slave_facet(
    const TieFacet& fk_t, const BBox& bk,
    const std::vector<std::array<int, 8>>& slave_nodes,
    const std::vector<TieFacet>& master_facets,
    const std::vector<std::array<int, 8>>& master_nodes,
    const std::vector<BBox>& master_bbox,
    const std::vector<mortar::Vec3>& master_plane_normal, size_t k,
    double mass_eps, bool equal_weight, Accumulator& acc) {
    if (!equal_weight) {
        acc.error =
            "quadratic tie facets (T6/Q8) require equal_weight "
            "integration; the overlap branch supports linear facets only";
        return false;
    }
    Eigen::Matrix<double, 8, 8> a;
    Eigen::Matrix<double, 8, 1> facet_diag;
    std::vector<std::pair<mortar::Vec2, double>> samples;
    mortar::Vec3 origin, normal;
    if (!build_dual_basis(fk_t, a, &facet_diag) ||
        !quadratic_sample_points(fk_t, samples) ||
        !tie_facet_plane(fk_t, origin, normal)) {
        acc.degenerate_facets.push_back(k);
        return true;
    }
    double area = 0.0;
    for (const auto& s : samples) {
        area += s.second;
    }
    if (!(area > mass_eps)) {
        acc.degenerate_facets.push_back(k);
        return true;
    }
    // Normalization actually used by the dual transform (node integral,
    // or the positive mass diagonal for T6 corners).
    for (int A = 0; A < fk_t.nnodes; ++A) {
        acc.sampling_area[slave_nodes[k][static_cast<size_t>(A)]] +=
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
                    acc.error =
                        "equal_weight requires parallel planar facets";
                    return false;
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
                    acc.error =
                        "equal_weight requires parallel planar facets";
                    return false;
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
            acc.error = "equal_weight sample has no master facet";
            return false;
        }
        {
            const size_t l = chosen;
            const TieFacet& m = master_facets[l];
            if (std::abs(normal.dot(master_plane_normal[l])) <
                1.0 - 1e-10) {
                acc.error =
                    "equal_weight requires parallel planar facets";
                return false;
            }
            double Nm[8];
            mortar::Vec3 gm[8];
            mortar::Vec2 xi = mortar::Vec2::Zero();
            if (!projected_master_shape_quad(m, x, origin, normal, Nm,
                                             gm, &xi)) {
                acc.error =
                    "equal_weight sample cannot be projected onto the "
                    "selected master facet";
                return false;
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
                    acc.n2[sA][master_nodes[l][static_cast<size_t>(B)]] +=
                        w * nhat * Nm[B];
                }
                if (gap > 0.0) {
                    auto& rowmap = acc.n_offset[sA];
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
                    acc.n_gap_samples[sA].push_back(std::move(gs));
                }
            }
        }
        covered_area += w;  // do not count shared edges twice
    }
    if (std::abs(covered_area - area) > 1e-7 * area) {
        acc.error =
            "equal_weight requires complete, non-overlapping slave coverage";
        return false;
    }
    return true;
}

// Linear slave facets (T3/Q4): overlap integration (clip + Gauss-Radau).
// In the equal-weight branch this still supplies the covered area and the
// slave-slave mass; the coupling n2 is replaced by sampling.
bool assemble_linear_overlap_facet(
    const Facet& fk, const Eigen::Matrix4d& a, const BBox& bk, size_t k,
    const std::vector<TieFacet>& master_facets,
    const std::vector<std::array<int, 8>>& master_nodes,
    const std::vector<std::array<int, 8>>& slave_nodes,
    const std::vector<BBox>& master_bbox,
    const std::vector<mortar::Vec3>& master_plane_normal, int n_gauss,
    bool equal_weight, double& covered_area, bool& all_linear_masters,
    Accumulator& acc) {
    for (size_t l = 0; l < master_facets.size(); ++l) {
        if (!bbox_overlap(bk, master_bbox[l])) {
            continue;  // rough screen (§2.2 step i-ii)
        }
        if (master_facets[l].nnodes > 4) {
            all_linear_masters = false;  // clip coverage undefined
            if (!equal_weight) {
                acc.error =
                    "quadratic master facets (T6/Q8) require equal_weight "
                    "integration; the overlap branch supports linear facets only";
                return false;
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
                acc.error = "equal_weight requires parallel planar facets";
                return false;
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
                acc.n1[sA][slave_nodes[k][static_cast<size_t>(B)]] += v;
            }
            if (equal_weight) continue;  // exact n2 replaced by sampling
            const int nl = master_facets[l].nnodes;
            for (int C = 0; C < nl; ++C) {
                double v = 0.0;
                for (int B = 0; B < fk.nnodes; ++B) {
                    v += a(A, B) * pw.n2[B][C];
                }
                acc.n2[sA][master_nodes[l][static_cast<size_t>(C)]] += v;
            }
        }
    }
    return true;
}

// Distance from a point to an axis-aligned box (zero inside).
double bbox_point_distance(const BBox& b, const mortar::Vec3& p) {
    double d2 = 0.0;
    for (int c = 0; c < 3; ++c) {
        const double v = p[static_cast<ptrdiff_t>(c)];
        const double lo = b.lo[static_cast<ptrdiff_t>(c)];
        const double hi = b.hi[static_cast<ptrdiff_t>(c)];
        const double d = (v < lo) ? (lo - v) : ((v > hi) ? (v - hi) : 0.0);
        d2 += d * d;
    }
    return std::sqrt(d2);
}

// Euclidean distance from a point to a straight segment.
double point_segment_distance(const mortar::Vec3& p, const mortar::Vec3& a,
                              const mortar::Vec3& b) {
    const mortar::Vec3 ab = b - a;
    const double len2 = ab.squaredNorm();
    double t = 0.0;
    if (len2 > 0.0) {
        t = (p - a).dot(ab) / len2;
        t = std::min(1.0, std::max(0.0, t));
    }
    return (p - (a + t * ab)).norm();
}

// Euclidean distance from a point to a finite master facet: the
// perpendicular distance when the point projects inside the facet,
// otherwise the distance to the nearest boundary point (the native
// criterion is the distance to the closest point of the finite master
// face). Curved T6/Q8 edges are followed through their corner and
// midside nodes.
double point_facet_distance(const TieFacet& m, const mortar::Vec3& p) {
    mortar::Vec3 mo, mn;
    if (tie_facet_plane(m, mo, mn)) {
        double Nm[8];
        if (projected_master_shape_quad(m, p, mo, mn, Nm)) {
            return std::abs(mn.dot(p - mo));
        }
    }
    static constexpr int kT3[3] = {0, 1, 2};
    static constexpr int kQ4[4] = {0, 1, 2, 3};
    static constexpr int kT6[6] = {0, 3, 1, 4, 2, 5};
    static constexpr int kQ8[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    const int* loop = nullptr;
    int n = 0;
    switch (m.nnodes) {
        case 3: loop = kT3; n = 3; break;
        case 4: loop = kQ4; n = 4; break;
        case 6: loop = kT6; n = 6; break;
        case 8: loop = kQ8; n = 8; break;
        default: return std::numeric_limits<double>::infinity();
    }
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
        best = std::min(best, point_segment_distance(
            p, m.x[static_cast<size_t>(loop[i])],
            m.x[static_cast<size_t>(loop[(i + 1) % n])]));
    }
    return best;
}

// True when a slave node lies within the requested tolerance of the finite
// master surface. The padded master boxes are supersets of their facets, so
// a box farther than the tolerance cannot hold a closer facet.
bool node_within_master_tolerance(const mortar::Vec3& x,
                                  const std::vector<TieFacet>& master_facets,
                                  const std::vector<BBox>& master_bbox,
                                  double tolerance) {
    for (size_t l = 0; l < master_facets.size(); ++l) {
        if (bbox_point_distance(master_bbox[l], x) > tolerance) continue;
        if (point_facet_distance(master_facets[l], x) <= tolerance) {
            return true;
        }
    }
    return false;
}

// Linear slave facets (T3/Q4): equal-weight sampling (S49 triangles,
// S06/S64_1 quads). Requires parallel planar facets; partial coverage uses the
// discrete dual transform of the hitting samples only.
bool assemble_linear_equal_weight_facet(
    const Facet& fk, const Eigen::Matrix4d& a, const BBox& bk, size_t k,
    const std::vector<std::array<int, 8>>& slave_nodes,
    const std::vector<TieFacet>& master_facets,
    const std::vector<std::array<int, 8>>& master_nodes,
    const std::vector<BBox>& master_bbox,
    const std::vector<mortar::Vec3>& master_plane_normal,
    double covered_area, bool all_linear_masters, double node_tolerance,
    Accumulator& acc) {
    mortar::Vec3 origin, normal;
    if (!mortar::facet_plane(fk, origin, normal) ||
        (fk.nnodes != 3 && fk.nnodes != 4)) {
        acc.error = "equal_weight requires planar T3 or Q4 slave facets";
        return false;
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
        acc.error = "equal_weight sample has no master facet";
        return false;
    }
    if (n_hit == 0) {
        acc.degenerate_facets.push_back(k);  // no master coverage
        return true;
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
    bool active_nodes[4] = {true, true, true, true};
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
            acc.degenerate_facets.push_back(k);
            return true;
        }
        a_local.topLeftCorner(fk.nnodes, fk.nnodes) =
            d_sampled.head(fk.nnodes).asDiagonal() * lu.inverse();
        // S66 native selection: a partially covered facet only activates
        // nodes that maximize the slave shape function at a hitting sample.
        // A full-rank sampled dual alone does not activate extrapolated
        // nodes. S64_1 still marks all four nodes and keeps its signed
        // extrapolation rows.
        for (int A = 0; A < fk.nnodes; ++A) active_nodes[A] = false;
        for (size_t q = 0; q < samples.size(); ++q) {
            if (!hits[q].found) continue;
            const Sample& s = samples[q];
            const double max_n = *std::max_element(s.Ns, s.Ns + fk.nnodes);
            for (int A = 0; A < fk.nnodes; ++A) {
                if (s.Ns[A] >= max_n * 0.9999999999999998) {
                    active_nodes[A] = true;
                }
            }
        }
        // An explicit tie position tolerance is a user request to constrain
        // every slave node within that distance of the master surface. The
        // sample-maxima rule above would otherwise drop such a node (its
        // support lies outside the coverage, so no hitting sample maximizes
        // there) even though the sampled dual is full rank and its
        // extrapolation row is valid. Activate those nodes as well; the
        // bounding-box screen alone cannot express this, so the tolerance is
        // tested against the node-to-finite-master-face distance.
        if (node_tolerance > 0.0) {
            for (int A = 0; A < fk.nnodes; ++A) {
                if (active_nodes[A]) continue;
                if (node_within_master_tolerance(fk.x[A], master_facets,
                                                 master_bbox,
                                                 node_tolerance)) {
                    active_nodes[A] = true;
                }
            }
        }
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
            if (!active_nodes[A]) continue;
            const int sA = slave_nodes[k][static_cast<size_t>(A)];
            acc.sampling_area[sA] += s.weight * s.Ns[A];
            double nhat = 0.0;
            for (int C = 0; C < fk.nnodes; ++C) {
                nhat += a_used(A, C) * s.Ns[C];
            }
            for (int B = 0; B < m.nnodes; ++B) {
                acc.n2[sA][master_nodes[l][static_cast<size_t>(B)]] +=
                    s.weight * nhat * hits[q].Nm[B];
            }
            if (gap > 0.0) {
                auto& rowmap = acc.n_offset[sA];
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
                acc.n_gap_samples[sA].push_back(std::move(gs));
            }
        }
    }
    return true;
}

// Rows in slave-facet iteration order (deterministic; dedup by node).
void emit_weight_rows(const std::vector<TieFacet>& slave_facets,
                      const std::vector<std::array<int, 8>>& slave_nodes,
                      bool equal_weight, double mass_eps, Accumulator& acc,
                      TieWeights& result) {
    auto& n1 = acc.n1;
    auto& n2 = acc.n2;
    auto& n_offset = acc.n_offset;
    auto& n_gap_samples = acc.n_gap_samples;
    auto& sampling_area = acc.sampling_area;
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
                // Native normalization (s42/S64_1 evidence): geometric node
                // areas accumulated from the sample weights. The clipped n1
                // diagonal is not a substitute: a facet whose clipped overlap
                // is nonzero but whose samples all miss the master (or whose
                // sampled mass is rank deficient) has no usable sampled
                // coupling, so the node is untied instead of receiving a
                // master-less row.
                auto ia = sampling_area.find(s);
                if (ia == sampling_area.end()) {
                    result.untied.push_back(s);
                    continue;
                }
                diag = ia->second;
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
            // Sampled coverage exists but every coupling entry is below the
            // relative threshold: the row would constrain nothing and be
            // dropped silently downstream. Report the node untied instead.
            if (equal_weight && row.masters.empty() &&
                row.offset_masters.empty()) {
                result.untied.push_back(s);
                continue;
            }
            result.rows.push_back(std::move(row));
        }
    }
    // A sampled interface without any covered slave node would silently tie
    // nothing; partial coverage is supported (S64_1), empty coverage is not.
    if (equal_weight && result.rows.empty()) {
        result.error = "equal_weight tie has no covered slave nodes";
        return;
    }
}

}  // namespace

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
    bool equal_weight,
    double node_tolerance) {
    TieWeights result;
    if (slave_facets.size() != slave_nodes.size() ||
        master_facets.size() != master_nodes.size()) {
        return result;  // caller error: facet/node arrays mismatched
    }

    Accumulator acc;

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

    auto finish_with_error = [&result, &acc]() {
        result.degenerate_facets = std::move(acc.degenerate_facets);
        result.error = std::move(acc.error);
        return result;
    };

    for (size_t k = 0; k < slave_facets.size(); ++k) {
        const TieFacet& fk_t = slave_facets[k];
        const BBox bk = tie_facet_bbox(fk_t);

        if (fk_t.nnodes > 4) {
            if (!assemble_quadratic_slave_facet(
                    fk_t, bk, slave_nodes, master_facets, master_nodes,
                    master_bbox, master_plane_normal, k, mass_eps,
                    equal_weight, acc)) {
                return finish_with_error();
            }
            continue;
        }

        const Facet fk = to_linear_facet(fk_t);
        Eigen::Matrix4d a;
        if (!build_dual_basis(fk, a)) {
            acc.degenerate_facets.push_back(k);
            continue;
        }
        double covered_area = 0.0;
        bool all_linear_masters = true;
        if (!assemble_linear_overlap_facet(
                fk, a, bk, k, master_facets, master_nodes, slave_nodes,
                master_bbox, master_plane_normal, n_gauss, equal_weight,
                covered_area, all_linear_masters, acc)) {
            return finish_with_error();
        }
        if (equal_weight &&
            !assemble_linear_equal_weight_facet(
                fk, a, bk, k, slave_nodes, master_facets, master_nodes,
                master_bbox, master_plane_normal, covered_area,
                all_linear_masters, node_tolerance, acc)) {
            return finish_with_error();
        }
    }

    emit_weight_rows(slave_facets, slave_nodes, equal_weight, mass_eps, acc,
                     result);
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
    bool equal_weight,
    double node_tolerance) {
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
                                screen_tolerance, equal_weight,
                                node_tolerance);
}

}  // namespace tiemortar
