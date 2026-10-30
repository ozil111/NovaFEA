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
    bool triangle28,
    bool quad49) {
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
            if (triangle28) {
                mortar::Vec3 xs, ns, xm, nm;
                if (fk.nnodes != 3 || master_facets[l].nnodes != 3 ||
                    !mortar::facet_plane(fk, xs, ns) ||
                    !mortar::facet_plane(master_facets[l], xm, nm) ||
                    std::abs(ns.dot(nm)) < 1.0 - 1e-10) {
                    result.error = "triangle28 requires parallel planar triangular facets";
                    return result;
                }
            }
            if (quad49) {
                mortar::Vec3 xs, ns, xm, nm;
                if (fk.nnodes != 4 || master_facets[l].nnodes != 4 ||
                    !mortar::facet_plane(fk, xs, ns) ||
                    !mortar::facet_plane(master_facets[l], xm, nm) ||
                    std::abs(ns.dot(nm)) < 1.0 - 1e-10) {
                    result.error = "quad49 requires parallel planar quadrilateral facets";
                    return result;
                }
                // The sample containment below is a closed-form solve on
                // parallelogram master facets, so non-parallelogram quads are
                // rejected here (the rule is only validated on regular
                // rectangular interfaces).
                const Facet& m = master_facets[l];
                const mortar::Vec3 md1 = m.x[2] - m.x[0];
                const mortar::Vec3 md2 = m.x[3] - m.x[1];
                if (((m.x[0] + m.x[2]) - (m.x[1] + m.x[3])).norm() >
                    1e-9 * (md1.norm() + md2.norm())) {
                    result.error = "quad49 requires parallelogram facets";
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
                if (triangle28 || quad49) continue;  // exact n2 replaced by sampling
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
        if (triangle28) {
            if (fk.nnodes != 3) {
                result.error = "triangle28 requires triangular facets";
                return result;
            }
            const mortar::Vec3 cross = (fk.x[1] - fk.x[0]).cross(fk.x[2] - fk.x[0]);
            const double area = 0.5 * cross.norm();
            if (std::abs(covered_area - area) > 1e-7 * area) {
                result.error = "triangle28 requires complete, non-overlapping slave coverage";
                return result;
            }
            const mortar::Vec3 normal = cross.normalized();
            const double alpha = std::sqrt(2.0 / 3.0);
            for (int j = 0; j <= 6; ++j) {
                for (int i = 0; i <= 6 - j; ++i) {
                    const double n[3] = {(1.0-alpha)/3.0 + alpha*(6-i-j)/6.0,
                                         (1.0-alpha)/3.0 + alpha*i/6.0,
                                         (1.0-alpha)/3.0 + alpha*j/6.0};
                    const mortar::Vec3 x = n[0]*fk.x[0] + n[1]*fk.x[1] + n[2]*fk.x[2];
                    bool found = false;
                    for (size_t l = 0; l < master_facets.size(); ++l) {
                        const Facet& m = master_facets[l];
                        if (m.nnodes != 3 || !bbox_overlap(bk, master_bbox[l])) continue;
                        // Orthogonal projection onto the slave plane.
                        const mortar::Vec3 a0 = m.x[0] - normal*normal.dot(m.x[0]-fk.x[0]);
                        const mortar::Vec3 a1 = m.x[1] - normal*normal.dot(m.x[1]-fk.x[0]);
                        const mortar::Vec3 a2 = m.x[2] - normal*normal.dot(m.x[2]-fk.x[0]);
                        const mortar::Vec3 e0 = a1-a0, e1 = a2-a0, dx = x-a0;
                        const double d00=e0.dot(e0), d01=e0.dot(e1), d11=e1.dot(e1);
                        const double det=d00*d11-d01*d01;
                        if (det <= 1e-24*d00*d11) continue;
                        const double u=(d11*dx.dot(e0)-d01*dx.dot(e1))/det;
                        const double v=(d00*dx.dot(e1)-d01*dx.dot(e0))/det;
                        const double nm[3]={1.0-u-v,u,v};
                        if (nm[0] < -1e-10 || nm[1] < -1e-10 || nm[2] < -1e-10) continue;
                        for (int A=0; A<3; ++A) {
                            for (int B=0; B<3; ++B) {
                                n2[slave_nodes[k][A]][master_nodes[l][B]] +=
                                    (area/28.0)*(4.0*n[A]-1.0)*nm[B];
                            }
                        }
                        found = true;
                        break;  // a shared edge must not be counted twice
                    }
                    if (!found) {
                        result.error = "triangle28 sample has no master facet";
                        return result;
                    }
                }
            }
        }
        if (quad49) {
            if (fk.nnodes != 4) {
                result.error = "quad49 requires quadrilateral facets";
                return result;
            }
            // Area of a planar quad from the diagonal cross product.
            const mortar::Vec3 sd1 = fk.x[2] - fk.x[0];
            const mortar::Vec3 sd2 = fk.x[3] - fk.x[1];
            const double area = 0.5 * sd1.cross(sd2).norm();
            if (area <= 0.0) {
                result.error = "quad49 requires quadrilateral facets";
                return result;
            }
            if (((fk.x[0] + fk.x[2]) - (fk.x[1] + fk.x[3])).norm() >
                1e-9 * (sd1.norm() + sd2.norm())) {
                result.error = "quad49 requires parallelogram facets";
                return result;
            }
            if (std::abs(covered_area - area) > 1e-7 * area) {
                result.error = "quad49 requires complete, non-overlapping slave coverage";
                return result;
            }
            mortar::Vec3 xs, ns;
            if (!mortar::facet_plane(fk, xs, ns)) {
                result.error = "quad49 requires planar quadrilateral facets";
                return result;
            }
            // 7x7 equal-weight samples: per direction
            //   sqrt(3)/2 * {-1, -2/3, -1/3, 0, 1/3, 2/3, 1}, weight A/49.
            const double s = std::sqrt(3.0) / 2.0;
            const double t[7] = {-1.0, -2.0 / 3.0, -1.0 / 3.0,
                                 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0};
            for (int j = 0; j < 7; ++j) {
                for (int i = 0; i < 7; ++i) {
                    const mortar::Vec2 xi(s * t[i], s * t[j]);
                    double Ns[4];
                    mortar::facet_shape(fk, xi, Ns);
                    mortar::Vec3 x = mortar::Vec3::Zero();
                    for (int A = 0; A < 4; ++A) {
                        x += Ns[A] * fk.x[static_cast<size_t>(A)];
                    }
                    bool found = false;
                    for (size_t l = 0; l < master_facets.size(); ++l) {
                        const Facet& m = master_facets[l];
                        if (m.nnodes != 4 || !bbox_overlap(bk, master_bbox[l])) continue;
                        // Orthogonal projection onto the slave plane.
                        mortar::Vec3 pa[4];
                        for (int I = 0; I < 4; ++I) {
                            pa[I] = m.x[static_cast<size_t>(I)] -
                                    ns * ns.dot(m.x[static_cast<size_t>(I)] - xs);
                        }
                        const mortar::Vec3 md1 = pa[2] - pa[0];
                        const mortar::Vec3 md2 = pa[3] - pa[1];
                        if (((pa[0] + pa[2]) - (pa[1] + pa[3])).norm() >
                            1e-9 * (md1.norm() + md2.norm())) {
                            continue;  // closed-form containment needs a parallelogram
                        }
                        // Closed-form parallelogram inverse map.
                        const mortar::Vec3 c = 0.25 * (pa[0] + pa[1] + pa[2] + pa[3]);
                        const mortar::Vec3 eu = 0.25 * (pa[1] - pa[0] + pa[2] - pa[3]);
                        const mortar::Vec3 ev = 0.25 * (pa[3] - pa[0] + pa[2] - pa[1]);
                        const mortar::Vec3 dx = x - c;
                        const double d00 = eu.dot(eu), d01 = eu.dot(ev), d11 = ev.dot(ev);
                        const double det = d00 * d11 - d01 * d01;
                        if (det <= 1e-24 * d00 * d11) continue;
                        const double u = (d11 * dx.dot(eu) - d01 * dx.dot(ev)) / det;
                        const double v = (d00 * dx.dot(ev) - d01 * dx.dot(eu)) / det;
                        if (std::abs(u) > 1.0 + 1e-10 || std::abs(v) > 1.0 + 1e-10) continue;
                        double Nm[4];
                        mortar::facet_shape(m, mortar::Vec2(u, v), Nm);
                        for (int A = 0; A < 4; ++A) {
                            double nhat = 0.0;
                            for (int C = 0; C < 4; ++C) {
                                nhat += a(A, C) * Ns[C];
                            }
                            for (int B = 0; B < 4; ++B) {
                                n2[slave_nodes[k][static_cast<size_t>(A)]]
                                  [master_nodes[l][static_cast<size_t>(B)]] +=
                                    (area / 49.0) * nhat * Nm[B];
                            }
                        }
                        found = true;
                        break;  // a shared edge must not be counted twice
                    }
                    if (!found) {
                        result.error = "quad49 sample has no master facet";
                        return result;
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
            const double diag =
                (it1 != n1.end() && it1->second.count(s)) ? it1->second[s] : 0.0;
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

    std::vector<char> is_prescribed(static_cast<size_t>(ndof), 0);
    Eigen::VectorXd u0 = Eigen::VectorXd::Zero(ndof);
    for (size_t i = 0; i < prescribed_dofs.size(); ++i) {
        const int d = prescribed_dofs[i];
        if (d < 0 || d >= ndof) {
            return false;
        }
        is_prescribed[static_cast<size_t>(d)] = 1;
        u0[d] = prescribed_values[i];
    }

    // Slave bookkeeping. SPC wins: rows on prescribed slave dofs are dropped.
    std::unordered_map<int, const TieRow*> slave_row;
    for (const TieRow& r : rows) {
        if (r.slave < 0 || r.slave >= ndof) {
            return false;
        }
        if (is_prescribed[static_cast<size_t>(r.slave)]) {
            continue;  // SPC priority
        }
        if (!slave_row.emplace(r.slave, &r).second) {
            return false;  // duplicate slave dof
        }
    }
    // Chained ties are unsupported (a master dof must not be a slave dof).
    for (const auto& [s, r] : slave_row) {
        for (const auto& [m, w] : r->masters) {
            if (m < 0 || m >= ndof) {
                return false;
            }
            if (slave_row.count(m) != 0) {
                return false;  // chained tie
            }
        }
    }

    // u0 on kept slave dofs: prescribed-master contributions (Eq. 22 at the
    // reference/prescribed values).
    for (const auto& [s, r] : slave_row) {
        double acc = 0.0;
        for (const auto& [m, w] : r->masters) {
            if (is_prescribed[static_cast<size_t>(m)]) {
                acc += w * u0[m];
            }
        }
        u0[s] = acc;
    }

    // Retained dofs (columns of T): non-prescribed, non-slave.
    std::vector<int> dof_to_q(static_cast<size_t>(ndof), -1);
    std::vector<int> q_to_dof;
    q_to_dof.reserve(static_cast<size_t>(ndof));
    for (int d = 0; d < ndof; ++d) {
        const bool slave = slave_row.count(d) != 0;
        if (!is_prescribed[static_cast<size_t>(d)] && !slave) {
            dof_to_q[static_cast<size_t>(d)] = static_cast<int>(q_to_dof.size());
            q_to_dof.push_back(d);
        }
    }
    const int nfree = static_cast<int>(q_to_dof.size());

    // T columns of dof a (nonempty only for retained targets):
    //   non-slave dof a -> {(a, 1)} when retained, {} when prescribed
    //   slave dof s     -> {(m, w)} for each retained master m
    auto t_columns = [&](int a) -> std::vector<std::pair<int, double>> {
        std::vector<std::pair<int, double>> cols;
        auto it = slave_row.find(a);
        if (it != slave_row.end()) {
            for (const auto& [m, w] : it->second->masters) {
                const int qm = dof_to_q[static_cast<size_t>(m)];
                if (qm >= 0) {
                    cols.emplace_back(qm, w);
                }
            }
        } else if (!is_prescribed[static_cast<size_t>(a)]) {
            cols.emplace_back(dof_to_q[static_cast<size_t>(a)], 1.0);
        }
        return cols;
    };

    // rhs = T^T (F - K u0)
    const Eigen::VectorXd resid = F - K * u0;
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nfree);
    for (int a = 0; a < ndof; ++a) {
        for (const auto& [qi, w] : t_columns(a)) {
            rhs[qi] += w * resid[a];
        }
    }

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
    Eigen::SparseMatrix<double> Kt(nfree, nfree);
    Kt.setFromTriplets(triplets.begin(), triplets.end());

    // Solve (LDLT with SparseLU fallback, same policy as linearstatic_runner).
    Eigen::VectorXd q = Eigen::VectorXd::Zero(nfree);
    bool solved = false;
    if (nfree > 0) {
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
        ldlt.compute(Kt);
        if (ldlt.info() == Eigen::Success) {
            q = ldlt.solve(rhs);
            solved = (ldlt.info() == Eigen::Success);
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
    u_out = u0;
    for (int d = 0; d < ndof; ++d) {
        const int qd = dof_to_q[static_cast<size_t>(d)];
        if (qd >= 0) {
            u_out[d] += q[qd];
        }
    }
    for (const auto& [s, r] : slave_row) {
        double acc = 0.0;
        for (const auto& [m, w] : r->masters) {
            const int qm = dof_to_q[static_cast<size_t>(m)];
            if (qm >= 0) {
                acc += w * q[qm];
            }
        }
        u_out[s] += acc;
    }
    return true;
}

}  // namespace tiemortar
