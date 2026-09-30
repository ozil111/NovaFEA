// system/contact/MortarAssembly.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Mortar contact assembly core — implementation (Puso & Laursen 2003).

#include "contact/MortarAssembly.h"

#include <algorithm>
#include <cmath>

namespace mortar_asm {

namespace {

// Build a mortar facet from a connectivity row and a coordinate list.
mortar::Facet make_facet(const std::array<int, 4>& conn, int nnodes,
                         const std::vector<Vec3>& x) {
    mortar::Facet f;
    f.nnodes = nnodes;
    for (int i = 0; i < nnodes; ++i) {
        f.x[static_cast<size_t>(i)] = x[static_cast<size_t>(conn[static_cast<size_t>(i)])];
    }
    return f;
}

}  // namespace

// ---------------------------------------------------------------------------
// Pair evaluation
// ---------------------------------------------------------------------------

bool evaluate_pairs(const Problem& p,
                    const std::vector<Vec3>& x1,
                    const std::vector<Vec3>& x2,
                    std::vector<PairEval>& out) {
    out.clear();
    for (size_t k = 0; k < p.slave_conn.size(); ++k) {
        const mortar::Facet fk = make_facet(p.slave_conn[k], p.slave_nnodes[k], x1);
        for (size_t l = 0; l < p.master_conn.size(); ++l) {
            const mortar::Facet fl =
                make_facet(p.master_conn[l], p.master_nnodes[l], x2);
            mortar::PairWeights w;
            PairEval ev;
            ev.k = static_cast<int>(k);
            ev.l = static_cast<int>(l);
            for (int i = 0; i < p.slave_nnodes[k]; ++i) {
                ev.k_nodes[static_cast<size_t>(i)] = p.slave_conn[k][static_cast<size_t>(i)];
            }
            for (int i = 0; i < p.master_nnodes[l]; ++i) {
                ev.l_nodes[static_cast<size_t>(i)] = p.master_conn[l][static_cast<size_t>(i)];
            }
            if (mortar::integrate_segment_pair(fk, fl, p.n_gauss, w, &ev.tan)) {
                std::copy(&w.n1[0][0], &w.n1[0][0] + 16, &ev.n1[0][0]);
                std::copy(&w.n2[0][0], &w.n2[0][0] + 16, &ev.n2[0][0]);
                out.push_back(std::move(ev));
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Averaged normal + exact jacobian (Appendix A)
// ---------------------------------------------------------------------------

namespace {

Eigen::Matrix3d skew3(const Vec3& d) {
    Eigen::Matrix3d S;
    S << 0.0, -d.z(), d.y(),
        d.z(), 0.0, -d.x(),
        -d.y(), d.x(), 0.0;
    return S;  // skew(d) * u = d x u
}

}  // namespace

Vec3 averaged_normal(const Problem& p,
                     const std::vector<Vec3>& x1, int a,
                     std::vector<std::pair<int, Eigen::Matrix3d>>* jac) {
    if (jac != nullptr) {
        jac->clear();
    }
    if (a < 0 || a >= static_cast<int>(p.corners.size()) ||
        a >= static_cast<int>(p.ref_sum_norm.size())) {
        return Vec3::Zero();
    }
    const double denom = p.ref_sum_norm[static_cast<size_t>(a)];
    if (denom <= 0.0) {
        return Vec3::Zero();
    }
    const Vec3 xa = x1[static_cast<size_t>(a)];
    Vec3 sum_cur = Vec3::Zero();
    for (const Corner& c : p.corners[static_cast<size_t>(a)]) {
        if (c.ref_cross_norm <= 0.0) {
            return Vec3::Zero();  // degenerate reference corner
        }
        // Corner cross product along the facet's CCW boundary (Appendix A,
        // Fig. 1): first edge points INTO A, second points away from A:
        //   n_j = (x_A - x_prev) x (x_next - x_A)   (outward for CCW facets)
        const Vec3 u = xa - x1[static_cast<size_t>(c.prev)];
        const Vec3 w = x1[static_cast<size_t>(c.next)] - xa;
        sum_cur += u.cross(w) / c.ref_cross_norm;
    }
    const Vec3 v = sum_cur / denom;
    if (jac != nullptr) {
        // Exact jacobian of the affine map n_j = u x w (u = xa - xp, w = xn - xa):
        //   d(u x w)/dx_a    = dx x (u + w) -> -skew(u + w) = skew(xp - xn)
        //   d(u x w)/dx_prev = (-dx) x w    ->  skew(w)   = skew(xn - xa)
        //   d(u x w)/dx_next = u x dx       ->  skew(u)   = skew(xa - xp)
        // each scaled by 1 / (ref_cross_norm * ref_sum_norm).
        for (const Corner& c : p.corners[static_cast<size_t>(a)]) {
            const Vec3 u = xa - x1[static_cast<size_t>(c.prev)];
            const Vec3 w = x1[static_cast<size_t>(c.next)] - xa;
            const double s = 1.0 / (c.ref_cross_norm * denom);
            jac->emplace_back(a, skew3(x1[static_cast<size_t>(c.prev)] -
                                       x1[static_cast<size_t>(c.next)]) * s);
            jac->emplace_back(c.prev, skew3(w) * s);
            jac->emplace_back(c.next, skew3(u) * s);
        }
    }
    return v;
}

// ---------------------------------------------------------------------------
// Full evaluation
// ---------------------------------------------------------------------------

bool evaluate(const Problem& p,
              const std::vector<Vec3>& x1, const std::vector<Vec3>& x2,
              const std::vector<double>& lambda, Evaluated& out) {
    out = Evaluated{};
    if (!evaluate_pairs(p, x1, x2, out.pairs)) {
        return false;
    }
    const int ns = p.n_slave;
    out.g_vec.assign(static_cast<size_t>(ns), Vec3::Zero());
    out.v.assign(static_cast<size_t>(ns), Vec3::Zero());
    out.tributary.assign(static_cast<size_t>(ns), 0.0);
    out.state.assign(static_cast<size_t>(ns), NodeState{});
    out.node_pairs.assign(static_cast<size_t>(ns), {});

    auto lam_of = [&](int a) -> double {
        return (a < static_cast<int>(lambda.size())) ? lambda[static_cast<size_t>(a)]
                                                     : 0.0;
    };

    for (size_t pi = 0; pi < out.pairs.size(); ++pi) {
        const PairEval& ev = out.pairs[pi];
        for (int a = 0; a < p.slave_nnodes[static_cast<size_t>(ev.k)]; ++a) {
            const int node = ev.k_nodes[static_cast<size_t>(a)];
            Vec3 g = Vec3::Zero();
            double trib = 0.0;
            for (int b = 0; b < p.slave_nnodes[static_cast<size_t>(ev.k)]; ++b) {
                g += ev.n1[a][b] * x1[static_cast<size_t>(ev.k_nodes[static_cast<size_t>(b)])];
                trib += ev.n1[a][b];
            }
            for (int c = 0; c < p.master_nnodes[static_cast<size_t>(ev.l)]; ++c) {
                g -= ev.n2[a][c] * x2[static_cast<size_t>(ev.l_nodes[static_cast<size_t>(c)])];
            }
            out.g_vec[static_cast<size_t>(node)] += g;
            out.tributary[static_cast<size_t>(node)] += trib;
            out.node_pairs[static_cast<size_t>(node)].emplace_back(
                static_cast<int>(pi), a);
        }
    }

    for (int a = 0; a < ns; ++a) {
        const Vec3 v = averaged_normal(p, x1, a, nullptr);
        out.v[static_cast<size_t>(a)] = v;
        const double vnorm = v.norm();
        NodeState& s = out.state[static_cast<size_t>(a)];
        if (vnorm < 1e-300) {
            s.active = false;
            continue;
        }
        const Vec3 vhat = v / vnorm;
        s.gap = out.g_vec[static_cast<size_t>(a)].dot(vhat);
        s.p = std::max(0.0, lam_of(a) + p.kappa * (-s.gap));
        s.tributary = out.tributary[static_cast<size_t>(a)];
        // Activation band (mirrors the N2S activation band): within the band
        // the node carries the residual force but the tangent uses the PSD
        // rank-1 pressure block only (the exact tangent's Delta-v_hat and
        // weight-variation terms are indefinite at the kink and would destroy
        // the Newton step of an exactly-touching mesh).
        const double pen_equiv =
            (s.tributary > 0.0) ? -s.gap / s.tributary : 0.0;
        s.touching = std::abs(pen_equiv) <= p.gap_tol;
        s.active = s.p > 0.0;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Residual (Eq. 12)
// ---------------------------------------------------------------------------

bool residual(const Problem& p,
              const std::vector<Vec3>& x1, const std::vector<Vec3>& x2,
              const std::vector<double>& lambda,
              std::vector<Vec3>& f1, std::vector<Vec3>& f2,
              std::vector<NodeState>* states) {
    f1.assign(static_cast<size_t>(p.n_slave), Vec3::Zero());
    f2.assign(static_cast<size_t>(p.n_master), Vec3::Zero());
    if (states != nullptr) {
        states->clear();
    }
    Evaluated ev;
    if (!evaluate(p, x1, x2, lambda, ev)) {
        return false;
    }
    if (states != nullptr) {
        *states = ev.state;
    }
    for (int a = 0; a < p.n_slave; ++a) {
        const NodeState& s = ev.state[static_cast<size_t>(a)];
        if (!s.active) {
            continue;
        }
        const double vnorm = ev.v[static_cast<size_t>(a)].norm();
        const Vec3 vhat = ev.v[static_cast<size_t>(a)] / vnorm;
        const Vec3 fv = s.p * vhat;
        for (const auto& [pi, la] : ev.node_pairs[static_cast<size_t>(a)]) {
            const PairEval& pe = ev.pairs[static_cast<size_t>(pi)];
            for (int b = 0; b < p.slave_nnodes[static_cast<size_t>(pe.k)]; ++b) {
                f1[static_cast<size_t>(pe.k_nodes[static_cast<size_t>(b)])] +=
                    fv * pe.n1[la][b];
            }
            for (int c = 0; c < p.master_nnodes[static_cast<size_t>(pe.l)]; ++c) {
                f2[static_cast<size_t>(pe.l_nodes[static_cast<size_t>(c)])] -=
                    fv * pe.n2[la][c];
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Exact tangent (Eq. 25 linearization)
// ---------------------------------------------------------------------------

void tangent(const Problem& p,
             const std::vector<Vec3>& x1, const std::vector<Vec3>& x2,
             const std::vector<double>& lambda, const Evaluated& ev,
             const std::function<void(int, int, const Eigen::Matrix3d&)>& emit) {
    const int ns = p.n_slave;
    for (int a = 0; a < ns; ++a) {
        const NodeState& s = ev.state[static_cast<size_t>(a)];
        if (!s.active) {
            continue;
        }
        // TEMPORARY switch: NOVA_MORTAR_PSD_ONLY=1 emits the PSD pressure
        // block for all active nodes (diagnostic for Newton bring-up).
        static const bool psd_only =
            []() {
                const char* e = std::getenv("NOVA_MORTAR_PSD_ONLY");
                return e != nullptr && std::string(e) == "1";
            }();
        const bool full = s.active && !s.touching && !psd_only;
        const Vec3& v = ev.v[static_cast<size_t>(a)];
        const double vnorm = v.norm();
        const Vec3 vhat = v / vnorm;
        const Eigen::Matrix3d Pv =
            (Eigen::Matrix3d::Identity() - vhat * vhat.transpose()) / vnorm;
        const Vec3& g = ev.g_vec[static_cast<size_t>(a)];

        // Node-level averaged-normal jacobian (dv_A/dx_m, Appendix A).
        std::vector<std::pair<int, Eigen::Matrix3d>> jac;
        averaged_normal(p, x1, a, &jac);

        // ---- Total gap-derivative map over the union of a's pairs ---------
        // dp_A = -kappa (dg_A . v_hat_A + g_A . dv_hat_A) with
        // dg_A = SUM over ALL pairs of a of Gmap^pair . dPhi^pair. The
        // pressure term therefore couples every pair's columns with every
        // other pair's row weight (cross terms for shared nodes).
        std::vector<std::pair<int, Eigen::Matrix3d>> gtot;  // (node, 3x3)
        auto add_g = [&gtot](int node, const Eigen::Matrix3d& b) {
            for (auto& item : gtot) {
                if (item.first == node) {
                    item.second += b;
                    return;
                }
            }
            gtot.emplace_back(node, b);
        };
        for (const auto& [pi, la] : ev.node_pairs[static_cast<size_t>(a)]) {
            const PairEval& pe = ev.pairs[static_cast<size_t>(pi)];
            for (int q = 0; q < 4; ++q) {
                add_g(pe.k_nodes[static_cast<size_t>(q)],
                      pe.tan.Gmap[la].block<3, 3>(0, 3 * q));
            }
            for (int q = 0; q < 4; ++q) {
                add_g(ns + pe.l_nodes[static_cast<size_t>(q)],
                      pe.tan.Gmap[la].block<3, 3>(0, 12 + 3 * q));
            }
        }

        // ---- Emission ------------------------------------------------------
        for (const auto& [pi, la] : ev.node_pairs[static_cast<size_t>(a)]) {
            const PairEval& pe = ev.pairs[static_cast<size_t>(pi)];

            // Touching band (|pen| <= gap_tol, p = 0): emit the one-sided
            // PSD rank-1 pressure block kappa n1_AB n1_AC v v^T (the mortar
            // analog of the N2S tangent-on-at-gap-zero rule). The exact
            // tangent's Delta-v_hat terms are indefinite at the kink and
            // would destroy the Newton step.
            if (!full) {
                for (int b = 0; b < p.slave_nnodes[static_cast<size_t>(pe.k)]; ++b) {
                    for (int c = 0; c < p.slave_nnodes[static_cast<size_t>(pe.k)]; ++c) {
                        const Eigen::Matrix3d blk =
                            p.kappa * pe.n1[la][b] * pe.n1[la][c] *
                            (vhat * vhat.transpose());
                        emit(pe.k_nodes[static_cast<size_t>(b)],
                             pe.k_nodes[static_cast<size_t>(c)], blk);
                    }
                    for (int c = 0; c < p.master_nnodes[static_cast<size_t>(pe.l)]; ++c) {
                        const Eigen::Matrix3d blk =
                            p.kappa * pe.n2[la][c] * pe.n1[la][b] *
                            (vhat * vhat.transpose());
                        emit(ns + pe.l_nodes[static_cast<size_t>(c)],
                             pe.k_nodes[static_cast<size_t>(b)], blk);
                    }
                }
                continue;
            }

            // Slave rows.
            // Product rule (Eq. 25): d f_B = d(p v_hat) n_AB + p v_hat dN_AB.
            // The d(p v_hat) parts carry the row weight; the dN part does not.
            for (int b = 0; b < p.slave_nnodes[static_cast<size_t>(pe.k)]; ++b) {
                const int row = pe.k_nodes[static_cast<size_t>(b)];
                // Pressure term over the UNION columns (total dg).
                for (const auto& [node, gblk] : gtot) {
                    const Eigen::Matrix3d blk =
                        pe.n1[la][b] *
                        (-p.kappa * vhat * (vhat.transpose() * gblk));
                    emit(row, node, blk);
                }
                // Weight-variation term over this pair's FULL 24 columns
                // (n1_AB depends on both facets' geometry).
                for (int q = 0; q < 8; ++q) {
                    const int col =
                        (q < 4) ? pe.k_nodes[static_cast<size_t>(q)]
                                : ns + pe.l_nodes[static_cast<size_t>(q - 4)];
                    const Eigen::Matrix3d blk =
                        s.p * vhat *
                        pe.tan.P1[la][b].segment<3>(3 * q).transpose();
                    emit(row, col, blk);
                }
                // Node-level v-path blocks (weight factor applies).
                for (const auto& [m, jv] : jac) {
                    const Eigen::Matrix3d dvhat = Pv * jv;
                    const Eigen::Matrix3d block =
                        -p.kappa * vhat * (g.transpose() * dvhat) +
                        s.p * dvhat;
                    emit(row, m, pe.n1[la][b] * block);
                }
            }
            // Master rows (negative weights and sign).
            for (int c = 0; c < p.master_nnodes[static_cast<size_t>(pe.l)]; ++c) {
                const int row = ns + pe.l_nodes[static_cast<size_t>(c)];
                for (const auto& [node, gblk] : gtot) {
                    const Eigen::Matrix3d blk =
                        pe.n2[la][c] *
                        (p.kappa * vhat * (vhat.transpose() * gblk));
                    emit(row, node, blk);
                }
                for (int q = 0; q < 8; ++q) {
                    const int col =
                        (q < 4) ? pe.k_nodes[static_cast<size_t>(q)]
                                : ns + pe.l_nodes[static_cast<size_t>(q - 4)];
                    const Eigen::Matrix3d blk =
                        s.p * vhat *
                        pe.tan.P2[la][c].segment<3>(3 * q).transpose();
                    emit(row, col, -blk);
                }
                for (const auto& [m, jv] : jac) {
                    const Eigen::Matrix3d dvhat = Pv * jv;
                    const Eigen::Matrix3d block =
                        -p.kappa * vhat * (g.transpose() * dvhat) +
                        s.p * dvhat;
                    emit(row, m, -pe.n2[la][c] * block);
                }
            }
        }
    }
}

}  // namespace mortar_asm
