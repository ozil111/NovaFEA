// system/contact/tie/TieDualBasis.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Dual basis of the tie kernel (Puso 2004, Eqs. 18-20): analytic/2x2-Gauss for
// linear facets, discrete rule-based for T6/Q8. Moved verbatim out of
// contact/TieMortar.cpp.

#include <algorithm>
#include <cmath>

#include "contact/TieMortar.h"
#include "contact/tie/TieDetail.h"

namespace tiemortar {

using detail::kMassEps;
using detail::to_linear_facet;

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

}  // namespace tiemortar
