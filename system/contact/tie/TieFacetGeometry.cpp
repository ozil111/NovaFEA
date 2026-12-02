// system/contact/tie/TieFacetGeometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Tie facet geometry (T3/Q4/T6/Q8): shape functions, facet plane, surface
// Jacobian and the identified quadratic sample rules. Moved verbatim out of
// contact/TieMortar.cpp.

#include <cmath>

#include "contact/TieMortar.h"
#include "contact/tie/TieDetail.h"

namespace tiemortar {

using detail::kT6RuleA;
using detail::kT6RuleH;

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

}  // namespace tiemortar
