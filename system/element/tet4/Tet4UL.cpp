// system/element/tet4/Tet4UL.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 *
 * Tet4 (C3D4) updated-Lagrange operator:
 *   - f_A = v_end sigma grad_current(N_A), v_end = |det T_end| / 6
 *   - tangent: central difference of the 12 internal-force columns + symmetrization
 *   - step from the accepted configuration scale, with a large-coordinate floor
 *   - trial state: current Cauchy stress, spatial log strain (engineering
 *     shear), current volume
 */
#include "Tet4UL.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tet4_ul {
namespace {

using Eigen::Matrix3d;

}  // namespace

void compute_internal_force(const tet4_lg::CurrentConfiguration& current,
                            const Eigen::Matrix3d& sigma, double f_int[12]) {
    tet4_lg::contract_internal_force(current.grad, current.volume, sigma, f_int);
}

tet4_lg::Tet4LGElementResult compute_tet4_ul_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const CauchyStressUpdate& update,
    bool need_tangent) {
    tet4_lg::Tet4LGElementResult result;

    tet4_lg::ReferenceConfiguration reference;
    if (!tet4_lg::build_reference_configuration(
            coords0, &reference, &result.evaluation_failure)) {
        return result;
    }

    Matrix3d sigma = Matrix3d::Zero();
    tet4_lg::CurrentConfiguration current;
    if (!update.evaluate(u_trial, /*check_geometry=*/true, &sigma, &current,
                         &result.evaluation_failure)) {
        return result;
    }
    compute_internal_force(current, sigma, result.f_int);

    if (need_tangent) {
        // FD step from the accepted configuration scale:
        //   h = 1e-5 * l_max (x_n = coords0 + u_n);
        // h_floor = 1e4 * eps * x_mag only acts for large coordinates where
        // x +/- h rounds away the perturbation.
        double x_n_cur[12];
        double l_max2 = 0.0, x_mag = 0.0;
        for (int i = 0; i < 12; ++i) {
            x_n_cur[i] = coords0[i] + u_n[i];
            x_mag = std::max(x_mag, std::abs(x_n_cur[i]));
        }
        static constexpr int kEdges[6][2] = {
            {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
        for (const auto& edge : kEdges) {
            double l2 = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double dd =
                    x_n_cur[3 * edge[0] + d] - x_n_cur[3 * edge[1] + d];
                l2 += dd * dd;
            }
            l_max2 = std::max(l_max2, l2);
        }
        const double l_max = std::sqrt(l_max2);
        const double h_floor =
            1.0e4 * std::numeric_limits<double>::epsilon() * x_mag;
        const double h_step = std::max(1.0e-5 * l_max, h_floor);
        if (!std::isfinite(l_max) || !(h_step > 0.0) || !std::isfinite(h_step)) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint,
                "Tet4 tangent perturbation scale is invalid");
            return result;
        }
        double ke[12][12] = {};
        const auto tangent = tet4_lg::central_difference_tangent(
            u_trial, h_step, /*max_attempts=*/1, /*symmetrize=*/true,
            [&](const double* u, double f[12]) {
                Matrix3d sigma_probe = Matrix3d::Zero();
                tet4_lg::CurrentConfiguration cur_probe;
                element::ElementFailure probe_failure;
                if (!update.evaluate(u, /*check_geometry=*/false, &sigma_probe,
                                     &cur_probe, &probe_failure)) {
                    return false;
                }
                compute_internal_force(cur_probe, sigma_probe, f);
                return true;
            },
            ke);
        if (!tangent.ok) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint,
                "Tet4 tangent FD perturbation configuration is degenerate");
            return result;
        }
        // Row-major copy (assembly reads ke[i*12+j]).
        for (int r = 0; r < 12; ++r) {
            for (int c = 0; c < 12; ++c) {
                result.ke[r * 12 + c] = ke[r][c];
            }
        }
        result.tangent_valid = true;
    }

    // Trial output: spatial log strain of F = I + sum_a u_a (x) G_a.
    Matrix3d F = Matrix3d::Identity();
    for (int i = 0; i < 4; ++i) {
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                F(a, b) += u_trial[3 * i + a] * reference.grad[i][b];
            }
        }
    }
    Eigen::SelfAdjointEigenSolver<Matrix3d> es(F * F.transpose());
    Matrix3d le = Matrix3d::Zero();
    if (es.info() == Eigen::Success) {
        Matrix3d le_diag = Matrix3d::Zero();
        for (int i = 0; i < 3; ++i) {
            const double c = es.eigenvalues()(i);
            le_diag(i, i) = (c > 1.0e-300) ? 0.5 * std::log(c) : -345.0;
        }
        le = es.eigenvectors() * le_diag * es.eigenvectors().transpose();
    }
    const double le_out[6] = {
        le(0, 0), le(1, 1), le(2, 2),
        2.0 * le(0, 1), 2.0 * le(1, 2), 2.0 * le(0, 2)};
    tet4_lg::pack_trial_state(sigma, le_out, current.volume, result.trial);

    result.eval_ok = true;
    return result;
}

}  // namespace tet4_ul
