// system/element/tet4/Tet4TL.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "Tet4TL.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>

namespace tet4_tl {
namespace {

using Eigen::Matrix3d;

Matrix3d deformation_gradient(const double grad[4][3], const double* u_trial) {
    Matrix3d F = Matrix3d::Identity();
    for (int a = 0; a < 4; ++a) {
        for (int i = 0; i < 3; ++i) {
            const double ua = u_trial[3 * a + i];
            for (int j = 0; j < 3; ++j) {
                F(i, j) += ua * grad[a][j];
            }
        }
    }
    return F;
}

// Evaluate the model at u and pack its internal force; returns false when the
// constitutive update fails (the failed result carries the diagnostic).
bool evaluate_force(const tet4_lg::ReferenceConfiguration& reference,
                    const double* u_trial, const ConstitutiveModel& model,
                    double f_int[12], ConstitutiveResult* out) {
    const Matrix3d F = deformation_gradient(reference.grad, u_trial);
    *out = model.evaluate(F);
    if (!out->ok) return false;
    compute_internal_force(reference, out->P, f_int);
    return true;
}

}  // namespace

void compute_internal_force(const tet4_lg::ReferenceConfiguration& reference,
                            const Eigen::Matrix3d& P, double f_int[12]) {
    tet4_lg::contract_internal_force(reference.grad, reference.volume, P, f_int);
}

tet4_lg::Tet4LGElementResult compute_tet4_tl_element(
    const double* coords0,
    const double* u_trial,
    const ConstitutiveModel& model,
    bool need_tangent) {
    tet4_lg::Tet4LGElementResult result;

    tet4_lg::ReferenceConfiguration reference;
    if (!tet4_lg::build_reference_configuration(
            coords0, &reference, &result.evaluation_failure)) {
        return result;
    }

    const Matrix3d F = deformation_gradient(reference.grad, u_trial);
    const ConstitutiveResult mat = model.evaluate(F);
    if (!mat.ok) {
        result.evaluation_failure = mat.failure;
        model.log_evaluation_failure(F, mat);
        return result;
    }
    compute_internal_force(reference, mat.P, result.f_int);

    // Output state: Cauchy stress, spatial log strain (engineering shear), EVOL = J V0.
    const Matrix3d b = F * F.transpose();
    const Eigen::SelfAdjointEigenSolver<Matrix3d> eig(b);
    if (eig.info() != Eigen::Success) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Material,
            element::Configuration::TrialEndpoint,
            "Tet4 total-Lagrange logarithmic strain spectrum is invalid");
        return result;
    }
    Eigen::Vector3d log_lam;
    for (int a = 0; a < 3; ++a) {
        const double l2 = eig.eigenvalues()(a);
        if (!(std::isfinite(l2) && l2 > 0.0)) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Material,
                element::Configuration::TrialEndpoint,
                "Tet4 total-Lagrange logarithmic strain spectrum is invalid");
            return result;
        }
        log_lam(a) = (l2 == 1.0) ? 0.0 : 0.5 * std::log(l2);
    }
    const Matrix3d le =
        eig.eigenvectors() * log_lam.asDiagonal() * eig.eigenvectors().transpose();

    const double le_out[6] = {
        le(0, 0), le(1, 1), le(2, 2),
        2.0 * le(0, 1), 2.0 * le(1, 2), 2.0 * le(0, 2)};
    tet4_lg::pack_trial_state(mat.sigma, le_out, mat.J * reference.volume,
                              result.trial);

    if (need_tangent) {
        constexpr int kEdges[6][2] = {
            {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
        double l_ref = 0.0;
        for (const auto& edge : kEdges) {
            double l2 = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double dd =
                    coords0[3 * edge[0] + d] - coords0[3 * edge[1] + d];
                l2 += dd * dd;
            }
            l_ref = std::max(l_ref, std::sqrt(l2));
        }
        const double h0 =
            std::cbrt(std::numeric_limits<double>::epsilon()) * l_ref;
        if (!(std::isfinite(h0) && h0 > 0.0)) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint,
                "Tet4 total-Lagrange tangent perturbation scale is invalid");
            return result;
        }

        double ke[12][12] = {};
        ConstitutiveResult rp;
        ConstitutiveResult rm;
        bool probe_is_plus = true;
        const auto tangent = tet4_lg::central_difference_tangent(
            u_trial, h0, /*max_attempts=*/40, /*symmetrize=*/false,
            [&](const double* u, double f[12]) {
                ConstitutiveResult out;
                const bool ok = evaluate_force(reference, u, model, f, &out);
                if (probe_is_plus) {
                    rp = out;
                    probe_is_plus = false;
                } else {
                    rm = out;
                    probe_is_plus = true;
                }
                return ok;
            },
            ke);
        if (!tangent.ok) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint,
                "Tet4 total-Lagrange tangent perturbation configuration is invalid");
            const ConstitutiveResult& failed = rp.ok ? rm : rp;
            model.log_tangent_failure(tangent.failed_column, failed);
            return result;
        }
        for (int r = 0; r < 12; ++r) {
            for (int c = 0; c < 12; ++c) {
                if (!std::isfinite(ke[r][c])) {
                    result.evaluation_failure = element::make_formula_failure(
                        element::ElementFailureKind::Kinematics,
                        element::Configuration::TrialEndpoint,
                        "Tet4 total-Lagrange tangent contains a non-finite component");
                    return result;
                }
                // Raw K: assembly consumes the lower triangle for SPD solves;
                // the raw asymmetry is kept for diagnostics/tests.
                result.ke[r * 12 + c] = ke[r][c];
            }
        }
        result.tangent_valid = true;
    }

    result.eval_ok = true;
    return result;
}

}  // namespace tet4_tl
