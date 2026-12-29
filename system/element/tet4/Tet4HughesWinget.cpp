// system/element/tet4/Tet4HughesWinget.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "Tet4HughesWinget.h"

#include "Tet4Geometry.h"

#include <Eigen/Dense>

#include <cmath>

namespace tet4_hw {
namespace {

using Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

// Isotropic linear elastic matrix (Voigt [11,22,33,12,23,13], engineering shear).
Mat6 dmat(double e, double nu) {
    const double c1 = e / (1.0 + nu) / (1.0 - 2.0 * nu);
    const double c2 = e / (2.0 * (1.0 + nu));
    Mat6 d = Mat6::Zero();
    d(0, 0) = c1 * (1.0 - nu);
    d(1, 1) = d(0, 0);
    d(2, 2) = d(0, 0);
    d(0, 1) = c1 * nu;
    d(0, 2) = d(0, 1);
    d(1, 0) = d(0, 1);
    d(1, 2) = d(0, 1);
    d(2, 0) = d(0, 1);
    d(2, 1) = d(0, 1);
    d(3, 3) = c2;
    d(4, 4) = c2;
    d(5, 5) = c2;
    return d;
}

}  // namespace

HughesWingetUpdate::HughesWingetUpdate(const double* coords0, const double* u_n,
                                       const Component::C3D8LGState& state_n,
                                       double E, double nu)
    : coords0_(coords0), u_n_(u_n), state_n_(state_n), E_(E), nu_(nu) {}

bool HughesWingetUpdate::evaluate(const double* u_trial, bool check_geometry,
                                  Eigen::Matrix3d* sigma,
                                  tet4_lg::CurrentConfiguration* current,
                                  element::ElementFailure* failure) const {
    double x_n[12], x_mid[12], x_end[12];
    for (int i = 0; i < 12; ++i) {
        x_n[i] = coords0_[i] + u_n_[i];
        x_mid[i] = x_n[i] + 0.5 * (u_trial[i] - u_n_[i]);
        x_end[i] = coords0_[i] + u_trial[i];
    }

    if (check_geometry) {
        if (!element::check_geometry_configuration(
                element::tet4::geometry_spec(), x_mid,
                element::Configuration::TrialMidpoint, failure) ||
            !element::check_geometry_configuration(
                element::tet4::geometry_spec(), x_end,
                element::Configuration::TrialEndpoint, failure)) {
            return false;
        }
    }

    double g0[4][3], g_mid[4][3], g_end[4][3];
    const double det0 = tet4_lg::compute_gradients(coords0_, g0);
    const double det_mid = tet4_lg::compute_gradients(x_mid, g_mid);
    const double det_end = tet4_lg::compute_gradients(x_end, g_end);
    const double jac_mid = det_mid / det0;
    const double jac_end = det_end / det0;
    if (!std::isfinite(det0) || !(det0 < 0.0)) {
        *failure = element::make_formula_failure(
            element::ElementFailureKind::Geometry,
            element::Configuration::Reference,
            "Tet4 reference oriented volume is invalid");
        return false;
    }
    if (!(jac_mid > 1.0e-12) || !std::isfinite(jac_mid)) {
        *failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialMidpoint,
            "Tet4 trial midpoint volume ratio det(F) <= 1e-12");
        return false;
    }
    if (!(jac_end > 1.0e-12) || !std::isfinite(jac_end)) {
        *failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "Tet4 trial endpoint volume ratio det(F) <= 1e-12");
        return false;
    }

    // HW midpoint-increment kinematics (constant gradient).
    Matrix3d h_inc = Matrix3d::Zero();
    for (int a_idx = 0; a_idx < 4; ++a_idx) {
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                h_inc(a, b) +=
                    (u_trial[3 * a_idx + a] - u_n_[3 * a_idx + a]) * g_mid[a_idx][b];
            }
        }
    }
    Vec6 de;
    de << h_inc(0, 0), h_inc(1, 1), h_inc(2, 2),
        h_inc(0, 1) + h_inc(1, 0),
        h_inc(1, 2) + h_inc(2, 1),
        h_inc(0, 2) + h_inc(2, 0);
    const Matrix3d dw = 0.5 * (h_inc - h_inc.transpose());
    const Matrix3d amat = Matrix3d::Identity() - 0.5 * dw;
    const Matrix3d bmat = Matrix3d::Identity() + 0.5 * dw;
    const Matrix3d dr = amat.inverse() * bmat;

    Matrix3d s_n = Matrix3d::Zero();
    if (state_n_.initialized) {
        s_n(0, 0) = state_n_.stress[0];
        s_n(1, 1) = state_n_.stress[1];
        s_n(2, 2) = state_n_.stress[2];
        s_n(0, 1) = state_n_.stress[3];
        s_n(1, 0) = state_n_.stress[3];
        s_n(1, 2) = state_n_.stress[4];
        s_n(2, 1) = state_n_.stress[4];
        s_n(0, 2) = state_n_.stress[5];
        s_n(2, 0) = state_n_.stress[5];
    }

    const Vec6 ds = dmat(E_, nu_) * de;
    Matrix3d sigma_trial = dr * s_n * dr.transpose();
    sigma_trial(0, 0) += ds(0);
    sigma_trial(1, 1) += ds(1);
    sigma_trial(2, 2) += ds(2);
    sigma_trial(0, 1) += ds(3);
    sigma_trial(1, 0) += ds(3);
    sigma_trial(1, 2) += ds(4);
    sigma_trial(2, 1) += ds(4);
    sigma_trial(0, 2) += ds(5);
    sigma_trial(2, 0) += ds(5);
    *sigma = sigma_trial;

    current->volume = std::abs(det_end) / 6.0;
    for (int a = 0; a < 4; ++a) {
        for (int d = 0; d < 3; ++d) current->grad[a][d] = g_end[a][d];
    }
    return true;
}

}  // namespace tet4_hw
