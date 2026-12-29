// system/element/tet4/Tet4ElementOperators.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "Tet4ElementOperators.h"

#include "Tet4Geometry.h"

#include <cmath>

namespace tet4_lg {

double compute_gradients(const double* coords, double grad[4][3]) {
    Eigen::Matrix3d t;
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            t(i, d) = coords[3 * i + d] - coords[9 + d];
        }
    }
    const double det = t.determinant();
    if (!std::isfinite(det) || det == 0.0) {
        return det;
    }
    const Eigen::Matrix3d t_inv = t.inverse();
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            grad[i][d] = t_inv(d, i);
        }
    }
    for (int d = 0; d < 3; ++d) {
        grad[3][d] = -(grad[0][d] + grad[1][d] + grad[2][d]);
    }
    return det;
}

bool build_reference_configuration(const double* coords0,
                                   ReferenceConfiguration* out,
                                   element::ElementFailure* failure) {
    if (!element::check_geometry_configuration(
            element::tet4::geometry_spec(), coords0,
            element::Configuration::Reference, failure)) {
        return false;
    }
    double grad[4][3];
    const double det = compute_gradients(coords0, grad);
    // Tet4 T uses rows (X_i - X_4); det(T) < 0 corresponds to positive volume.
    if (!(det < 0.0) || !std::isfinite(det)) {
        *failure = element::make_formula_failure(
            element::ElementFailureKind::Geometry,
            element::Configuration::Reference,
            "Tet4 reference oriented volume is invalid");
        return false;
    }
    out->volume = -det / 6.0;
    for (int a = 0; a < 4; ++a) {
        for (int d = 0; d < 3; ++d) out->grad[a][d] = grad[a][d];
    }
    return true;
}

bool build_current_configuration(const double* coords_end,
                                 CurrentConfiguration* out,
                                 element::ElementFailure* failure) {
    if (!element::check_geometry_configuration(
            element::tet4::geometry_spec(), coords_end,
            element::Configuration::TrialEndpoint, failure)) {
        return false;
    }
    double grad[4][3];
    const double det = compute_gradients(coords_end, grad);
    if (!std::isfinite(det)) {
        *failure = element::make_formula_failure(
            element::ElementFailureKind::Geometry,
            element::Configuration::TrialEndpoint,
            "Tet4 current oriented volume is invalid");
        return false;
    }
    out->volume = std::abs(det) / 6.0;
    for (int a = 0; a < 4; ++a) {
        for (int d = 0; d < 3; ++d) out->grad[a][d] = grad[a][d];
    }
    return true;
}

void contract_internal_force(const double grad[4][3], double volume,
                             const Eigen::Matrix3d& stress, double f_int[12]) {
    for (int a_idx = 0; a_idx < 4; ++a_idx) {
        for (int a = 0; a < 3; ++a) {
            double acc = 0.0;
            for (int j = 0; j < 3; ++j) {
                acc += stress(a, j) * grad[a_idx][j];
            }
            f_int[3 * a_idx + a] = volume * acc;
        }
    }
}

void pack_trial_state(const Eigen::Matrix3d& sigma, const double le[6],
                      double evol, Component::C3D8LGState& trial) {
    trial = Component::C3D8LGState{};
    trial.stress[0] = sigma(0, 0);
    trial.stress[1] = sigma(1, 1);
    trial.stress[2] = sigma(2, 2);
    trial.stress[3] = sigma(0, 1);
    trial.stress[4] = sigma(1, 2);
    trial.stress[5] = sigma(0, 2);
    for (int c = 0; c < 6; ++c) trial.le_strain[c] = le[c];
    trial.evol = evol;
    trial.initialized = true;
}

}  // namespace tet4_lg
