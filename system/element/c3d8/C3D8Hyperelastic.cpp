// system/element/c3d8/C3D8Hyperelastic.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */

#include "C3D8Hyperelastic.h"

namespace c3d8_hyper {
namespace {

C3D8HyperElementResult not_implemented() {
    C3D8HyperElementResult result;
    result.evaluation_failure = element::make_formula_failure(
        element::ElementFailureKind::Material,
        element::Configuration::TrialEndpoint,
        "C3D8 hyperelastic kernel is not implemented");
    return result;
}

}  // namespace

C3D8HyperElementResult compute_c3d8_hyperelastic_element(
    const double* coords0, const double* u_trial,
    const Component::ReducedPolynomialParams& params, bool need_tangent) {
    (void)coords0;
    (void)u_trial;
    (void)params;
    (void)need_tangent;
    return not_implemented();
}

C3D8HyperElementResult compute_c3d8_hyperfoam_element(
    const double* coords0, const double* u_trial,
    const Component::HyperfoamParams& params, bool need_tangent) {
    (void)coords0;
    (void)u_trial;
    (void)params;
    (void)need_tangent;
    return not_implemented();
}

}  // namespace c3d8_hyper
