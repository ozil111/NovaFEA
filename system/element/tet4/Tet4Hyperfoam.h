// system/element/tet4/Tet4Hyperfoam.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"
#include "components/material_components.h"
#include "element/ElementFailure.h"
#include "element/tet4/Tet4LargeDeformation.h"

// -------------------------------------------------------------------
// Tet4 (C3D4) total-Lagrange Hyperfoam element kernel.
//   F = I + sum_a u_a (x) G_a,  f_a = V0 P G_a
//   S = sigma (Cauchy), LE = 1/2 log(FF^T), EVOL = J V0
//   Tangent: central difference of the 12 internal-force columns (raw K;
//   no geometric stiffness is added separately). Only evaluated when
//   need_tangent is true. Trial state is always refreshed from u_trial.
// -------------------------------------------------------------------
namespace tet4_hyperfoam {

tet4_lg::Tet4LGElementResult compute_tet4_hyperfoam_element(
    const double* coords0,
    const double* u_trial,
    const Component::HyperfoamParams& params,
    bool need_tangent);

}  // namespace tet4_hyperfoam
