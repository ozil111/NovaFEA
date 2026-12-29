// system/element/tet4/Tet4UL.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "Tet4ElementOperators.h"

// -------------------------------------------------------------------
// Tet4 (C3D4) updated-Lagrange (UL) element operator.
//
// The operator itself is material-independent:
//   - it receives the current configuration (current gradients and
//     current volume) and a Cauchy stress,
//   - integrates f_a = v * sigma * g_a over the current volume,
//   - linearizes the residual by central differences.
//
// The stress history update is supplied by a separate CauchyStressUpdate
// path. The Hughes-Winget incremental update is one such path; its midpoint
// validity requirement belongs to that path, not to the UL operator or to
// the TL operator.
// -------------------------------------------------------------------
namespace tet4_ul {

class CauchyStressUpdate {
public:
    virtual ~CauchyStressUpdate() = default;

    /// Evaluate the trial Cauchy stress and current configuration for u_trial.
    /// `check_geometry` selects the outer geometry-configuration check on the
    /// trial midpoint and endpoint (main evaluation); FD probes use the
    /// update path's own volume-ratio checks.
    virtual bool evaluate(const double* u_trial, bool check_geometry,
                          Eigen::Matrix3d* sigma,
                          tet4_lg::CurrentConfiguration* current,
                          element::ElementFailure* failure) const = 0;
};

/// Material-independent UL internal force from current configuration + sigma.
void compute_internal_force(const tet4_lg::CurrentConfiguration& current,
                            const Eigen::Matrix3d& sigma, double f_int[12]);

/**
 * @brief Compute Tet4 UL element internal force, tangent and trial state
 * @param coords0   reference coordinates (node-major, 12 values)
 * @param u_trial   total trial displacement
 * @param u_n       accepted total displacement (FD step scale)
 * @param update    bound Cauchy stress update path (e.g. Hughes-Winget)
 * @param need_tangent compute the FD tangent when true
 */
tet4_lg::Tet4LGElementResult compute_tet4_ul_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const CauchyStressUpdate& update,
    bool need_tangent);

}  // namespace tet4_ul
