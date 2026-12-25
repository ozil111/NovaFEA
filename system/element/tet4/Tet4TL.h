// system/element/tet4/Tet4TL.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "Tet4ElementOperators.h"

#include <string>

// -------------------------------------------------------------------
// Tet4 (C3D4) total-Lagrange (TL) element operator.
//
//   F = I + sum_a u_a (x) G_a,  f_a = V0 P G_a
//   S = sigma (Cauchy), LE = 1/2 log(FF^T), EVOL = J V0
//   Tangent: central difference of the 12 internal-force columns (raw K;
//   no geometric stiffness is added separately). Only evaluated when
//   need_tangent is true. Trial state is always refreshed from u_trial.
//
// The operator is material-independent: it constructs F from the reference
// geometry and trial displacement, asks the bound constitutive update for
// the nominal stress P, and integrates over the reference volume. Material
// parameters and diagnostics stay in the material adapter.
// -------------------------------------------------------------------
namespace tet4_tl {

struct ConstitutiveResult {
    bool ok = false;
    element::ElementFailure failure;
    std::string detail;
    double J = 0.0;
    double W = 0.0;
    Eigen::Matrix3d P = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d sigma = Eigen::Matrix3d::Zero();
};

class ConstitutiveModel {
public:
    virtual ~ConstitutiveModel() = default;

    /// Evaluate W, P, Cauchy stress and J from the total deformation gradient F.
    virtual ConstitutiveResult evaluate(const Eigen::Matrix3d& F) const = 0;

    /// Optional per-material diagnostics on evaluation/tangent failures.
    virtual void log_evaluation_failure(const Eigen::Matrix3d& F,
                                        const ConstitutiveResult& result) const {
        (void)F;
        (void)result;
    }
    virtual void log_tangent_failure(int dof,
                                     const ConstitutiveResult& result) const {
        (void)dof;
        (void)result;
    }
};

/// Material-independent TL internal force from reference configuration + P.
void compute_internal_force(const tet4_lg::ReferenceConfiguration& reference,
                            const Eigen::Matrix3d& P, double f_int[12]);

/**
 * @brief Compute Tet4 TL element internal force, tangent and trial state
 * @param coords0   reference coordinates (node-major, 12 values)
 * @param u_trial   total trial displacement
 * @param model     bound constitutive update
 * @param need_tangent compute the FD tangent when true
 */
tet4_lg::Tet4LGElementResult compute_tet4_tl_element(
    const double* coords0,
    const double* u_trial,
    const ConstitutiveModel& model,
    bool need_tangent);

}  // namespace tet4_tl
