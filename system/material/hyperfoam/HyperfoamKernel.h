// system/material/hyperfoam/HyperfoamKernel.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/material_components.h"

#include <Eigen/Dense>

#include <string>
#include <vector>

// -------------------------------------------------------------------
// Hyperfoam material point kernel (Abaqus *HYPERFOAM direct coefficients)
//   W = sum_i 2 mu_i / alpha_i^2 * [sum_a (lambda_a^alpha_i - 1)
//                                  + (J^(-alpha_i beta_i) - 1) / beta_i]
//   tau = sum_i 2 mu_i / alpha_i * [b^(alpha_i/2) - J^(-alpha_i beta_i) I]
//   sigma = tau / J,  P = tau F^{-T}
// with beta_i = nu_i / (1 - 2 nu_i), J = det F > 0, b = F F^T.
// beta = 0 uses the limit (J^{-alpha beta}-1)/beta -> -alpha log J.
// -------------------------------------------------------------------
namespace hyperfoam_mat {

struct Result {
    bool ok = false;
    const char* reason = nullptr;  ///< static literal for ElementFailure
    std::string detail;            ///< diagnostic text (F, J, terms on failure)
    double J = 0.0;
    double W = 0.0;
    Eigen::Matrix3d tau = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d sigma = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d P = Eigen::Matrix3d::Zero();
};

/// Validate direct-coefficient terms: order 1/2, finite mu/alpha/nu, alpha != 0,
/// non-singular nu in (-1, 0.5), finite positive initial moduli.
bool validate(const std::vector<Component::HyperfoamTerm>& terms, std::string* why);

/// Small-strain shear / bulk moduli: G0 = sum mu_i, K0 = 2 sum mu_i (1/3 + beta_i).
bool initial_moduli(const std::vector<Component::HyperfoamTerm>& terms,
                    double* G0, double* K0);

/// Evaluate W, P and Cauchy stress from the total deformation gradient F.
Result evaluate(const Eigen::Matrix3d& F,
                const std::vector<Component::HyperfoamTerm>& terms);

/// Equivalent hourglass moduli at deformation gradient F (the accepted state):
///   K_h = J W_JJ + W_J at fixed deviatoric shape,
///   G_h = max over six spatial simple-shear modes of d2W/dgamma2 / J.
bool equivalent_moduli(const Eigen::Matrix3d& F,
                       const std::vector<Component::HyperfoamTerm>& terms,
                       double* K_h, double* G_h);

/// Spatial material matrix D for the Jaumann rate of Kirchhoff stress τ = Jσ:
///   D_{:i} = (1/J) * [ τ((I + h E_i) F) - τ((I - h E_i) F) ] / (2h)
/// Voigt order [11,22,33,12,23,13]; E_i are the six unit symmetric strain
/// directions, off-diagonal entries 1/2 (engineering shear convention).
/// First implementation uses central differences over the six directions.
/// On evaluation failure returns false and fills `failure` when provided.
bool spatial_tangent(const Eigen::Matrix3d& F,
                     const std::vector<Component::HyperfoamTerm>& terms,
                     Eigen::Matrix<double, 6, 6>* D,
                     Result* failure = nullptr);

}  // namespace hyperfoam_mat
