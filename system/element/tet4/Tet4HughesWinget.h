// system/element/tet4/Tet4HughesWinget.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "Tet4UL.h"

#include "components/element_state_components.h"

// -------------------------------------------------------------------
// Hughes-Winget incremental Cauchy stress update path for C3D4.
//
// This path owns the midpoint-increment kinematics, Cayley rotation and
// stress update that were historically part of Tet4LargeDeformation.cpp:
//   - x_mid = x_n + 0.5 (u_trial - u_n); H = grad_mid(u_trial - u_n)
//   - de = sym(H) (engineering shear), W = skew(H)
//   - dR = (I - W/2)^-1 (I + W/2)
//   - sigma_trial = dR sigma_n dR^T + C : de
// Midpoint validity is required by this update path (not by the UL or TL
// operators in general).
// -------------------------------------------------------------------
namespace tet4_hw {

class HughesWingetUpdate final : public tet4_ul::CauchyStressUpdate {
public:
    HughesWingetUpdate(const double* coords0, const double* u_n,
                       const Component::C3D8LGState& state_n,
                       double E, double nu);

    bool evaluate(const double* u_trial, bool check_geometry,
                  Eigen::Matrix3d* sigma,
                  tet4_lg::CurrentConfiguration* current,
                  element::ElementFailure* failure) const override;

private:
    const double* coords0_;
    const double* u_n_;
    Component::C3D8LGState state_n_;
    double E_;
    double nu_;
};

}  // namespace tet4_hw
