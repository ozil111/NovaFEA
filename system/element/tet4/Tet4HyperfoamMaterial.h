// system/element/tet4/Tet4HyperfoamMaterial.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "Tet4TL.h"

#include "components/material_components.h"

// -------------------------------------------------------------------
// Hyperfoam material adapter for the generic Tet4 total-Lagrange operator.
// Hyperfoam coefficients and per-term diagnostics stay here; the element
// operator itself only knows the ConstitutiveModel interface.
// -------------------------------------------------------------------
namespace tet4_hyperfoam {

class HyperfoamMaterial final : public tet4_tl::ConstitutiveModel {
public:
    explicit HyperfoamMaterial(const Component::HyperfoamParams& params)
        : params_(params) {}

    tet4_tl::ConstitutiveResult evaluate(const Eigen::Matrix3d& F) const override;
    void log_evaluation_failure(const Eigen::Matrix3d& F,
                                const tet4_tl::ConstitutiveResult& result) const override;
    void log_tangent_failure(int dof,
                             const tet4_tl::ConstitutiveResult& result) const override;

private:
    const Component::HyperfoamParams& params_;
};

}  // namespace tet4_hyperfoam
