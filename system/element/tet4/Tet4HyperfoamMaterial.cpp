// system/element/tet4/Tet4HyperfoamMaterial.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "Tet4HyperfoamMaterial.h"

#include "material/hyperfoam/HyperfoamKernel.h"

#include <spdlog/spdlog.h>

#include <sstream>

namespace tet4_hyperfoam {
namespace {

std::string format_deformation(const Eigen::Matrix3d& F, double J) {
    std::ostringstream os;
    os << "F=[" << F(0, 0) << "," << F(0, 1) << "," << F(0, 2) << "; "
       << F(1, 0) << "," << F(1, 1) << "," << F(1, 2) << "; "
       << F(2, 0) << "," << F(2, 1) << "," << F(2, 2) << "] J=" << J;
    return os.str();
}

std::string format_terms(const std::vector<Component::HyperfoamTerm>& terms) {
    std::ostringstream os;
    os << "terms=[";
    for (size_t i = 0; i < terms.size(); ++i) {
        if (i != 0) os << "; ";
        os << "mu=" << terms[i].mu << ",alpha=" << terms[i].alpha
           << ",nu=" << terms[i].nu;
    }
    os << "]";
    return os.str();
}

}  // namespace

tet4_tl::ConstitutiveResult HyperfoamMaterial::evaluate(
    const Eigen::Matrix3d& F) const {
    tet4_tl::ConstitutiveResult out;
    const hyperfoam_mat::Result mat = hyperfoam_mat::evaluate(F, params_.terms);
    out.J = mat.J;
    if (!mat.ok) {
        out.failure = element::make_formula_failure(
            element::ElementFailureKind::Material,
            element::Configuration::TrialEndpoint, mat.reason);
        out.detail = mat.detail;
        return out;
    }
    out.W = mat.W;
    out.P = mat.P;
    out.sigma = mat.sigma;
    out.ok = true;
    return out;
}

void HyperfoamMaterial::log_evaluation_failure(
    const Eigen::Matrix3d& F, const tet4_tl::ConstitutiveResult& result) const {
    spdlog::warn("Tet4 hyperfoam evaluation failed: {}; {}; {}",
                 result.detail, format_deformation(F, result.J),
                 format_terms(params_.terms));
}

void HyperfoamMaterial::log_tangent_failure(
    int dof, const tet4_tl::ConstitutiveResult& result) const {
    spdlog::warn("Tet4 hyperfoam tangent failed for dof {}: {}; {}",
                 dof, result.detail, format_terms(params_.terms));
}

}  // namespace tet4_hyperfoam
