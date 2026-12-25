// system/element/tet4/Tet4Hyperfoam.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "Tet4Hyperfoam.h"

#include "Tet4Geometry.h"
#include "material/hyperfoam/HyperfoamKernel.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>

namespace tet4_hyperfoam {
namespace {

using Eigen::Matrix3d;

struct CoreResult {
    bool ok = false;
    element::ElementFailure failure;
    std::string detail;
    double J = 0.0;
    double W = 0.0;
    double V0 = 0.0;
    Matrix3d F = Matrix3d::Identity();
    Matrix3d P = Matrix3d::Zero();
    Matrix3d sigma = Matrix3d::Zero();
    double f_int[12] = {};
    double le_strain[6] = {};
    double evol = 0.0;
};

std::string format_deformation(const Matrix3d& F, double J) {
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

void log_core_failure(const CoreResult& core,
                      const std::vector<Component::HyperfoamTerm>& terms) {
    spdlog::warn("Tet4 hyperfoam evaluation failed: {}; {}; {}",
                 core.detail, format_deformation(core.F, core.J),
                 format_terms(terms));
}

CoreResult evaluate_core(const double grad[4][3], double v0,
                         const double* u_trial,
                         const std::vector<Component::HyperfoamTerm>& terms) {
    CoreResult core;
    core.V0 = v0;

    Matrix3d F = Matrix3d::Identity();
    for (int a = 0; a < 4; ++a) {
        for (int i = 0; i < 3; ++i) {
            const double ua = u_trial[3 * a + i];
            for (int j = 0; j < 3; ++j) {
                F(i, j) += ua * grad[a][j];
            }
        }
    }
    core.F = F;

    const hyperfoam_mat::Result mat = hyperfoam_mat::evaluate(F, terms);
    core.J = mat.J;
    if (!mat.ok) {
        core.failure = element::make_formula_failure(
            element::ElementFailureKind::Material,
            element::Configuration::TrialEndpoint, mat.reason);
        core.detail = mat.detail;
        return core;
    }
    core.W = mat.W;
    core.P = mat.P;
    core.sigma = mat.sigma;

    for (int a = 0; a < 4; ++a) {
        for (int i = 0; i < 3; ++i) {
            double acc = 0.0;
            for (int j = 0; j < 3; ++j) {
                acc += mat.P(i, j) * grad[a][j];
            }
            core.f_int[3 * a + i] = v0 * acc;
        }
    }

    // Output state: Cauchy stress, spatial log strain (engineering shear), EVOL = J V0.
    const Matrix3d b = F * F.transpose();
    const Eigen::SelfAdjointEigenSolver<Matrix3d> eig(b);
    if (eig.info() != Eigen::Success) {
        core.failure = element::make_formula_failure(
            element::ElementFailureKind::Material,
            element::Configuration::TrialEndpoint,
            "Tet4 hyperfoam logarithmic strain spectrum is invalid");
        core.detail = "symmetric eigen-decomposition of b = F F^T failed";
        return core;
    }
    Eigen::Vector3d log_lam;
    for (int a = 0; a < 3; ++a) {
        const double l2 = eig.eigenvalues()(a);
        if (!(std::isfinite(l2) && l2 > 0.0)) {
            core.failure = element::make_formula_failure(
                element::ElementFailureKind::Material,
                element::Configuration::TrialEndpoint,
                "Tet4 hyperfoam logarithmic strain spectrum is invalid");
            core.detail = "b has non-positive eigenvalue " + std::to_string(l2);
            return core;
        }
        log_lam(a) = (l2 == 1.0) ? 0.0 : 0.5 * std::log(l2);
    }
    const Matrix3d le =
        eig.eigenvectors() * log_lam.asDiagonal() * eig.eigenvectors().transpose();

    core.le_strain[0] = le(0, 0);
    core.le_strain[1] = le(1, 1);
    core.le_strain[2] = le(2, 2);
    core.le_strain[3] = 2.0 * le(0, 1);
    core.le_strain[4] = 2.0 * le(1, 2);
    core.le_strain[5] = 2.0 * le(0, 2);
    core.evol = core.J * v0;
    core.ok = true;
    return core;
}

void set_trial_state(const CoreResult& core, Component::C3D8LGState& trial) {
    trial = Component::C3D8LGState{};
    trial.stress[0] = core.sigma(0, 0);
    trial.stress[1] = core.sigma(1, 1);
    trial.stress[2] = core.sigma(2, 2);
    trial.stress[3] = core.sigma(0, 1);
    trial.stress[4] = core.sigma(1, 2);
    trial.stress[5] = core.sigma(0, 2);
    for (int c = 0; c < 6; ++c) trial.le_strain[c] = core.le_strain[c];
    trial.evol = core.evol;
    trial.initialized = true;
}

}  // namespace

tet4_lg::Tet4LGElementResult compute_tet4_hyperfoam_element(
    const double* coords0,
    const double* u_trial,
    const Component::HyperfoamParams& params,
    bool need_tangent) {
    tet4_lg::Tet4LGElementResult result;

    if (!element::check_geometry_configuration(
            element::tet4::geometry_spec(), coords0,
            element::Configuration::Reference, &result.evaluation_failure)) {
        return result;
    }

    Matrix3d T;
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            T(i, d) = coords0[3 * i + d] - coords0[9 + d];
        }
    }
    const double det_t = T.determinant();
    if (!(det_t < 0.0) || !std::isfinite(det_t)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Geometry,
            element::Configuration::Reference,
            "Tet4 reference oriented volume is invalid");
        return result;
    }
    const double v0 = -det_t / 6.0;
    const Matrix3d t_inv = T.inverse();
    double grad_n[4][3];
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            grad_n[i][d] = t_inv(d, i);
        }
    }
    for (int d = 0; d < 3; ++d) {
        grad_n[3][d] = -(grad_n[0][d] + grad_n[1][d] + grad_n[2][d]);
    }

    const CoreResult core =
        evaluate_core(grad_n, v0, u_trial, params.terms);
    if (!core.ok) {
        result.evaluation_failure = core.failure;
        log_core_failure(core, params.terms);
        return result;
    }
    for (int i = 0; i < 12; ++i) result.f_int[i] = core.f_int[i];
    set_trial_state(core, result.trial);

    if (need_tangent) {
        constexpr int kEdges[6][2] = {
            {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
        double l_ref = 0.0;
        for (const auto& edge : kEdges) {
            double l2 = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double dd =
                    coords0[3 * edge[0] + d] - coords0[3 * edge[1] + d];
                l2 += dd * dd;
            }
            l_ref = std::max(l_ref, std::sqrt(l2));
        }
        const double h0 = std::cbrt(std::numeric_limits<double>::epsilon()) * l_ref;
        if (!(std::isfinite(h0) && h0 > 0.0)) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint,
                "Tet4 hyperfoam tangent perturbation scale is invalid");
            return result;
        }

        double ke[12][12] = {};
        double u_plus[12];
        double u_minus[12];
        constexpr int kMaxHalvings = 40;
        for (int j = 0; j < 12; ++j) {
            double h = h0;
            bool column_ok = false;
            CoreResult rp;
            CoreResult rm;
            for (int attempt = 0; attempt < kMaxHalvings; ++attempt) {
                std::copy(u_trial, u_trial + 12, u_plus);
                std::copy(u_trial, u_trial + 12, u_minus);
                u_plus[j] += h;
                u_minus[j] -= h;
                rp = evaluate_core(grad_n, v0, u_plus, params.terms);
                rm = evaluate_core(grad_n, v0, u_minus, params.terms);
                if (rp.ok && rm.ok) {
                    column_ok = true;
                    break;
                }
                h *= 0.5;
                if (!(std::isfinite(h) && h > 0.0)) break;
            }
            if (!column_ok) {
                result.evaluation_failure = element::make_formula_failure(
                    element::ElementFailureKind::Kinematics,
                    element::Configuration::TrialEndpoint,
                    "Tet4 hyperfoam tangent perturbation configuration is invalid");
                spdlog::warn("Tet4 hyperfoam tangent failed for dof {}: {}; {}",
                             j, rp.ok ? rm.detail : rp.detail,
                             format_terms(params.terms));
                return result;
            }
            for (int i = 0; i < 12; ++i) {
                ke[i][j] = (rp.f_int[i] - rm.f_int[i]) / (2.0 * h);
            }
        }
        for (int r = 0; r < 12; ++r) {
            for (int c = 0; c < 12; ++c) {
                if (!std::isfinite(ke[r][c])) {
                    result.evaluation_failure = element::make_formula_failure(
                        element::ElementFailureKind::Kinematics,
                        element::Configuration::TrialEndpoint,
                        "Tet4 hyperfoam tangent contains a non-finite component");
                    return result;
                }
                // Raw K: assembly consumes the lower triangle for SPD solves;
                // the raw asymmetry is kept for diagnostics/tests.
                result.ke[r * 12 + c] = ke[r][c];
            }
        }
        result.tangent_valid = true;
    }

    result.eval_ok = true;
    return result;
}

}  // namespace tet4_hyperfoam
