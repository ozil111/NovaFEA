// system/material/hyperfoam/HyperfoamKernel.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "HyperfoamKernel.h"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace hyperfoam_mat {
namespace {

using Eigen::Matrix3d;

const char* kInvalidParams = "hyperfoam material parameters are invalid";
const char* kNonFiniteF = "hyperfoam deformation gradient F is not finite";
const char* kNonPositiveJ = "hyperfoam deformation gradient has non-positive volume ratio J = det F";
const char* kInvalidSpectrum = "hyperfoam left Cauchy-Green tensor has an invalid spectrum";
const char* kOverflow = "hyperfoam energy or stress is not finite (numeric overflow)";
const char* kNonFiniteStress = "hyperfoam Cauchy stress or first Piola stress is not finite";

bool finite_matrix(const Eigen::Matrix3d& m) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(m(r, c))) return false;
        }
    }
    return true;
}

// Derivative of phi'(x) difference quotient for phi(x) = x^p:
//   (phi'(a) - phi'(b)) / (a - b), phi'(x) = p x^(p-1).
double divided_difference_phi1(double a, double b, double p) {
    const double scale = std::max(std::abs(a), std::abs(b));
    if (!(scale > 0.0)) return 0.0;
    if (std::abs(a - b) <= 1.0e-12 * scale) {
        const double xm = 0.5 * (a + b);
        return p * (p - 1.0) * std::pow(xm, p - 2.0);
    }
    return p * (std::pow(a, p - 1.0) - std::pow(b, p - 1.0)) / (a - b);
}

}  // namespace

bool validate(const std::vector<Component::HyperfoamTerm>& terms, std::string* why) {
    auto fail = [&](const std::string& message) {
        if (why) *why = message;
        return false;
    };
    if (terms.empty() || terms.size() > 2) {
        return fail("hyperfoam order N=" + std::to_string(terms.size()) +
                    " is out of supported range [1,2]");
    }
    double g0 = 0.0;
    double k0 = 0.0;
    for (size_t i = 0; i < terms.size(); ++i) {
        const auto& t = terms[i];
        if (!std::isfinite(t.mu) || !std::isfinite(t.alpha) || !std::isfinite(t.nu)) {
            return fail("hyperfoam term " + std::to_string(i + 1) +
                        " has a non-finite coefficient");
        }
        if (t.alpha == 0.0) {
            return fail("hyperfoam term " + std::to_string(i + 1) +
                        " has alpha = 0");
        }
        if (t.nu <= -1.0 || t.nu >= 0.5) {
            return fail("hyperfoam term " + std::to_string(i + 1) +
                        " has singular nu = " + std::to_string(t.nu) +
                        " (required -1 < nu < 0.5)");
        }
        const double beta = t.nu / (1.0 - 2.0 * t.nu);
        if (!std::isfinite(beta)) {
            return fail("hyperfoam term " + std::to_string(i + 1) +
                        " has non-finite beta");
        }
        g0 += t.mu;
        k0 += 2.0 * t.mu * (1.0 / 3.0 + beta);
    }
    if (!(std::isfinite(g0) && g0 > 0.0)) {
        return fail("hyperfoam initial shear modulus G0 = " + std::to_string(g0) +
                    " is not finite and positive");
    }
    if (!(std::isfinite(k0) && k0 > 0.0)) {
        return fail("hyperfoam initial bulk modulus K0 = " + std::to_string(k0) +
                    " is not finite and positive");
    }
    if (why) why->clear();
    return true;
}

bool initial_moduli(const std::vector<Component::HyperfoamTerm>& terms,
                    double* G0, double* K0) {
    if (!validate(terms, nullptr)) return false;
    double g0 = 0.0;
    double k0 = 0.0;
    for (const auto& t : terms) {
        const double beta = t.nu / (1.0 - 2.0 * t.nu);
        g0 += t.mu;
        k0 += 2.0 * t.mu * (1.0 / 3.0 + beta);
    }
    if (G0) *G0 = g0;
    if (K0) *K0 = k0;
    return true;
}

Result evaluate(const Eigen::Matrix3d& F,
                const std::vector<Component::HyperfoamTerm>& terms) {
    Result result;
    auto fail = [&](const char* reason, const std::string& detail) {
        result.ok = false;
        result.reason = reason;
        result.detail = detail;
        return result;
    };

    std::string param_why;
    if (!validate(terms, &param_why)) {
        return fail(kInvalidParams, param_why);
    }
    if (!finite_matrix(F)) {
        return fail(kNonFiniteF, "deformation gradient F has a non-finite component");
    }
    const double J = F.determinant();
    result.J = J;
    if (!(std::isfinite(J) && J > 0.0)) {
        return fail(kNonPositiveJ, "det F = " + std::to_string(J));
    }
    const double logJ = std::log(J);

    Eigen::Matrix3d b = F * F.transpose();
    b = 0.5 * (b + b.transpose());
    if (!finite_matrix(b)) {
        return fail(kOverflow, "b = F F^T is not finite");
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(b);
    if (eig.info() != Eigen::Success) {
        return fail(kInvalidSpectrum, "symmetric eigen-decomposition of b failed");
    }
    const Eigen::Vector3d l2 = eig.eigenvalues();
    const Eigen::Matrix3d Q = eig.eigenvectors();
    Eigen::Vector3d log_lam;
    for (int a = 0; a < 3; ++a) {
        if (!(std::isfinite(l2(a)) && l2(a) > 0.0)) {
            return fail(kInvalidSpectrum,
                        "b has non-positive eigenvalue " + std::to_string(l2(a)));
        }
        log_lam(a) = (l2(a) == 1.0) ? 0.0 : 0.5 * std::log(l2(a));
        if (!std::isfinite(log_lam(a))) {
            return fail(kInvalidSpectrum, "logarithmic principal stretch is not finite");
        }
    }

    double W = 0.0;
    Eigen::Matrix3d tau = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < terms.size(); ++i) {
        const auto& term = terms[i];
        const double mu = term.mu;
        const double alpha = term.alpha;
        const double beta = term.nu / (1.0 - 2.0 * term.nu);

        double sum_lam_minus_1 = 0.0;
        for (int a = 0; a < 3; ++a) {
            const double exponent = alpha * log_lam(a);
            if (!std::isfinite(exponent)) {
                return fail(kOverflow, "alpha * log(lambda) is not finite");
            }
            const double lam_minus_1 = std::expm1(exponent);
            if (!std::isfinite(lam_minus_1)) {
                return fail(kOverflow, "principal stretch power overflowed");
            }
            sum_lam_minus_1 += lam_minus_1;
        }

        double vol_energy = 0.0;
        double vol_stress_term = 0.0;  // J^(-alpha beta) - 1 (so 1 - J^(-ab) = -term)
        if (beta == 0.0) {
            vol_energy = -alpha * logJ;
            vol_stress_term = 0.0;
        } else {
            const double x = -alpha * beta * logJ;
            if (!std::isfinite(x)) {
                return fail(kOverflow, "volume exponent -alpha * beta * log(J) is not finite");
            }
            vol_stress_term = std::expm1(x);
            if (!std::isfinite(vol_stress_term)) {
                return fail(kOverflow, "volume power J^(-alpha beta) overflowed");
            }
            vol_energy = vol_stress_term / beta;
        }

        const double coef_w = 2.0 * mu / (alpha * alpha);
        W += coef_w * (sum_lam_minus_1 + vol_energy);

        // b^(alpha/2) - I computed stably in the eigenbasis.
        Eigen::Vector3d power_minus_1;
        for (int a = 0; a < 3; ++a) {
            const double v = std::expm1(alpha * log_lam(a));
            if (!std::isfinite(v)) {
                return fail(kOverflow, "matrix power b^(alpha/2) overflowed");
            }
            power_minus_1(a) = v;
        }
        const Eigen::Matrix3d bpow_minus_I =
            Q * power_minus_1.asDiagonal() * Q.transpose();
        const double coef_tau = 2.0 * mu / alpha;
        tau += coef_tau * (bpow_minus_I - vol_stress_term * Eigen::Matrix3d::Identity());
        if (!std::isfinite(W) || !finite_matrix(tau)) {
            return fail(kOverflow, "energy or Kirchhoff stress overflowed");
        }
    }

    const Eigen::Matrix3d sigma = tau / J;
    const Eigen::FullPivLU<Eigen::Matrix3d> lu(F);
    if (!lu.isInvertible()) {
        return fail(kNonPositiveJ, "F is numerically singular");
    }
    const Eigen::Matrix3d P = tau * lu.inverse().transpose();
    if (!finite_matrix(sigma) || !finite_matrix(P)) {
        return fail(kNonFiniteStress, "stress contains a non-finite component");
    }

    result.ok = true;
    result.reason = nullptr;
    result.detail.clear();
    result.W = W;
    result.tau = tau;
    result.sigma = sigma;
    result.P = P;
    return result;
}

bool equivalent_moduli(const Eigen::Matrix3d& F,
                       const std::vector<Component::HyperfoamTerm>& terms,
                       double* K_h, double* G_h) {
    if (!validate(terms, nullptr)) return false;
    if (!finite_matrix(F)) return false;
    const double J = F.determinant();
    if (!(std::isfinite(J) && J > 0.0)) return false;

    Eigen::Matrix3d b = F * F.transpose();
    b = 0.5 * (b + b.transpose());
    if (!finite_matrix(b)) return false;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(b);
    if (eig.info() != Eigen::Success) return false;
    const Eigen::Vector3d x = eig.eigenvalues();   // principal stretches squared
    const Eigen::Matrix3d Q = eig.eigenvectors();
    if (!(x.allFinite() && (x.array() > 0.0).all())) return false;

    const double logJ = std::log(J);
    std::vector<double> log_lam(3);
    for (int a = 0; a < 3; ++a) log_lam[a] = 0.5 * std::log(x(a));

    double k = 0.0;
    for (const auto& term : terms) {
        const double mu = term.mu;
        const double alpha = term.alpha;
        const double beta = term.nu / (1.0 - 2.0 * term.nu);

        double sum_lam_alpha = 0.0;
        for (int a = 0; a < 3; ++a) {
            const double v = std::exp(alpha * log_lam[a]);
            if (!std::isfinite(v)) return false;
            sum_lam_alpha += v;
        }
        double vol = 0.0;
        if (beta != 0.0) {
            const double v = std::exp((-alpha * beta - 1.0) * logJ);
            if (!std::isfinite(v)) return false;
            vol = 2.0 * mu * beta * v;
        }
        k += 2.0 * mu * sum_lam_alpha / (9.0 * J) + vol;
    }

    // Shear candidates: exact second variation of W under the six spatial
    // simple-shear modes F' = (I + gamma e_i e_j^T) F (i != j).
    double g_max = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (i == j) continue;
            Eigen::Vector3d u, v;
            for (int a = 0; a < 3; ++a) {
                u(a) = Q(i, a);
                v(a) = Q(j, a);
            }
            double s_v = 0.0;
            for (int a = 0; a < 3; ++a) s_v += x(a) * v(a) * v(a);

            double second = 0.0;
            for (const auto& term : terms) {
                const double mu = term.mu;
                const double alpha = term.alpha;
                const double p = 0.5 * alpha;

                double f2 = 0.0;
                for (int a = 0; a < 3; ++a) {
                    const double phi1 = p * std::pow(x(a), p - 1.0);
                    const double phi2 = p * (p - 1.0) * std::pow(x(a), p - 2.0);
                    const double a_aa = 2.0 * u(a) * v(a) * x(a);
                    f2 += 2.0 * s_v * phi1 * u(a) * u(a);
                    f2 += phi2 * a_aa * a_aa;
                    for (int bb = a + 1; bb < 3; ++bb) {
                        const double a_ab = u(a) * v(bb) * x(bb)
                                          + u(bb) * v(a) * x(a);
                        f2 += 2.0 * divided_difference_phi1(x(a), x(bb), p)
                              * a_ab * a_ab;
                    }
                }
                second += 2.0 * mu / (alpha * alpha) * f2;
            }
            const double candidate = second / J;
            if (!std::isfinite(candidate)) return false;
            if (candidate > g_max) g_max = candidate;
        }
    }

    if (!(std::isfinite(k) && std::isfinite(g_max))) return false;
    if (K_h) *K_h = k;
    if (G_h) *G_h = g_max;
    return true;
}

bool spatial_tangent(const Eigen::Matrix3d& F,
                     const std::vector<Component::HyperfoamTerm>& terms,
                     Eigen::Matrix<double, 6, 6>* D, Result* failure) {
    if (D == nullptr) return false;
    const double J = F.determinant();
    if (!(std::isfinite(J) && J > 0.0)) {
        if (failure != nullptr) {
            *failure = Result{};
            failure->reason = kNonPositiveJ;
            failure->detail = "hyperfoam tangent det F = " + std::to_string(J);
        }
        return false;
    }

    double scale = 1.0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            scale = std::max(scale, std::abs(F(r, c)));
        }
    }
    const double h = std::cbrt(std::numeric_limits<double>::epsilon()) * scale;
    const Eigen::Matrix3d eye = Eigen::Matrix3d::Identity();

    Eigen::Matrix3d directions[6];
    for (int i = 0; i < 6; ++i) directions[i].setZero();
    directions[0](0, 0) = 1.0;
    directions[1](1, 1) = 1.0;
    directions[2](2, 2) = 1.0;
    directions[3](0, 1) = directions[3](1, 0) = 0.5;
    directions[4](1, 2) = directions[4](2, 1) = 0.5;
    directions[5](0, 2) = directions[5](2, 0) = 0.5;

    Eigen::Matrix<double, 6, 6> out;
    for (int col = 0; col < 6; ++col) {
        const Eigen::Matrix3d& E = directions[col];
        const Matrix3d fp = (eye + h * E) * F;
        const Matrix3d fm = (eye - h * E) * F;
        const Result rp = evaluate(fp, terms);
        if (!rp.ok) {
            if (failure != nullptr) *failure = rp;
            return false;
        }
        const Result rm = evaluate(fm, terms);
        if (!rm.ok) {
            if (failure != nullptr) *failure = rm;
            return false;
        }
        const Matrix3d dtau = (rp.tau - rm.tau) / (2.0 * h * J);
        out(0, col) = dtau(0, 0);
        out(1, col) = dtau(1, 1);
        out(2, col) = dtau(2, 2);
        out(3, col) = dtau(0, 1);
        out(4, col) = dtau(1, 2);
        out(5, col) = dtau(0, 2);
    }
    if (!out.allFinite()) {
        if (failure != nullptr) {
            *failure = Result{};
            failure->reason = kNonFiniteStress;
            failure->detail = "hyperfoam spatial tangent is not finite";
        }
        return false;
    }
    *D = out;
    if (failure != nullptr) *failure = Result{};
    return true;
}

}  // namespace hyperfoam_mat
