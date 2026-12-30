// tests/material/hyperfoam_kernel_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "components/material_components.h"
#include "material/hyperfoam/HyperfoamKernel.h"

namespace {

using Eigen::Matrix3d;
using Eigen::Vector3d;

Component::HyperfoamTerm term(double mu, double alpha, double nu) {
    return Component::HyperfoamTerm{mu, alpha, nu};
}

double beta_of(double nu) { return nu / (1.0 - 2.0 * nu); }

double energy_direct(const Matrix3d& F,
                     const std::vector<Component::HyperfoamTerm>& terms) {
    const double J = F.determinant();
    const Matrix3d b = F * F.transpose();
    Eigen::SelfAdjointEigenSolver<Matrix3d> es(b);
    const Vector3d l2 = es.eigenvalues();
    double W = 0.0;
    for (const auto& t : terms) {
        const double beta = beta_of(t.nu);
        double sum = 0.0;
        for (int a = 0; a < 3; ++a) {
            sum += std::pow(l2(a), 0.5 * t.alpha) - 1.0;
        }
        double vol = 0.0;
        if (beta == 0.0) {
            vol = -t.alpha * std::log(J);
        } else {
            vol = (std::pow(J, -t.alpha * beta) - 1.0) / beta;
        }
        W += 2.0 * t.mu / (t.alpha * t.alpha) * (sum + vol);
    }
    return W;
}

// Independent closed forms for alpha=2 (b) and alpha=4 (b^2), no eigenvectors.
void expect_quadratic_matches(const Matrix3d& F) {
    const double mu = 1.0, alpha = 2.0, nu = 0.2;
    const double beta = beta_of(nu);
    const std::vector<Component::HyperfoamTerm> terms{term(mu, alpha, nu)};
    const auto r = hyperfoam_mat::evaluate(F, terms);
    ASSERT_TRUE(r.ok) << r.detail;
    const double J = F.determinant();
    const Matrix3d b = F * F.transpose();
    const Matrix3d tau = mu * (b - std::pow(J, -alpha * beta) * Matrix3d::Identity());
    const Matrix3d sigma = tau / J;
    const Matrix3d P = tau * F.inverse().transpose();
    const double W = 0.5 * mu * ((b.trace() - 3.0) +
                                 (std::pow(J, -alpha * beta) - 1.0) / beta);
    EXPECT_NEAR(r.W, W, 1e-12);
    EXPECT_LT((r.tau - tau).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((r.sigma - sigma).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((r.P - P).cwiseAbs().maxCoeff(), 1e-12);
}

void expect_quartic_matches(const Matrix3d& F) {
    const double mu = 0.7, alpha = 4.0, nu = 0.35;
    const double beta = beta_of(nu);
    const std::vector<Component::HyperfoamTerm> terms{term(mu, alpha, nu)};
    const auto r = hyperfoam_mat::evaluate(F, terms);
    ASSERT_TRUE(r.ok) << r.detail;
    const double J = F.determinant();
    const Matrix3d b = F * F.transpose();
    const Matrix3d b2 = b * b;
    const Matrix3d tau =
        0.5 * mu * (b2 - std::pow(J, -alpha * beta) * Matrix3d::Identity());
    const Matrix3d sigma = tau / J;
    const Matrix3d P = tau * F.inverse().transpose();
    const double W = 0.125 * mu * ((b2.trace() - 3.0) +
                                   (std::pow(J, -alpha * beta) - 1.0) / beta);
    EXPECT_NEAR(r.W, W, 1e-12);
    EXPECT_LT((r.tau - tau).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((r.sigma - sigma).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((r.P - P).cwiseAbs().maxCoeff(), 1e-12);
}

Matrix3d rotation_matrix(const Vector3d& axis, double angle) {
    const Vector3d n = axis.normalized();
    const double c = std::cos(angle), s = std::sin(angle), t = 1.0 - c;
    Matrix3d R;
    R << t * n(0) * n(0) + c, t * n(0) * n(1) - s * n(2), t * n(0) * n(2) + s * n(1),
         t * n(1) * n(0) + s * n(2), t * n(1) * n(1) + c, t * n(1) * n(2) - s * n(0),
         t * n(2) * n(0) - s * n(1), t * n(2) * n(1) + s * n(0), t * n(2) * n(2) + c;
    return R;
}

Matrix3d sample_deformation() {
    Matrix3d F;
    F << 0.92, 0.17, -0.06,
         0.04, 1.08, 0.11,
        -0.03, 0.05, 0.97;
    return F;
}

}  // namespace

TEST(HyperfoamKernel, QuadraticAlphaMatchesDirectBFormula) {
    expect_quadratic_matches(Matrix3d::Identity());
    expect_quadratic_matches(sample_deformation());
    Matrix3d triax = 0.8 * Matrix3d::Identity();
    expect_quadratic_matches(triax);
    Matrix3d shear = Matrix3d::Identity();
    shear(0, 1) = 0.5;
    expect_quadratic_matches(shear);
}

TEST(HyperfoamKernel, QuarticAlphaMatchesDirectBSquaredFormula) {
    expect_quartic_matches(Matrix3d::Identity());
    expect_quartic_matches(sample_deformation());
    expect_quartic_matches(0.8 * Matrix3d::Identity());
}

TEST(HyperfoamKernel, DiagonalAlpha1p5AndNuZeroMatchScalarFormula) {
    const Vector3d lam(0.85, 1.07, 1.12);
    const Matrix3d F = lam.asDiagonal();
    const double mu = 1.3, alpha = 1.5, nu = 0.0;
    const std::vector<Component::HyperfoamTerm> terms{term(mu, alpha, nu)};
    const auto r = hyperfoam_mat::evaluate(F, terms);
    ASSERT_TRUE(r.ok) << r.detail;
    const double J = lam(0) * lam(1) * lam(2);
    Vector3d lam_alpha;
    for (int a = 0; a < 3; ++a) lam_alpha(a) = std::pow(lam(a), alpha);
    const Vector3d tau_diag = (2.0 * mu / alpha) * (lam_alpha - Vector3d::Ones());
    const double W =
        (2.0 * mu / (alpha * alpha)) *
        ((lam_alpha.sum() - 3.0) - alpha * std::log(J));
    EXPECT_NEAR(r.W, W, 1e-12);
    const Matrix3d tau_diag_mat = tau_diag.asDiagonal();
    EXPECT_LT((r.tau - tau_diag_mat).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(r.sigma(0, 0), tau_diag(0) / J, 1e-12);
    EXPECT_NEAR(r.P(0, 0), tau_diag(0) / lam(0), 1e-12);
    // beta = 0: 1 - J^0 factor vanishes, pressure part of tau is zero.
    EXPECT_NEAR(r.tau(0, 0) - tau_diag(0), 0.0, 1e-12);
}

TEST(HyperfoamKernel, TwoTermsKeepIndependentNu) {
    const Matrix3d F = sample_deformation();
    const std::vector<Component::HyperfoamTerm> terms{
        term(1.0, 2.0, 0.1), term(0.5, 4.0, 0.3)};
    const auto r = hyperfoam_mat::evaluate(F, terms);
    ASSERT_TRUE(r.ok) << r.detail;
    const double J = F.determinant();
    const Matrix3d b = F * F.transpose();
    const double b1 = beta_of(0.1), b2 = beta_of(0.3);
    const Matrix3d tau =
        1.0 * (b - std::pow(J, -2.0 * b1) * Matrix3d::Identity()) +
        0.25 * (b * b - std::pow(J, -4.0 * b2) * Matrix3d::Identity());
    const Vector3d l2 = Eigen::SelfAdjointEigenSolver<Matrix3d>(b).eigenvalues();
    const Vector3d l1 = l2.array().sqrt().matrix();
    const double W1 =
        0.5 * ((l1.array().square() - 1.0).sum() +
               (std::pow(J, -2.0 * b1) - 1.0) / b1);
    const double W2 =
        0.0625 * ((l1.array().pow(4).sum() - 3.0) +
                  (std::pow(J, -4.0 * b2) - 1.0) / b2);
    EXPECT_NEAR(r.W, W1 + W2, 1e-12);
    EXPECT_LT((r.tau - tau).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((r.P - tau * F.inverse().transpose()).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(HyperfoamKernel, NearRepeatedRootsAndObjectiveRotation) {
    const std::vector<Component::HyperfoamTerm> terms{term(1.0, 2.0, 0.2),
                                                      term(0.4, 1.5, 0.0)};
    const double eps = 1e-10;
    Matrix3d F = Matrix3d::Identity();
    F(1, 1) = 1.0 + eps;
    F(2, 2) = 1.0 - eps;
    const auto base = hyperfoam_mat::evaluate(F, terms);
    ASSERT_TRUE(base.ok) << base.detail;
    const Matrix3d R = rotation_matrix(Vector3d(1.0, -2.0, 0.5), 0.7);
    const auto rotated = hyperfoam_mat::evaluate(R * F, terms);
    ASSERT_TRUE(rotated.ok) << rotated.detail;
    EXPECT_NEAR(rotated.W, base.W, 1e-12);
    EXPECT_LT((rotated.sigma - R * base.sigma * R.transpose()).cwiseAbs().maxCoeff(),
              1e-12);
    EXPECT_LT((rotated.P - R * base.P).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(HyperfoamKernel, EnergyDerivativeMatchesFirstPiolaDirection) {
    const std::vector<Component::HyperfoamTerm> terms{
        term(1.2, 1.5, 0.15), term(0.35, 4.0, 0.32)};
    const Matrix3d F = sample_deformation();
    const auto r = hyperfoam_mat::evaluate(F, terms);
    ASSERT_TRUE(r.ok) << r.detail;
    const Matrix3d H = rotation_matrix(Vector3d(2.0, 1.0, -0.5), 1.1)
                           .block<3, 3>(0, 0);
    const double directional = (r.P.cwiseProduct(H)).sum();
    double prev = 1e300;
    for (double h : {1e-4, 3e-5, 1e-5, 3e-6, 1e-6}) {
        const auto wp = hyperfoam_mat::evaluate(F + h * H, terms);
        const auto wm = hyperfoam_mat::evaluate(F - h * H, terms);
        ASSERT_TRUE(wp.ok && wm.ok);
        const double fd = (wp.W - wm.W) / (2.0 * h);
        const double err = std::abs(fd - directional);
        EXPECT_LT(err, 1e-6 * std::max(1.0, std::abs(directional))) << "h=" << h;
        EXPECT_LE(err, prev * 10.0 + 1e-12) << "h=" << h;
        prev = std::min(prev, err);
    }
    // Rigid rotation objectivity for general F.
    const Matrix3d R = rotation_matrix(Vector3d(-1.0, 0.3, 2.0), 1.3);
    const auto rr = hyperfoam_mat::evaluate(R * F, terms);
    ASSERT_TRUE(rr.ok);
    EXPECT_NEAR(rr.W, r.W, 1e-12);
    EXPECT_LT((rr.P - R * r.P).cwiseAbs().maxCoeff(), 1e-11);
    EXPECT_LT((rr.sigma - R * r.sigma * R.transpose()).cwiseAbs().maxCoeff(), 1e-11);
}

TEST(HyperfoamKernel, InitialModuliAndValidation) {
    const std::vector<Component::HyperfoamTerm> terms{term(1.0, 2.0, 0.2),
                                                      term(0.5, 4.0, 0.0)};
    double G0 = 0.0, K0 = 0.0;
    ASSERT_TRUE(hyperfoam_mat::initial_moduli(terms, &G0, &K0));
    EXPECT_NEAR(G0, 1.5, 1e-14);
    EXPECT_NEAR(K0, 2.0 * (1.0 * (1.0 / 3.0 + 1.0 / 3.0) +
                           0.5 * (1.0 / 3.0 + 0.0)), 1e-12);

    std::string why;
    EXPECT_FALSE(hyperfoam_mat::validate({}, &why));
    EXPECT_FALSE(hyperfoam_mat::validate({term(1.0, 0.0, 0.2)}, &why));
    EXPECT_FALSE(hyperfoam_mat::validate({term(1.0, 2.0, 0.5)}, &why));
    EXPECT_FALSE(hyperfoam_mat::validate({term(1.0, 2.0, -1.0)}, &why));
    EXPECT_FALSE(hyperfoam_mat::validate({term(-1.0, 2.0, 0.2)}, &why));
    EXPECT_FALSE(hyperfoam_mat::validate(
        {term(1.0, 2.0, 0.2), term(1.0, 2.0, 0.2), term(1.0, 2.0, 0.2)}, &why));
}

TEST(HyperfoamKernel, RejectsNonPositiveVolumeAndInvalidInput) {
    const std::vector<Component::HyperfoamTerm> terms{term(1.0, 2.0, 0.2)};
    Matrix3d reflection = Matrix3d::Identity();
    reflection(0, 0) = -1.0;
    const auto bad = hyperfoam_mat::evaluate(reflection, terms);
    EXPECT_FALSE(bad.ok);
    EXPECT_NE(bad.reason, nullptr);
    EXPECT_NE(std::string(bad.reason).find("non-positive"), std::string::npos);

    Matrix3d collapsed = Matrix3d::Zero();
    const auto singular = hyperfoam_mat::evaluate(collapsed, terms);
    EXPECT_FALSE(singular.ok);
    EXPECT_NE(singular.reason, nullptr);

    Matrix3d nanF = Matrix3d::Identity();
    nanF(0, 0) = std::numeric_limits<double>::quiet_NaN();
    const auto nonfinite = hyperfoam_mat::evaluate(nanF, terms);
    EXPECT_FALSE(nonfinite.ok);
    EXPECT_NE(nonfinite.reason, nullptr);

    const std::vector<Component::HyperfoamTerm> bad_terms{term(1.0, 0.0, 0.2)};
    EXPECT_FALSE(hyperfoam_mat::evaluate(Matrix3d::Identity(), bad_terms).ok);
}

TEST(HyperfoamKernel, LargeDistortionDoesNotMaskFailure) {
    // Over-stretched state may overflow; it must report failure, not clamp.
    Matrix3d F = Matrix3d::Identity();
    F(0, 0) = 1e200;
    const auto r = hyperfoam_mat::evaluate(F, {term(1.0, 4.0, 0.2)});
    EXPECT_FALSE(r.ok);
    EXPECT_NE(r.reason, nullptr);
}

TEST(HyperfoamKernel, SpatialTangentMatchesKirchhoffDirection) {
    const std::vector<Component::HyperfoamTerm> terms{
        term(1.0, 2.0, 0.2), term(0.3, -1.5, 0.25)};
    const Matrix3d R = rotation_matrix(Vector3d(0.4, -1.0, 0.7), 0.8);
    const Matrix3d F = R * sample_deformation();
    Eigen::Matrix<double, 6, 6> D;
    hyperfoam_mat::Result failure;
    ASSERT_TRUE(hyperfoam_mat::spatial_tangent(F, terms, &D, &failure))
        << failure.detail;
    const double scale = D.cwiseAbs().maxCoeff();
    EXPECT_LT((D - D.transpose()).cwiseAbs().maxCoeff(), 1e-8 * scale);

    // Independent symmetric strain direction (Voigt engineering shear).
    Eigen::Matrix<double, 6, 1> e;
    e << 0.3, -0.2, 0.15, 0.4, -0.25, 0.1;
    Matrix3d E;
    E << e(0), 0.5 * e(3), 0.5 * e(5),
         0.5 * e(3), e(1), 0.5 * e(4),
         0.5 * e(5), 0.5 * e(4), e(2);
    const double h = 1e-6;
    const auto rp = hyperfoam_mat::evaluate(
        (Matrix3d::Identity() + h * E) * F, terms);
    const auto rm = hyperfoam_mat::evaluate(
        (Matrix3d::Identity() - h * E) * F, terms);
    ASSERT_TRUE(rp.ok && rm.ok);
    const Matrix3d dtau = (rp.tau - rm.tau) / (2.0 * h * F.determinant());
    Eigen::Matrix<double, 6, 1> expected;
    expected << dtau(0, 0), dtau(1, 1), dtau(2, 2),
        dtau(0, 1), dtau(1, 2), dtau(0, 2);
    const Eigen::Matrix<double, 6, 1> actual = D * e;
    EXPECT_LT((actual - expected).cwiseAbs().maxCoeff(),
              1e-7 * expected.cwiseAbs().maxCoeff());
}

TEST(HyperfoamKernel, SmallAlphaAndNearRepeatedRootShearTangentMatchesStress) {
    auto check_tangent = [](const Matrix3d& F,
                            const std::vector<Component::HyperfoamTerm>& terms) {
        Eigen::Matrix<double, 6, 6> D;
        hyperfoam_mat::Result failure;
        ASSERT_TRUE(hyperfoam_mat::spatial_tangent(F, terms, &D, &failure))
            << failure.detail;
        Eigen::Matrix<double, 6, 1> e;
        e << 0.2, -0.1, 0.05, 0.4, -0.3, 0.25;
        Matrix3d E;
        E << e(0), 0.5 * e(3), 0.5 * e(5),
             0.5 * e(3), e(1), 0.5 * e(4),
             0.5 * e(5), 0.5 * e(4), e(2);
        const double h = 1e-6;
        const auto rp = hyperfoam_mat::evaluate(
            (Matrix3d::Identity() + h * E) * F, terms);
        const auto rm = hyperfoam_mat::evaluate(
            (Matrix3d::Identity() - h * E) * F, terms);
        ASSERT_TRUE(rp.ok && rm.ok);
        const Matrix3d dtau = (rp.tau - rm.tau) / (2.0 * h * F.determinant());
        Eigen::Matrix<double, 6, 1> expected;
        expected << dtau(0, 0), dtau(1, 1), dtau(2, 2),
            dtau(0, 1), dtau(1, 2), dtau(0, 2);
        const Eigen::Matrix<double, 6, 1> actual = D * e;
        EXPECT_LT((actual - expected).cwiseAbs().maxCoeff(),
                  1e-7 * expected.cwiseAbs().maxCoeff());
    };

    const Matrix3d Fsmall = (Eigen::Vector3d(1.1, 0.9, 1.0)).asDiagonal();
    const std::vector<Component::HyperfoamTerm> tiny_alpha{term(1.0, 1e-16, 0.2)};
    Eigen::Matrix<double, 6, 6> D;
    hyperfoam_mat::Result failure;
    ASSERT_TRUE(hyperfoam_mat::spatial_tangent(Fsmall, tiny_alpha, &D, &failure))
        << failure.detail;
    EXPECT_NEAR(D(3, 3), 1.02362324453, 1e-8);
    check_tangent(Fsmall, tiny_alpha);
    check_tangent(Fsmall, {term(1.0, 1e-10, 0.2)});

    // Ordinary exponent with root spacing just above the repeated-root threshold.
    Matrix3d Fnear = Matrix3d::Identity();
    Fnear(0, 0) = 1.0 + 1e-11;
    check_tangent(Fnear, {term(1.0, 1.5, 0.2)});

    // Minimal nonzero shear mode: check against the closed scalar derivative.
    const Matrix3d E3 = ([] {
        Matrix3d m = Matrix3d::Zero();
        m(0, 1) = m(1, 0) = 0.5;
        return m;
    })();
    const double h = 1e-6;
    const auto rp = hyperfoam_mat::evaluate(
        (Matrix3d::Identity() + h * E3) * Fsmall, tiny_alpha);
    const auto rm = hyperfoam_mat::evaluate(
        (Matrix3d::Identity() - h * E3) * Fsmall, tiny_alpha);
    ASSERT_TRUE(rp.ok && rm.ok);
    const double dtau01 =
        (rp.tau(0, 1) - rm.tau(0, 1)) / (2.0 * h * Fsmall.determinant());
    EXPECT_LT(std::abs(D(3, 3) - dtau01), 1e-7 * std::abs(dtau01));
}
