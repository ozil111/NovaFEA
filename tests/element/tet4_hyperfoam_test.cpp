// tests/element/tet4_hyperfoam_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "components/material_components.h"
#include "element/tet4/Tet4HyperfoamMaterial.h"
#include "element/tet4/Tet4TL.h"
#include "material/hyperfoam/HyperfoamKernel.h"

namespace {

using Eigen::Matrix3d;
using Eigen::Vector3d;

// Unit tetrahedron: node 0 = origin, nodes 1..3 = unit axes.
const double kCoords0[12] = {
    0.0, 0.0, 0.0,
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0};

Component::HyperfoamParams params_one() {
    Component::HyperfoamParams p;
    p.terms.push_back(Component::HyperfoamTerm{1.0, 2.0, 0.2});
    return p;
}

// Reference gradients G_a for the unit tetrahedron (same convention as Tet4).
void reference_gradients(double grad[4][3]) {
    // Same reference Jacobian convention as the element kernel:
    // T rows are X_i - X_4 for nodes i = 0..2 (node 3 is the fourth node).
    Matrix3d T;
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            T(i, d) = kCoords0[3 * i + d] - kCoords0[9 + d];
        }
    }
    const Matrix3d ti = T.inverse();
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) grad[i][d] = ti(d, i);
    }
    for (int d = 0; d < 3; ++d) grad[3][d] = -(grad[0][d] + grad[1][d] + grad[2][d]);
}

Matrix3d deformation_from_u(const double* u) {
    double grad[4][3];
    reference_gradients(grad);
    Matrix3d F = Matrix3d::Identity();
    for (int a = 0; a < 4; ++a) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                F(i, j) += u[3 * a + i] * grad[a][j];
            }
        }
    }
    return F;
}

// Affine displacement for a given constant deformation gradient.
void affine_u(const Matrix3d& F, double* u) {
    const Matrix3d H = F - Matrix3d::Identity();
    for (int a = 0; a < 4; ++a) {
        const Vector3d X(kCoords0[3 * a], kCoords0[3 * a + 1], kCoords0[3 * a + 2]);
        const Vector3d ua = H * X;
        u[3 * a] = ua(0);
        u[3 * a + 1] = ua(1);
        u[3 * a + 2] = ua(2);
    }
}

std::array<double, 12> evaluate_f(const std::array<double, 12>& u,
                                  const Component::HyperfoamParams& p) {
    const tet4_hyperfoam::HyperfoamMaterial model(p);
    const auto r = tet4_tl::compute_tet4_tl_element(
        kCoords0, u.data(), model, false);
    EXPECT_TRUE(r.eval_ok);
    std::array<double, 12> f{};
    for (int i = 0; i < 12; ++i) f[i] = r.f_int[i];
    return f;
}

Eigen::Matrix<double, 12, 12> evaluate_k(const std::array<double, 12>& u,
                                         const Component::HyperfoamParams& p) {
    const tet4_hyperfoam::HyperfoamMaterial model(p);
    const auto r = tet4_tl::compute_tet4_tl_element(
        kCoords0, u.data(), model, true);
    EXPECT_TRUE(r.eval_ok);
    EXPECT_TRUE(r.tangent_valid);
    Eigen::Matrix<double, 12, 12> K;
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) K(i, j) = r.ke[i * 12 + j];
    }
    return K;
}

double element_point_energy(const double* u,
                            const Component::HyperfoamParams& p) {
    const Matrix3d F = deformation_from_u(u);
    const auto mat = hyperfoam_mat::evaluate(F, p.terms);
    EXPECT_TRUE(mat.ok);
    return (1.0 / 6.0) * mat.W;
}

}  // namespace

TEST(Tet4Hyperfoam, AffineResponseMatchesMaterialPointAndNodalForce) {
    Matrix3d F;
    F << 0.8, 0.3, 0.0,
         0.0, 1.0, 0.0,
         0.0, 0.0, 1.0;
    std::array<double, 12> u{};
    affine_u(F, u.data());
    const auto params = params_one();
    const tet4_hyperfoam::HyperfoamMaterial model(params);
    const auto r = tet4_tl::compute_tet4_tl_element(
        kCoords0, u.data(), model, false);
    ASSERT_TRUE(r.eval_ok);
    EXPECT_FALSE(r.tangent_valid);

    const auto mat = hyperfoam_mat::evaluate(F, params.terms);
    ASSERT_TRUE(mat.ok);
    double grad[4][3];
    reference_gradients(grad);
    const double V0 = 1.0 / 6.0;
    for (int a = 0; a < 4; ++a) {
        for (int i = 0; i < 3; ++i) {
            double expected = 0.0;
            for (int j = 0; j < 3; ++j) expected += mat.P(i, j) * grad[a][j];
            EXPECT_NEAR(r.f_int[3 * a + i], V0 * expected, 1e-13);
        }
    }
    EXPECT_NEAR(r.trial.stress[0], mat.sigma(0, 0), 1e-13);
    EXPECT_NEAR(r.trial.stress[1], mat.sigma(1, 1), 1e-13);
    EXPECT_NEAR(r.trial.stress[2], mat.sigma(2, 2), 1e-13);
    EXPECT_NEAR(r.trial.stress[3], mat.sigma(0, 1), 1e-13);
    EXPECT_NEAR(r.trial.stress[4], mat.sigma(1, 2), 1e-13);
    EXPECT_NEAR(r.trial.stress[5], mat.sigma(0, 2), 1e-13);
    EXPECT_NEAR(r.trial.evol, F.determinant() / 6.0, 1e-13);
    EXPECT_TRUE(r.trial.initialized);

    // LE: 1/2 log b with engineering shear components.
    const Matrix3d b = F * F.transpose();
    const Eigen::SelfAdjointEigenSolver<Matrix3d> es(b);
    const Vector3d log_lam = 0.5 * es.eigenvalues().array().log().matrix();
    const Matrix3d le = es.eigenvectors() * log_lam.asDiagonal() * es.eigenvectors().transpose();
    EXPECT_NEAR(r.trial.le_strain[0], le(0, 0), 1e-12);
    EXPECT_NEAR(r.trial.le_strain[1], le(1, 1), 1e-12);
    EXPECT_NEAR(r.trial.le_strain[2], le(2, 2), 1e-12);
    EXPECT_NEAR(r.trial.le_strain[3], 2.0 * le(0, 1), 1e-12);
    EXPECT_NEAR(r.trial.le_strain[4], 2.0 * le(1, 2), 1e-12);
    EXPECT_NEAR(r.trial.le_strain[5], 2.0 * le(0, 2), 1e-12);

    // Equilibrium: zero resultant force and zero moment about the current config.
    Vector3d sum_f = Vector3d::Zero();
    Vector3d sum_m = Vector3d::Zero();
    for (int a = 0; a < 4; ++a) {
        const Vector3d fa(r.f_int[3 * a], r.f_int[3 * a + 1], r.f_int[3 * a + 2]);
        sum_f += fa;
        const Vector3d x(kCoords0[3 * a] + u[3 * a],
                         kCoords0[3 * a + 1] + u[3 * a + 1],
                         kCoords0[3 * a + 2] + u[3 * a + 2]);
        sum_m += x.cross(fa);
    }
    EXPECT_LT(sum_f.norm(), 1e-14);
    EXPECT_LT(sum_m.norm(), 1e-14);

    // V0 * W derivative along a random nodal direction equals f . du.
    const std::array<double, 12> du = {
        0.03, -0.02, 0.01, -0.04, 0.02, 0.05, 0.01, 0.03, -0.02, 0.02, -0.01, 0.04};
    double f_dot_du = 0.0;
    for (int i = 0; i < 12; ++i) f_dot_du += r.f_int[i] * du[i];
    const double h = 1e-6;
    std::array<double, 12> up = u, um = u;
    for (int i = 0; i < 12; ++i) { up[i] += h * du[i]; um[i] -= h * du[i]; }
    const double fd = (element_point_energy(up.data(), params) -
                       element_point_energy(um.data(), params)) / (2.0 * h);
    EXPECT_NEAR(fd, f_dot_du, 1e-6 * std::max(1.0, std::abs(f_dot_du)));
}

TEST(Tet4Hyperfoam, TangentMatchesInternalForceDirectionalDerivative) {
    Matrix3d F;
    F << 0.92, 0.17, -0.06,
         0.04, 1.08, 0.11,
        -0.03, 0.05, 0.97;
    std::array<double, 12> u{};
    affine_u(F, u.data());
    const auto params = params_one();
    const auto K = evaluate_k(u, params);

    // Raw K must be (nearly) symmetric for this hyperelastic material.
    const double asym = (K - K.transpose()).norm() / K.norm();
    EXPECT_LT(asym, 1e-4) << "relative asymmetry = " << asym;

    std::array<double, 12> du = {
        0.02, -0.01, 0.03, -0.03, 0.02, 0.01, 0.01, -0.02, 0.04, 0.03, 0.01, -0.02};
    Eigen::Matrix<double, 12, 1> du_vec;
    for (int i = 0; i < 12; ++i) du_vec(i) = du[i];
    const Eigen::Matrix<double, 12, 1> k_du = K * du_vec;

    const auto f0 = evaluate_f(u, params);
    for (double h : {1e-4, 3e-5, 1e-5, 3e-6, 1e-6}) {
        std::array<double, 12> up = u, um = u;
        for (int i = 0; i < 12; ++i) { up[i] += h * du[i]; um[i] -= h * du[i]; }
        const auto fp = evaluate_f(up, params);
        const auto fm = evaluate_f(um, params);
        double err = 0.0, scale = 0.0;
        for (int i = 0; i < 12; ++i) {
            const double fd = (fp[i] - fm[i]) / (2.0 * h);
            err = std::max(err, std::abs(k_du(i) - fd));
            scale = std::max(scale, std::abs(fd));
        }
        EXPECT_LT(err, 1e-4 * std::max(1.0, scale)) << "h=" << h;
    }
    // Translation is a zero mode of the internal-force tangent.
    Eigen::Matrix<double, 12, 1> t;
    for (int a = 0; a < 4; ++a) {
        t(3 * a) = 0.3;
        t(3 * a + 1) = -0.5;
        t(3 * a + 2) = 0.7;
    }
    EXPECT_LT((K * t).cwiseAbs().maxCoeff(), 1e-8);
    (void)f0;
}

TEST(Tet4Hyperfoam, ShearComponentMappingAndParamVariants) {
    const Component::HyperfoamParams params_one_v = params_one();
    Component::HyperfoamParams params_n2;
    params_n2.terms.push_back(Component::HyperfoamTerm{1.0, 2.0, 0.1});
    params_n2.terms.push_back(Component::HyperfoamTerm{0.5, 4.0, 0.35});

    struct ShearCase { int row; int col; double gamma; };
    for (const auto& c : {ShearCase{0, 1, 0.5}, ShearCase{0, 2, 0.3},
                          ShearCase{1, 2, 0.5}}) {
        Matrix3d F = Matrix3d::Identity();
        F(c.row, c.col) = c.gamma;
        std::array<double, 12> u{};
        affine_u(F, u.data());
        const tet4_hyperfoam::HyperfoamMaterial model(params_one_v);
        const auto r = tet4_tl::compute_tet4_tl_element(
            kCoords0, u.data(), model, false);
        ASSERT_TRUE(r.eval_ok);
        const Matrix3d b = F * F.transpose();
        const Eigen::SelfAdjointEigenSolver<Matrix3d> es(b);
        const Vector3d log_lam = 0.5 * es.eigenvalues().array().log().matrix();
        const Matrix3d le =
            es.eigenvectors() * log_lam.asDiagonal() * es.eigenvectors().transpose();
        const int engineering_index = (c.row == 0 && c.col == 1) ? 3
                                    : (c.row == 1 && c.col == 2) ? 4
                                                                 : 5;
        EXPECT_NEAR(r.trial.le_strain[engineering_index],
                    2.0 * le(c.row, c.col), 1e-12)
            << "shear " << c.row + 1 << c.col + 1 << " gamma=" << c.gamma;
    }

    for (const auto& params : {params_one_v, params_n2}) {
        Matrix3d F;
        F << 0.8, 0.3, 0.0,
             0.0, 1.0, 0.0,
             0.0, 0.0, 1.0;
        std::array<double, 12> u{};
        affine_u(F, u.data());
        const tet4_hyperfoam::HyperfoamMaterial model(params);
        const auto r = tet4_tl::compute_tet4_tl_element(
            kCoords0, u.data(), model, false);
        ASSERT_TRUE(r.eval_ok);
        const auto mat = hyperfoam_mat::evaluate(F, params.terms);
        ASSERT_TRUE(mat.ok);
        EXPECT_NEAR(r.trial.evol, F.determinant() / 6.0, 1e-13);
        for (int i = 0; i < 3; ++i) {
            EXPECT_NEAR(r.trial.stress[i], mat.sigma(i, i), 1e-12);
        }
    }
}

TEST(Tet4Hyperfoam, NonPositiveVolumeFailsAndNextTrialIsIndependent) {
    const auto params = params_one();
    std::array<double, 12> u{};
    Matrix3d F;
    F << 0.8, 0.3, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0;
    affine_u(F, u.data());
    std::array<double, 12> bad = u;
    // X node x-displacement = -2 makes F = diag(-1,1,1), J = -1 < 0.
    bad[3] = -2.0;
    const tet4_hyperfoam::HyperfoamMaterial model(params);
    const auto failed = tet4_tl::compute_tet4_tl_element(
        kCoords0, bad.data(), model, true);
    EXPECT_FALSE(failed.eval_ok);
    EXPECT_TRUE(failed.evaluation_failure.failed);
    EXPECT_EQ(failed.evaluation_failure.kind,
              element::ElementFailureKind::Material);
    EXPECT_EQ(failed.evaluation_failure.configuration,
              element::Configuration::TrialEndpoint);
    EXPECT_FALSE(failed.evaluation_failure.fatal());

    // Rejecting the trial must not leave perturbed state behind: the accepted
    // trial recomputes to the same result.
    const auto good1 = tet4_tl::compute_tet4_tl_element(
        kCoords0, u.data(), model, true);
    const auto good2 = tet4_tl::compute_tet4_tl_element(
        kCoords0, u.data(), model, true);
    ASSERT_TRUE(good1.eval_ok);
    ASSERT_TRUE(good2.eval_ok);
    for (int i = 0; i < 12; ++i) {
        EXPECT_NEAR(good1.f_int[i], good2.f_int[i], 0.0);
        for (int j = 0; j < 12; ++j) {
            EXPECT_NEAR(good1.ke[i * 12 + j], good2.ke[i * 12 + j], 0.0);
        }
    }
    for (int c = 0; c < 6; ++c) {
        EXPECT_NEAR(good1.trial.stress[c], good2.trial.stress[c], 0.0);
    }
}
