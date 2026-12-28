/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "material/mat102/ReducedPolynomialKernel.h"

namespace {

using Eigen::Matrix3d;

Matrix3d sample_deformation() {
    Matrix3d F;
    F << 0.92, 0.17, -0.06,
         0.04, 1.08, 0.11,
        -0.03, 0.05, 0.97;
    return F;
}

}  // namespace

TEST(ReducedPolynomialKernel, SpatialTangentMatchesKirchhoffDirection) {
    mat102_rpoly::Scalars m{};
    m.c10 = 0.457;
    m.c20 = 0.12;
    m.d1 = 0.022;
    m.d2 = 0.003;

    const Matrix3d F = sample_deformation();
    const double J = F.determinant();
    const mat102_rpoly::SpatialState state =
        mat102_rpoly::spatial_state(F, J, J, J - 1.0, m);
    const Eigen::Matrix<double, 6, 6> D =
        mat102_rpoly::spatial_tangent(state);
    const double scale = D.cwiseAbs().maxCoeff();
    EXPECT_LT((D - D.transpose()).cwiseAbs().maxCoeff(), 1e-12 * scale);

    Eigen::Matrix<double, 6, 1> e;
    e << 0.25, -0.15, 0.3, 0.35, -0.2, 0.12;
    Matrix3d E;
    E << e(0), 0.5 * e(3), 0.5 * e(5),
         0.5 * e(3), e(1), 0.5 * e(4),
         0.5 * e(5), 0.5 * e(4), e(2);
    const double h = 1e-6;
    const Matrix3d Fp = (Matrix3d::Identity() + h * E) * F;
    const Matrix3d Fm = (Matrix3d::Identity() - h * E) * F;
    const mat102_rpoly::SpatialState sp = mat102_rpoly::spatial_state(
        Fp, Fp.determinant(), Fp.determinant(), Fp.determinant() - 1.0, m);
    const mat102_rpoly::SpatialState sm = mat102_rpoly::spatial_state(
        Fm, Fm.determinant(), Fm.determinant(), Fm.determinant() - 1.0, m);
    const Matrix3d dtau = (sp.tau - sm.tau) / (2.0 * h * J);
    Eigen::Matrix<double, 6, 1> expected;
    expected << dtau(0, 0), dtau(1, 1), dtau(2, 2),
        dtau(0, 1), dtau(1, 2), dtau(0, 2);
    const Eigen::Matrix<double, 6, 1> actual = D * e;
    EXPECT_LT((actual - expected).cwiseAbs().maxCoeff(),
              1e-8 * expected.cwiseAbs().maxCoeff());
}
