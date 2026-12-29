/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "element/c3d8r/C3D8RGeometry.h"

namespace {

using c3d8r_geometry::Mat83;
using c3d8r_geometry::Mat2424;
using c3d8r_geometry::Matrix3d;
using c3d8r_geometry::Vec24;

constexpr double kWarpedNodes[24] = {
    0, 0, 0,  1, 0, 0,  1.15, 1, 0,  0, 1, 0,
    0, 0, 1,  1, 0, 1,  1.18, 1.05, 1,  0, 1.02, 0.96,
};

Mat83 to_coords(const double* raw) {
    Mat83 x;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) x(a, i) = raw[3 * a + i];
    }
    return x;
}

}  // namespace

TEST(C3D8RGeometry, CurrentVolumeGradientAndHessianMatchFiniteDifferences) {
    const Mat83 X = to_coords(kWarpedNodes);
    c3d8r_geometry::CurrentVolume base;
    c3d8r_geometry::current_volume_geometry(X, base);
    ASSERT_GT(base.volume, 0.0);
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            EXPECT_NEAR(base.volume_gradient(a, i),
                        base.grad_volume(a, i) / base.volume, 1e-13);
        }
    }

    Mat2424 hessian;
    c3d8r_geometry::volume_hessian(X, hessian);
    const double h = 1e-5;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            Mat83 Xp = X, Xm = X;
            Xp(a, i) += h;
            Xm(a, i) -= h;
            c3d8r_geometry::CurrentVolume vp, vm;
            c3d8r_geometry::current_volume_geometry(Xp, vp);
            c3d8r_geometry::current_volume_geometry(Xm, vm);
            const double dv = (vp.volume - vm.volume) / (2.0 * h);
            EXPECT_NEAR(base.grad_volume(a, i), dv, 1e-8)
                << "node " << a + 1 << " component " << i + 1;
            for (int b = 0; b < 8; ++b) {
                for (int j = 0; j < 3; ++j) {
                    const double dh =
                        (vp.grad_volume(b, j) - vm.grad_volume(b, j)) / (2.0 * h);
                    EXPECT_NEAR(hessian(3 * a + i, 3 * b + j), dh, 1e-7)
                        << "H(" << a + 1 << "," << b + 1 << ")";
                }
            }
        }
    }
}

TEST(C3D8RGeometry, VolumeDeltaMatchesCurrentVolumeRatio) {
    const Mat83 x0 = to_coords(kWarpedNodes);
    Mat83 bii_0;
    double vol_0 = 0.0;
    c3d8r_geometry::calc_bbar_matrix(x0, bii_0, vol_0);

    Vec24 u;
    for (int a = 0; a < 8; ++a) {
        u(3 * a + 0) = 0.02 * a - 0.03 * (a % 3);
        u(3 * a + 1) = -0.015 * a + 0.01 * (a % 2);
        u(3 * a + 2) = 0.01 * (7 - a);
    }
    Mat83 x = x0;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) x(a, i) += u(3 * a + i);
    }
    c3d8r_geometry::CurrentVolume current;
    c3d8r_geometry::current_volume_geometry(x, current);
    const double delta = c3d8r_geometry::current_volume_delta(x0, u, vol_0);
    EXPECT_NEAR(delta, current.volume / vol_0 - 1.0, 1e-12);
}

TEST(C3D8RGeometry, AffineDeformationRecoversMeanAndVolumeCorrectedGradients) {
    const Mat83 x0 = to_coords(kWarpedNodes);
    Mat83 bii_0;
    double vol_0 = 0.0;
    c3d8r_geometry::calc_bbar_matrix(x0, bii_0, vol_0);

    Matrix3d A;
    A << 1.03, 0.04, -0.02,
         0.01, 0.98, 0.03,
        -0.01, 0.02, 1.02;
    Mat83 x = x0;
    Vec24 u;
    for (int a = 0; a < 8; ++a) {
        const Eigen::Vector3d xa = x0.row(a).transpose();
        const Eigen::Vector3d moved = A * xa;
        for (int i = 0; i < 3; ++i) {
            x(a, i) = moved(i);
            u(3 * a + i) = moved(i) - xa(i);
        }
    }

    const Matrix3d f_bar = c3d8r_geometry::mean_deformation_gradient(bii_0, u);
    EXPECT_LT((f_bar - A).cwiseAbs().maxCoeff(), 1e-12);

    double det_fbar = 0.0;
    Matrix3d f_bar_inv;
    c3d8r_geometry::jacobian_inverse(f_bar, det_fbar, f_bar_inv);
    const Mat83 g = c3d8r_geometry::deviatoric_gradient(bii_0, f_bar_inv);
    EXPECT_LT((g * f_bar - bii_0).cwiseAbs().maxCoeff(), 1e-13);

    c3d8r_geometry::CurrentVolume current;
    c3d8r_geometry::current_volume_geometry(x, current);
    const double j_vol = current.volume / vol_0;
    EXPECT_NEAR(j_vol, A.determinant(), 1e-12);
    const Matrix3d f_star =
        c3d8r_geometry::volume_corrected_deformation(f_bar, j_vol, det_fbar);
    EXPECT_LT((f_star - A).cwiseAbs().maxCoeff(), 1e-12);
}
