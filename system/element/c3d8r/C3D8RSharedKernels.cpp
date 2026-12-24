// C3D8RSharedKernels.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * C3D8R 超弹 (HYPER53) 共享几何/线代/EAS/稳定化例程实现。
 * 逐函数对应 Fortran 例程，与 C3D8RLargeDeformation.cpp 匿名命名空间内的
 * 同源移植保持数值一致（含 kUseExactStrain/kUseExactStrainState/
 * kUseExactMatVariation = true 的精确递推开关）。
 */

#include "C3D8RSharedKernels.h"

#include "C3D8RLGConstants.h"
#include "element/ElementGeometryCheck.h"
#include "element/hex8/Hex8Geometry.h"

#include <algorithm>
#include <cmath>

namespace c3d8r_hyper_shared {

using Eigen::Matrix3d;
using Eigen::Matrix;
using Eigen::Matrix4d;

double det3(const Matrix3d& J) {
    return J(0, 0) * (J(1, 1) * J(2, 2) - J(1, 2) * J(2, 1))
         - J(0, 1) * (J(1, 0) * J(2, 2) - J(1, 2) * J(2, 0))
         + J(0, 2) * (J(1, 0) * J(2, 1) - J(1, 1) * J(2, 0));
}

// Fortran JACOBIAN_INVERSE
void jacobian_inverse(const Matrix3d& J, double& detj, Matrix3d& Jinv) {
    detj = det3(J);
    const double hadamard = J.col(0).norm() * J.col(1).norm() * J.col(2).norm();
    if (!std::isfinite(detj) || !std::isfinite(hadamard) ||
        !(std::abs(detj) > element::geometry_check::kMinRelDet * hadamard)) {
        Jinv.setZero();
        return;
    }
    const double d = detj;
    Jinv(0, 0) = (J(1, 1) * J(2, 2) - J(1, 2) * J(2, 1)) / d;
    Jinv(0, 1) = (J(0, 2) * J(2, 1) - J(0, 1) * J(2, 2)) / d;
    Jinv(0, 2) = (J(0, 1) * J(1, 2) - J(0, 2) * J(1, 1)) / d;
    Jinv(1, 0) = (J(1, 2) * J(2, 0) - J(1, 0) * J(2, 2)) / d;
    Jinv(1, 1) = (J(0, 0) * J(2, 2) - J(0, 2) * J(2, 0)) / d;
    Jinv(1, 2) = (J(0, 2) * J(1, 0) - J(0, 0) * J(1, 2)) / d;
    Jinv(2, 0) = (J(1, 0) * J(2, 1) - J(1, 1) * J(2, 0)) / d;
    Jinv(2, 1) = (J(0, 1) * J(2, 0) - J(0, 0) * J(2, 1)) / d;
    Jinv(2, 2) = (J(0, 0) * J(1, 1) - J(0, 1) * J(1, 0)) / d;
}

// Fortran JACOBIAN_CENTER: J(i,j) = dX_i/dxi_j (shared hex8 shape derivatives)
Matrix3d jacobian_center(const Mat83& coords) {
    double dxi[8], deta[8], dzeta[8];
    element::hex8::shape_derivatives(0.0, 0.0, 0.0, dxi, deta, dzeta);
    Matrix3d t = Matrix3d::Zero();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            t(i, 0) += coords(a, i) * dxi[a];
            t(i, 1) += coords(a, i) * deta[a];
            t(i, 2) += coords(a, i) * dzeta[a];
        }
    }
    return t;
}

// Fortran JACOBIAN_AT_POINT
void jacobian_at_point(double xi, double eta, double zeta,
                       const Mat83& X, Matrix3d& JAC, double& detj) {
    double dxi[8], deta[8], dzeta[8];
    element::hex8::shape_derivatives(xi, eta, zeta, dxi, deta, dzeta);
    JAC.setZero();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            JAC(i, 0) += dxi[a] * X(a, i);
            JAC(i, 1) += deta[a] * X(a, i);
            JAC(i, 2) += dzeta[a] * X(a, i);
        }
    }
    detj = det3(JAC);
}

// Fortran CALC_VOL_BBAR
double calc_vol_bbar(const double* b1i, const double* x8) {
    double v = 0.0;
    for (int i = 0; i < 8; ++i) v += x8[i] * b1i[i];
    return v;
}

// Fortran CALC_B_BAR
void calc_b_bar_col(double* out8, const double* y, const double* z) {
    out8[0] = -(y[1] * (z[2] + z[3] - z[4] - z[5]) + y[2] * (-z[1] + z[3])
        + y[3] * (-z[1] - z[2] + z[4] + z[7]) + y[4] * (z[1] - z[3] + z[5] - z[7])
        + y[5] * (z[1] - z[4]) + y[7] * (-z[3] + z[4])) / 12.0;
    out8[1] = (y[0] * (z[2] + z[3] - z[4] - z[5]) + y[2] * (-z[0] - z[3] + z[5] + z[6])
        + y[3] * (-z[0] + z[2]) + y[4] * (z[0] - z[5])
        + y[5] * (z[0] - z[2] + z[4] - z[6]) + y[6] * (-z[2] + z[5])) / 12.0;
    out8[2] = -(y[0] * (z[1] - z[3]) + y[1] * (-z[0] - z[3] + z[5] + z[6])
        + y[3] * (z[0] + z[1] - z[6] - z[7]) + y[5] * (-z[1] + z[6])
        + y[6] * (-z[1] + z[3] - z[5] + z[7]) + y[7] * (z[3] - z[6])) / 12.0;
    out8[3] = -(y[0] * (z[1] + z[2] - z[4] - z[7]) + y[1] * (-z[0] + z[2])
        + y[2] * (-z[0] - z[1] + z[6] + z[7]) + y[4] * (z[0] - z[7])
        + y[6] * (-z[2] + z[7]) + y[7] * (z[0] - z[2] + z[4] - z[6])) / 12.0;
    out8[4] = (y[0] * (z[1] - z[3] + z[5] - z[7]) + y[1] * (-z[0] + z[5])
        + y[3] * (z[0] - z[7]) + y[5] * (-z[0] - z[1] + z[6] + z[7])
        + y[6] * (-z[5] + z[7]) + y[7] * (z[0] + z[3] - z[5] - z[6])) / 12.0;
    out8[5] = (y[0] * (z[1] - z[4]) + y[1] * (-z[0] + z[2] - z[4] + z[6])
        + y[2] * (-z[1] + z[6]) + y[4] * (z[0] + z[1] - z[6] - z[7])
        + y[6] * (-z[1] - z[2] + z[4] + z[7]) + y[7] * (z[4] - z[6])) / 12.0;
    out8[6] = (y[1] * (z[2] - z[5]) + y[2] * (-z[1] + z[3] - z[5] + z[7])
        + y[3] * (-z[2] + z[7]) + y[4] * (z[5] - z[7])
        + y[5] * (z[1] + z[2] - z[4] - z[7]) + y[7] * (-z[2] - z[3] + z[4] + z[5])) / 12.0;
    out8[7] = -(y[0] * (z[3] - z[4]) + y[2] * (-z[3] + z[6])
        + y[3] * (-z[0] + z[2] - z[4] + z[6]) + y[4] * (z[0] + z[3] - z[5] - z[6])
        + y[5] * (z[4] - z[6]) + y[6] * (-z[2] - z[3] + z[4] + z[5])) / 12.0;
}

// 归一化 B-bar（列 j = CALC_B_BAR 循环移位 / V）
void calc_bbar_matrix(const Mat83& X, Mat83& bii, double& vol) {
    double raw[3][8];
    double xc[3][8];
    for (int a = 0; a < 8; ++a) {
        xc[0][a] = X(a, 0);
        xc[1][a] = X(a, 1);
        xc[2][a] = X(a, 2);
    }
    calc_b_bar_col(raw[0], xc[1], xc[2]);
    calc_b_bar_col(raw[1], xc[2], xc[0]);
    calc_b_bar_col(raw[2], xc[0], xc[1]);
    vol = calc_vol_bbar(raw[0], xc[0]);
    for (int a = 0; a < 8; ++a) {
        for (int j = 0; j < 3; ++j) {
            bii(a, j) = raw[j][a] / vol;
        }
    }
}

// Fortran HOURGLASS_SHAPE_VECTORS
void hourglass_shape_vectors(const Mat83& bii, const Mat83& coords, Mat84& gammas) {
    gammas.setZero();
    for (int i = 0; i < 4; ++i) {
        double h_dot_x[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < 8; ++a) {
            for (int c = 0; c < 3; ++c) {
                h_dot_x[c] += c3d8r_lg::kHVectors[i][a] * coords(a, c);
            }
        }
        for (int a = 0; a < 8; ++a) {
            const double h_dot_b = h_dot_x[0] * bii(a, 0)
                                 + h_dot_x[1] * bii(a, 1)
                                 + h_dot_x[2] * bii(a, 2);
            gammas(a, i) = c3d8r_lg::kOneOverEight * (c3d8r_lg::kHVectors[i][a] - h_dot_b);
        }
    }
}

// Fortran CALC_DDSDDE
void calc_dmat(Mat66& D, double E, double nu) {
    const double c1 = E / (1.0 + nu) / (1.0 - 2.0 * nu);
    const double c2 = E / (2.0 * (1.0 + nu));
    D.setZero();
    D(0, 0) = c1 * (1.0 - nu); D(0, 1) = c1 * nu; D(0, 2) = c1 * nu;
    D(1, 0) = c1 * nu; D(1, 1) = c1 * (1.0 - nu); D(1, 2) = c1 * nu;
    D(2, 0) = c1 * nu; D(2, 1) = c1 * nu; D(2, 2) = c1 * (1.0 - nu);
    D(3, 3) = c2; D(4, 4) = c2; D(5, 5) = c2;
}

// Fortran POLAR_DECOMP_FOR_J0HINV（USE_DIAGONAL_J0_INV=TRUE -> R=I）
void polar_decomp_for_j0hinv(const Matrix3d& J0T, Matrix3d& R, Matrix3d& U_diag_inv) {
    constexpr double kSmallRel = 1.0e-20;
    double s2[3];
    for (int i = 0; i < 3; ++i) {
        s2[i] = J0T(i, 0) * J0T(i, 0) + J0T(i, 1) * J0T(i, 1)
              + J0T(i, 2) * J0T(i, 2);
    }
    const double smax2 = std::max({s2[0], s2[1], s2[2]});
    const double floor2 = kSmallRel * smax2;
    U_diag_inv.setZero();
    if (smax2 > 0.0) {
        for (int i = 0; i < 3; ++i) {
            const double jn = std::sqrt(std::max(s2[i], floor2));
            U_diag_inv(i, i) = 1.0 / jn;
        }
    }
    R.setIdentity();
}

// Fortran ROT_DMTX
void rot_dmtx(const Mat66& D, const Matrix3d& J0Inv, double rj, Mat66& Drot) {
    const double j11 = J0Inv(0, 0), j12 = J0Inv(0, 1), j13 = J0Inv(0, 2);
    const double j21 = J0Inv(1, 0), j22 = J0Inv(1, 1), j23 = J0Inv(1, 2);
    const double j31 = J0Inv(2, 0), j32 = J0Inv(2, 1), j33 = J0Inv(2, 2);
    Mat66 T = Mat66::Zero();
    // Voigt 顺序 11,22,33,12,23,13
    T(0, 0) = j11 * j11; T(0, 1) = j12 * j12; T(0, 2) = j13 * j13;
    T(0, 3) = 2.0 * j11 * j12; T(0, 4) = 2.0 * j12 * j13; T(0, 5) = 2.0 * j11 * j13;
    T(1, 0) = j21 * j21; T(1, 1) = j22 * j22; T(1, 2) = j23 * j23;
    T(1, 3) = 2.0 * j21 * j22; T(1, 4) = 2.0 * j22 * j23; T(1, 5) = 2.0 * j21 * j23;
    T(2, 0) = j31 * j31; T(2, 1) = j32 * j32; T(2, 2) = j33 * j33;
    T(2, 3) = 2.0 * j31 * j32; T(2, 4) = 2.0 * j32 * j33; T(2, 5) = 2.0 * j31 * j33;
    T(3, 0) = j11 * j21; T(3, 1) = j12 * j22; T(3, 2) = j13 * j23;
    T(3, 3) = j11 * j22 + j12 * j21; T(3, 4) = j12 * j23 + j13 * j22; T(3, 5) = j11 * j23 + j13 * j21;
    T(4, 0) = j21 * j31; T(4, 1) = j22 * j32; T(4, 2) = j23 * j33;
    T(4, 3) = j21 * j32 + j22 * j31; T(4, 4) = j22 * j33 + j23 * j32; T(4, 5) = j21 * j33 + j23 * j31;
    T(5, 0) = j11 * j31; T(5, 1) = j12 * j32; T(5, 2) = j13 * j33;
    T(5, 3) = j11 * j32 + j12 * j31; T(5, 4) = j12 * j33 + j13 * j32; T(5, 5) = j11 * j33 + j13 * j31;
    Drot = rj * (T.transpose() * (D * T));
}

// Fortran GET_CMTXH
void get_cmtxh(const Mat66& D, const Matrix3d& fjac, double detj,
               Mat66& cmtxh, Matrix3d& hat_j0_inv, double& rj) {
    Matrix3d R, U_diag_inv;
    polar_decomp_for_j0hinv(fjac.transpose(), R, U_diag_inv);
    hat_j0_inv = R * U_diag_inv;
    rj = detj * det3(hat_j0_inv);
    rot_dmtx(D, hat_j0_inv, rj, cmtxh);
}

// Fortran CALC_K_MATRICES
void calc_k_matrices(const Mat66& c_tilde, double vol, double geom_k_scale,
                     Eigen::Matrix<double, 3, 3> Kmat[4][4],
                     Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                     Mat66& Kaa) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) Kmat[i][j].setZero();
        K_alpha_u[i].setZero();
    }
    Kaa.setZero();
    const Mat66& C = c_tilde;

    const double factor_K123 = (8.0 / 3.0) * geom_k_scale;
    const double factor_K4 = (8.0 / 9.0) * geom_k_scale;
    const double factor_Kau = (8.0 / 3.0) * geom_k_scale;

    // K^11
    Kmat[0][0](0, 0) = factor_K123 * C(0, 0);
    Kmat[0][0](0, 2) = factor_K123 * C(0, 5);
    Kmat[0][0](1, 1) = factor_K123 * C(1, 1);
    Kmat[0][0](1, 2) = factor_K123 * C(1, 4);
    Kmat[0][0](2, 0) = factor_K123 * C(5, 0);
    Kmat[0][0](2, 1) = factor_K123 * C(4, 1);
    Kmat[0][0](2, 2) = factor_K123 * (C(4, 4) + C(5, 5));
    // K^22
    Kmat[1][1](0, 0) = factor_K123 * C(0, 0);
    Kmat[1][1](0, 1) = factor_K123 * C(0, 3);
    Kmat[1][1](1, 0) = factor_K123 * C(3, 0);
    Kmat[1][1](1, 1) = factor_K123 * (C(4, 4) + C(3, 3));
    Kmat[1][1](1, 2) = factor_K123 * C(4, 2);
    Kmat[1][1](2, 1) = factor_K123 * C(2, 4);
    Kmat[1][1](2, 2) = factor_K123 * C(2, 2);
    // K^33
    Kmat[2][2](0, 0) = factor_K123 * (C(5, 5) + C(3, 3));
    Kmat[2][2](0, 1) = factor_K123 * C(3, 1);
    Kmat[2][2](0, 2) = factor_K123 * C(5, 2);
    Kmat[2][2](1, 0) = factor_K123 * C(1, 3);
    Kmat[2][2](1, 1) = factor_K123 * C(1, 1);
    Kmat[2][2](2, 0) = factor_K123 * C(2, 5);
    Kmat[2][2](2, 2) = factor_K123 * C(2, 2);
    // K^44
    Kmat[3][3](0, 0) = factor_K4 * C(0, 0);
    Kmat[3][3](1, 1) = factor_K4 * C(1, 1);
    Kmat[3][3](2, 2) = factor_K4 * C(2, 2);
    // K^12
    Kmat[0][1](1, 1) = factor_K123 * C(1, 4);
    Kmat[0][1](1, 2) = factor_K123 * C(1, 2);
    Kmat[0][1](2, 1) = factor_K123 * C(4, 4);
    Kmat[0][1](2, 2) = factor_K123 * C(4, 2);
    // K^13
    Kmat[0][2](0, 0) = factor_K123 * C(0, 5);
    Kmat[0][2](0, 2) = factor_K123 * C(0, 2);
    Kmat[0][2](2, 0) = factor_K123 * C(5, 5);
    Kmat[0][2](2, 2) = factor_K123 * C(5, 2);
    // K^21
    Kmat[1][0](1, 1) = factor_K123 * C(4, 1);
    Kmat[1][0](1, 2) = factor_K123 * C(4, 4);
    Kmat[1][0](2, 1) = factor_K123 * C(2, 1);
    Kmat[1][0](2, 2) = factor_K123 * C(2, 4);
    // K^23
    Kmat[1][2](0, 0) = factor_K123 * C(0, 3);
    Kmat[1][2](0, 1) = factor_K123 * C(0, 1);
    Kmat[1][2](1, 0) = factor_K123 * C(3, 3);
    Kmat[1][2](1, 1) = factor_K123 * C(3, 1);
    // K^31
    Kmat[2][0](0, 0) = factor_K123 * C(5, 0);
    Kmat[2][0](0, 2) = factor_K123 * C(5, 5);
    Kmat[2][0](2, 0) = factor_K123 * C(2, 0);
    Kmat[2][0](2, 2) = factor_K123 * C(2, 5);
    // K^32
    Kmat[2][1](0, 0) = factor_K123 * C(3, 0);
    Kmat[2][1](0, 1) = factor_K123 * C(3, 3);
    Kmat[2][1](1, 0) = factor_K123 * C(1, 0);
    Kmat[2][1](1, 1) = factor_K123 * C(1, 3);
    // K_alpha_u
    K_alpha_u[0](0, 1) = factor_Kau * C(0, 1);
    K_alpha_u[0](0, 2) = factor_Kau * C(0, 4);
    K_alpha_u[0](1, 0) = factor_Kau * C(1, 0);
    K_alpha_u[0](1, 2) = factor_Kau * C(1, 5);
    K_alpha_u[1](0, 1) = factor_Kau * C(0, 4);
    K_alpha_u[1](0, 2) = factor_Kau * C(0, 2);
    K_alpha_u[1](2, 0) = factor_Kau * C(2, 0);
    K_alpha_u[1](2, 1) = factor_Kau * C(2, 3);
    K_alpha_u[2](1, 0) = factor_Kau * C(1, 5);
    K_alpha_u[2](1, 2) = factor_Kau * C(1, 2);
    K_alpha_u[2](2, 0) = factor_Kau * C(2, 3);
    K_alpha_u[2](2, 1) = factor_Kau * C(2, 1);
    const double H43 = C(0, 2) + C(1, 2) + C(2, 2);
    const double H51 = C(0, 0) + C(1, 0) + C(2, 0);
    const double H62 = C(0, 1) + C(1, 1) + C(2, 1);
    K_alpha_u[3](3, 2) = factor_K4 * H43;
    K_alpha_u[3](4, 0) = factor_K4 * H51;
    K_alpha_u[3](5, 1) = factor_K4 * H62;
    // K_alpha_alpha (对角)
    const double H = C(0, 0) + C(1, 1) + C(2, 2)
        + 2.0 * (C(0, 1) + C(1, 2) + C(0, 2));
    Kaa(0, 0) = factor_Kau * C(0, 0);
    Kaa(1, 1) = factor_Kau * C(1, 1);
    Kaa(2, 2) = factor_Kau * C(2, 2);
    Kaa(3, 3) = factor_Kau * H / 3.0;
    Kaa(4, 4) = factor_Kau * H / 3.0;
    Kaa(5, 5) = factor_Kau * H / 3.0;
}

// Fortran INVERT_6X6_FULL
void invert_6x6_full(const Mat66& A, Mat66& Ainv) {
    Mat66 work = A;
    Ainv.setIdentity();
    const double tol = 1.0e-20 * A.cwiseAbs().maxCoeff();
    for (int k = 0; k < 6; ++k) {
        double pivot = std::abs(work(k, k));
        int p = k;
        for (int i = k + 1; i < 6; ++i) {
            if (std::abs(work(i, k)) > pivot) {
                pivot = std::abs(work(i, k));
                p = i;
            }
        }
        if (!std::isfinite(pivot) || !(pivot > tol)) {
            Ainv.setZero();
            return;
        }
        if (p != k) {
            work.row(p).swap(work.row(k));
            Ainv.row(p).swap(Ainv.row(k));
        }
        const double factor = 1.0 / work(k, k);
        work.row(k) *= factor;
        Ainv.row(k) *= factor;
        for (int i = 0; i < 6; ++i) {
            if (i == k) continue;
            const double f = work(i, k);
            work.row(i) -= f * work.row(k);
            Ainv.row(i) -= f * Ainv.row(k);
        }
    }
}

// Fortran INVERT_6X6_DIAGONAL
void invert_6x6_diagonal(const Mat66& A, Mat66& Ainv) {
    Ainv.setZero();
    const double tol = 1.0e-20 * A.diagonal().cwiseAbs().maxCoeff();
    for (int i = 0; i < 6; ++i) {
        const double v = std::abs(A(i, i));
        if (!std::isfinite(v) || !(v > tol)) {
            Ainv.setZero();
            return;
        }
        Ainv(i, i) = 1.0 / A(i, i);
    }
}

void invert_6x6(const Mat66& A, int invert_method, Mat66& Ainv) {
    if (invert_method == 0) {
        invert_6x6_full(A, Ainv);
    } else {
        invert_6x6_diagonal(A, Ainv);
    }
}

// Fortran COMPUTE_KI_MATRICES
void compute_ki_matrices(const Eigen::Matrix<double, 3, 3> Kmat[4][4],
                         const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                         const Mat66& K_aa_inv, const Mat84& gammas,
                         const Matrix3d& jac_ref,
                         Eigen::Matrix<double, 3, 24> K_I[4]) {
    for (int i = 0; i < 4; ++i) {
        K_I[i].setZero();
        for (int j = 0; j < 4; ++j) {
            Eigen::Matrix<double, 3, 24> gamma_j_t = Eigen::Matrix<double, 3, 24>::Zero();
            for (int node = 0; node < 8; ++node) {
                for (int k = 0; k < 3; ++k) {
                    gamma_j_t(k, 3 * node + k) = gammas(node, j);
                }
            }
            const Eigen::Matrix<double, 3, 6> K_au_i_t = K_alpha_u[i].transpose();
            Eigen::Matrix<double, 3, 3> k_cond;
            k_cond.noalias() = Kmat[i][j] - (K_au_i_t * K_aa_inv) * K_alpha_u[j];
            Eigen::Matrix<double, 3, 24> j0t_gamma;
            for (int k = 0; k < 3; ++k) {
                for (int l = 0; l < 24; ++l) {
                    double s = 0.0;
                    for (int m = 0; m < 3; ++m) s += jac_ref(m, k) * gamma_j_t(m, l);
                    j0t_gamma(k, l) = s;
                }
            }
            K_I[i].noalias() += k_cond * j0t_gamma;
        }
    }
}

// Fortran COMPUTE_CONDENSED_KIJ
void compute_condensed_kij(const Eigen::Matrix<double, 3, 3> Kmat[4][4],
                           const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                           const Mat66& K_aa_inv,
                           Eigen::Matrix<double, 3, 3> K_cond[4][4]) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const Eigen::Matrix<double, 3, 6> K_au_i_t = K_alpha_u[i].transpose();
            K_cond[i][j].noalias() = Kmat[i][j] - (K_au_i_t * K_aa_inv) * K_alpha_u[j];
        }
    }
}

// Fortran COMPUTE_DELTA_FI
void compute_delta_fi(const Eigen::Matrix<double, 3, 24> K_I[4],
                      const Vec24& du_inc, Eigen::Matrix<double, 3, 4>& df_i) {
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 3; ++k) {
            df_i(k, i) = K_I[i].row(k).dot(du_inc);
        }
    }
}

// Fortran COMPUTE_VI_HG
void compute_vi_hg(const Mat84& gammas, const Vec24& du_inc,
                   const Matrix3d& jac_ref,
                   Eigen::Matrix<double, 3, 4>& v_i,
                   Eigen::Matrix<double, 3, 4>& vtilde_i) {
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 3; ++k) {
            double s = 0.0;
            for (int node = 0; node < 8; ++node) {
                s += gammas(node, i) * du_inc(3 * node + k);
            }
            v_i(k, i) = s;
        }
    }
    vtilde_i = jac_ref.transpose() * v_i;
}

// Fortran COMPUTE_DELTA_ALPHA
void compute_delta_alpha(const Mat66& K_aa_inv,
                         const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                         const Eigen::Matrix<double, 3, 4>& vtilde_i,
                         Vec6& dalpha) {
    Eigen::Matrix<double, 6, 1> k_au_v = Eigen::Matrix<double, 6, 1>::Zero();
    for (int m = 0; m < 6; ++m) {
        for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < 3; ++k) {
                k_au_v(m) += K_alpha_u[i](m, k) * vtilde_i(k, i);
            }
        }
    }
    dalpha = -(K_aa_inv * k_au_v);
}

// Fortran COMPUTE_FSTAB_INCR
void compute_fstab_incr(const Mat84& gammas, const Matrix3d& jac_ref,
                        const Eigen::Matrix<double, 3, 4>& f_i_n, Vec24& f_stab) {
    f_stab.setZero();
    for (int i = 0; i < 4; ++i) {
        const Eigen::Vector3d j0_f = jac_ref * f_i_n.col(i);
        for (int node = 0; node < 8; ++node) {
            for (int k = 0; k < 3; ++k) {
                f_stab(3 * node + k) += gammas(node, i) * j0_f(k);
            }
        }
    }
}

// Fortran COMPUTE_K_HG（USE_MULTIPOINT_JACOBIAN=FALSE 单点路径）
void compute_k_hg(const Eigen::Matrix<double, 3, 3> Kmat[4][4],
                  const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                  const Mat66& K_aa_inv, const Mat84& gammas,
                  const Matrix3d& jac_ref, double detj_ref,
                  const Mat83& x_start, Mat2424& K_hg) {
    (void)x_start;  // 多点路径不移植（vuel 生产为单点）
    K_hg.setZero();
    for (int i = 0; i < 4; ++i) {
        const Eigen::Matrix<double, 3, 6> K_au_i_t_Kinv = K_alpha_u[i].transpose() * K_aa_inv;
        for (int j = 0; j < 4; ++j) {
            Eigen::Matrix<double, 3, 3> k_cond;
            k_cond.noalias() = Kmat[i][j] - K_au_i_t_Kinv * K_alpha_u[j];
            Eigen::Matrix<double, 3, 3> m_ij;
            m_ij.noalias() = jac_ref * k_cond * jac_ref.transpose();
            for (int a = 0; a < 8; ++a) {
                const double g_a = gammas(a, i);
                if (std::abs(g_a) < 1.0e-15) continue;
                for (int b = 0; b < 8; ++b) {
                    const double coef = detj_ref * g_a * gammas(b, j);
                    K_hg.block<3, 3>(3 * a, 3 * b).noalias() += coef * m_ij;
                }
            }
        }
    }
}

// Fortran COMPUTE_PUSO51_RECURSIVE_STAB（Appendix-B 精确递推内核，
// kUseExactStrain/kUseExactStrainState/kUseExactMatVariation = TRUE）
void compute_puso51_recursive_stab(const Mat83& x_start, const Vec24& du_inc,
                                   const Mat66& dmat_hg,
                                   const Eigen::Matrix<double, 3, 4>& f_old,
                                   int invert_method,
                                   Eigen::Matrix<double, 3, 4>& f_new,
                                   Vec6& dalpha,
                                   Eigen::Matrix<double, 3, 4>& vtilde_i,
                                   Vec24& f_stab, Mat2424& k_stab,
                                   double& detj_start) {
    constexpr bool kUseExactStrain = true;
    constexpr bool kUseExactStrainState = true;
    constexpr bool kUseExactMatVariation = true;

    Mat83 x_end;
    double dndxi[8][3];
    double dxi_0[8], deta_0[8], dzeta_0[8];
    element::hex8::shape_derivatives(0.0, 0.0, 0.0, dxi_0, deta_0, dzeta_0);
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            x_end(a, i) = x_start(a, i) + du_inc(3 * a + i);
        }
        dndxi[a][0] = dxi_0[a];
        dndxi[a][1] = deta_0[a];
        dndxi[a][2] = dzeta_0[a];
    }
    Mat83 bii_start;
    double vol_start;
    calc_bbar_matrix(x_start, bii_start, vol_start);
    Mat84 gamma_start;
    hourglass_shape_vectors(bii_start, x_start, gamma_start);
    const Matrix3d j_start = jacobian_center(x_start);
    const Matrix3d j_end = jacobian_center(x_end);
    detj_start = det3(j_start);

    Mat66 c_tilde;
    Matrix3d hat_j0_inv;
    double rj_hg;
    get_cmtxh(dmat_hg, j_start, detj_start, c_tilde, hat_j0_inv, rj_hg);
    const double geom_k_scale = (std::abs(rj_hg) > 1.0e-30) ? 1.0 / rj_hg : 1.0;
    Eigen::Matrix<double, 3, 3> Kmat[4][4];
    Eigen::Matrix<double, 6, 3> K_alpha_u[4];
    Mat66 K_aa;
    calc_k_matrices(c_tilde, detj_start * c3d8r_lg::kWG, geom_k_scale, Kmat, K_alpha_u, K_aa);
    Mat66 K_aa_inv;
    invert_6x6(K_aa, invert_method, K_aa_inv);

    Eigen::Matrix<double, 3, 24> K_I[4];
    compute_ki_matrices(Kmat, K_alpha_u, K_aa_inv, gamma_start, j_start, K_I);
    Eigen::Matrix<double, 3, 3> K_cond[4][4];
    compute_condensed_kij(Kmat, K_alpha_u, K_aa_inv, K_cond);
    Eigen::Matrix<double, 3, 4> df_i;
    compute_delta_fi(K_I, du_inc, df_i);
    f_new = f_old + df_i;
    Eigen::Matrix<double, 3, 4> v_i;
    compute_vi_hg(gamma_start, du_inc, j_start, v_i, vtilde_i);
    compute_delta_alpha(K_aa_inv, K_alpha_u, vtilde_i, dalpha);
    Mat2424 K_mat_hg;
    compute_k_hg(Kmat, K_alpha_u, K_aa_inv, gamma_start, j_start, detj_start,
                 x_start, K_mat_hg);

    const Vec24 f_mat = K_mat_hg * du_inc;
    // B6 第一项: Gamma_(n-1) J_n f_(n-1)
    Vec24 f_hist;
    compute_fstab_incr(gamma_start, j_end, f_old, f_hist);
    f_hist *= detj_start;

    Eigen::Matrix<double, 3, 4> q_mode = Eigen::Matrix<double, 3, 4>::Zero();
    Mat84 dnf = Mat84::Zero();
    Mat84 dnf_mat = Mat84::Zero();
    for (int p = 0; p < 4; ++p) {
        for (int k = 0; k < 3; ++k) {
            for (int a = 0; a < 8; ++a) {
                q_mode(k, p) += gamma_start(a, p) * du_inc(3 * a + k);
                dnf(a, p) += dndxi[a][k] * f_old(k, p);
                dnf_mat(a, p) += dndxi[a][k] * df_i(k, p);
            }
        }
    }

    // F2: 端点 Jacobian 变化引起的二阶凝聚 force 增量
    Eigen::Matrix<double, 3, 4> v2 = Eigen::Matrix<double, 3, 4>::Zero();
    Eigen::Matrix<double, 3, 4> f2 = Eigen::Matrix<double, 3, 4>::Zero();
    for (int p = 0; p < 4; ++p) {
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < 3; ++i) {
                v2(k, p) += (j_end(i, k) - j_start(i, k)) * q_mode(i, p);
            }
        }
    }
    for (int p = 0; p < 4; ++p) {
        for (int k = 0; k < 3; ++k) {
            for (int r = 0; r < 4; ++r) {
                for (int l = 0; l < 3; ++l) {
                    f2(k, p) += K_cond[p][r](k, l) * v2(l, r);
                }
            }
        }
    }
    if (kUseExactStrainState) f_new = f_old + df_i + f2;

    Vec24 f_mat_push = Vec24::Zero();
    Vec24 f_mat_qcorr = Vec24::Zero();
    Mat2424 K_mat_exact = Mat2424::Zero();
    Vec24 f2_push = Vec24::Zero();
    Vec24 f2_qcorr = Vec24::Zero();
    Mat84 dnf_f2 = Mat84::Zero();
    compute_fstab_incr(gamma_start, j_end, f2, f2_push);
    f2_push *= detj_start;
    for (int a = 0; a < 8; ++a) {
        for (int p = 0; p < 4; ++p) {
            for (int k = 0; k < 3; ++k) {
                dnf_f2(a, p) += dndxi[a][k] * f2(k, p);
            }
        }
        for (int i = 0; i < 3; ++i) {
            const int ia = 3 * a + i;
            for (int p = 0; p < 4; ++p) {
                f2_qcorr(ia) += detj_start * q_mode(i, p) * dnf_f2(a, p);
            }
        }
    }
    if (kUseExactMatVariation) {
        compute_fstab_incr(gamma_start, j_end, df_i, f_mat_push);
        f_mat_push *= detj_start;
        for (int a = 0; a < 8; ++a) {
            for (int i = 0; i < 3; ++i) {
                const int ia = 3 * a + i;
                for (int p = 0; p < 4; ++p) {
                    f_mat_qcorr(ia) += detj_start * q_mode(i, p) * dnf_mat(a, p);
                }
            }
        }
        for (int a = 0; a < 8; ++a) {
            for (int i = 0; i < 3; ++i) {
                const int ia = 3 * a + i;
                for (int b = 0; b < 8; ++b) {
                    for (int j = 0; j < 3; ++j) {
                        const int ib = 3 * b + j;
                        for (int p = 0; p < 4; ++p) {
                            for (int k = 0; k < 3; ++k) {
                                K_mat_exact(ia, ib) += detj_start * gamma_start(a, p)
                                    * j_end(i, k) * K_I[p](k, ib);
                                if (i == j) {
                                    K_mat_exact(ia, ib) += detj_start * gamma_start(a, p)
                                        * dndxi[b][k] * df_i(k, p)
                                        + detj_start * gamma_start(b, p)
                                        * dndxi[a][k] * df_i(k, p);
                                    K_mat_exact(ia, ib) += detj_start * gamma_start(a, p)
                                        * dndxi[b][k] * f2(k, p)
                                        + detj_start * gamma_start(b, p)
                                        * dndxi[a][k] * f2(k, p);
                                }
                                K_mat_exact(ia, ib) += detj_start * q_mode(i, p)
                                    * dndxi[a][k] * K_I[p](k, ib);
                                if (kUseExactStrain) {
                                    for (int r = 0; r < 4; ++r) {
                                        for (int l = 0; l < 3; ++l) {
                                            const double dv2 = dndxi[b][l] * q_mode(j, r)
                                                + (j_end(j, l) - j_start(j, l)) * gamma_start(b, r);
                                            K_mat_exact(ia, ib) += detj_start
                                                * gamma_start(a, p) * j_end(i, k)
                                                * K_cond[p][r](k, l) * dv2;
                                            K_mat_exact(ia, ib) += detj_start
                                                * q_mode(i, p) * dndxi[a][k]
                                                * K_cond[p][r](k, l) * dv2;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // B6 第二项及其精确对称 B7 导数
    Vec24 f_corr = Vec24::Zero();
    k_stab = kUseExactMatVariation ? K_mat_exact : K_mat_hg;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            const int ia = 3 * a + i;
            for (int p = 0; p < 4; ++p) {
                f_corr(ia) += detj_start * q_mode(i, p) * dnf(a, p);
            }
            for (int b = 0; b < 8; ++b) {
                const int ib = 3 * b + i;
                for (int p = 0; p < 4; ++p) {
                    k_stab(ia, ib) += detj_start
                        * (gamma_start(a, p) * dnf(b, p)
                         + gamma_start(b, p) * dnf(a, p));
                }
            }
        }
    }
    for (int i = 0; i < 24; ++i) {
        if (kUseExactStrain) {
            f_stab(i) = f_hist(i) + f_corr(i)
                + f_mat_push(i) + f_mat_qcorr(i)
                + f2_push(i) + f2_qcorr(i);
        } else {
            f_stab(i) = f_hist(i) + f_mat(i) + f_corr(i);
            if (kUseExactMatVariation) {
                f_stab(i) += f_mat_push(i) - f_mat(i) + f_mat_qcorr(i);
            }
        }
    }
}

// Fortran EIG_3X3_SYMMETRIC（循环 Jacobi）
void eig_3x3_symmetric(const Matrix3d& A, double eval[3], Matrix3d& evect) {
    constexpr int kMaxSweep = 20;
    constexpr double kTol = 1.0e-30;
    Matrix3d W = A;
    Matrix3d V = Matrix3d::Identity();
    double d[3] = {A(0, 0), A(1, 1), A(2, 2)};

    for (int sweep = 0; sweep < kMaxSweep; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < 2; ++i) {
            for (int j = i + 1; j < 3; ++j) off += W(i, j) * W(i, j);
        }
        if (std::sqrt(off) < kTol) break;
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                const double apq = W(p, q);
                if (std::abs(apq) < kTol) continue;
                const double app = d[p];
                const double aqq = d[q];
                const double theta = 0.5 * (aqq - app) / apq;
                const double t = std::copysign(1.0, theta)
                    / (std::abs(theta) + std::sqrt(1.0 + theta * theta));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double tau = s / (1.0 + c);
                d[p] = app - t * apq;
                d[q] = aqq + t * apq;
                W(p, q) = 0.0;
                W(q, p) = 0.0;
                for (int i = 0; i < 3; ++i) {
                    if (i == p || i == q) continue;
                    const double wip = W(i, p);
                    const double wiq = W(i, q);
                    W(i, p) = wip - s * (wiq + tau * wip);
                    W(p, i) = W(i, p);
                    W(i, q) = wiq + s * (wip - tau * wiq);
                    W(q, i) = W(i, q);
                }
                for (int i = 0; i < 3; ++i) {
                    const double vip = V(i, p);
                    const double viq = V(i, q);
                    V(i, p) = c * vip - s * viq;
                    V(i, q) = s * vip + c * viq;
                }
            }
        }
    }
    eval[0] = d[0];
    eval[1] = d[1];
    eval[2] = d[2];
    evect = V;
}

// Fortran COMPUTE_SPATIAL_LOG_STRAIN: LE = 0.5 log(F F^T)
void compute_spatial_log_strain(const Matrix3d& jac_ref, const Matrix3d& jac_end,
                                Vec6& le_spatial) {
    Matrix3d jac_inv;
    double detj;
    jacobian_inverse(jac_ref, detj, jac_inv);
    const Matrix3d F = jac_end * jac_inv;
    const Matrix3d b_left = F * F.transpose();
    double eval[3];
    Matrix3d evect;
    eig_3x3_symmetric(b_left, eval, evect);
    Matrix3d le_mat = Matrix3d::Zero();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                le_mat(i, j) += 0.5 * std::log(eval[k]) * evect(i, k) * evect(j, k);
            }
        }
    }
    le_spatial << le_mat(0, 0), le_mat(1, 1), le_mat(2, 2),
        2.0 * le_mat(0, 1), 2.0 * le_mat(1, 2), 2.0 * le_mat(0, 2);
}

}  // namespace c3d8r_hyper_shared
