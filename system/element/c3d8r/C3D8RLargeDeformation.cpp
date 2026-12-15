// C3D8RLargeDeformation.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * C3D8R 大变形 (NLGEOM) 单元内核。
 * 移植源: extern/vuel/src/uel_implicit{,_geom,_material,_linalg,_interface,_puso,_tangent}.for
 *   (NLGEOM=YES, MAT_MODEL=0 生产路径; USE_EXACT_STRAIN / USE_EXACT_STRAIN_STATE /
 *    USE_EXACT_MAT_VARIATION 均为 TRUE 的 Puso §5.1 Appendix-B 精确递推实现)
 *
 * 移植约定:
 *   - 节点位移/坐标采用 node-major 布局 idx = A*3 + i (A=节点 0..7, i=分量 0..2)，
 *     与 Fortran u(3*(A-1)+I) 一致。
 *   - Voigt 应力顺序 11,22,33,12,23,13 (UEL 生产约定; 剪应为张量分量)。
 *   - 应变增量 Voigt 采用工程剪切 (4=12, 5=23, 6=13)。
 */

#include "C3D8RLargeDeformation.h"

#include "C3D8RLGConstants.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace c3d8r_lg {
namespace {

using Eigen::Matrix3d;
using Mat83 = Eigen::Matrix<double, 8, 3>;
using Mat84 = Eigen::Matrix<double, 8, 4>;
using Mat624 = Eigen::Matrix<double, 6, 24>;
using Mat66 = Eigen::Matrix<double, 6, 6>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec24 = Eigen::Matrix<double, 24, 1>;
using Mat2424 = Eigen::Matrix<double, 24, 24>;
using KauArray = Eigen::Matrix<double, 6, 3>[4];  // K_alpha_u[i] = K_au^i
using Force34 = Eigen::Matrix<double, 3, 4>;      // 广义沙漏力 (dof, mode)

// ===================================================================
// 线性代数 (uel_implicit_geom.for / uel_implicit_linalg.for)
// ===================================================================

double det3(const Matrix3d& J) {
    return J(0, 0) * (J(1, 1) * J(2, 2) - J(1, 2) * J(2, 1))
         - J(0, 1) * (J(1, 0) * J(2, 2) - J(1, 2) * J(2, 0))
         + J(0, 2) * (J(1, 0) * J(2, 1) - J(1, 1) * J(2, 0));
}

// Fortran JACOBIAN_INVERSE: JINV(1,2) 等按转置惯例存储（伴随矩阵转置），
// 即 JINV(i,j) = cofactor(j,i)/det —— 数值上等于标准逆矩阵。
void jacobian_inverse(const Matrix3d& J, double& detj, Matrix3d& Jinv) {
    detj = det3(J);
    if (std::abs(detj) < 1.0e-20) {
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

// Fortran JACOBIAN_CENTER: J = (XiI^T * X / 8)^T,  J(i,j) = dX_i/dxi_j
Matrix3d jacobian_center(const Mat83& coords) {
    Matrix3d t = Matrix3d::Zero();
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            double s = 0.0;
            for (int a = 0; a < 8; ++a) {
                s += kXiI[j][a] * coords(a, i);
            }
            t(i, j) = s;
        }
    }
    return t * kOneOverEight;
}

// Fortran JACOBIAN_AT_POINT
void jacobian_at_point(double xi, double eta, double zeta,
                       const Mat83& X, Matrix3d& JAC, double& detj) {
    double dNdxi[8][3];
    for (int a = 0; a < 8; ++a) {
        dNdxi[a][0] = kOneOverEight * kXiI[0][a] * (1.0 + eta * kXiI[1][a]) * (1.0 + zeta * kXiI[2][a]);
        dNdxi[a][1] = kOneOverEight * kXiI[1][a] * (1.0 + xi * kXiI[0][a]) * (1.0 + zeta * kXiI[2][a]);
        dNdxi[a][2] = kOneOverEight * kXiI[2][a] * (1.0 + xi * kXiI[0][a]) * (1.0 + eta * kXiI[1][a]);
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int a = 0; a < 8; ++a) {
                s += dNdxi[a][j] * X(a, i);
            }
            JAC(i, j) = s;
        }
    }
    detj = det3(JAC);
}

// Fortran CALC_VOL_BBAR: V = sum X(i) * B1I(i)
double calc_vol_bbar(const double* b1i, const double* x8) {
    double v = 0.0;
    for (int i = 0; i < 8; ++i) v += x8[i] * b1i[i];
    return v;
}

// Fortran CALC_B_BAR: BiI(A) = 体积平均梯度列 (y,z 交叉公式)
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

// 计算 8x3 归一化 B-bar: 列 j = CALC_B_BAR(循环移位) / V
void calc_bbar_matrix(const Mat83& X, Mat83& bii, double& vol) {
    double raw[3][8];
    double xc[3][8];
    for (int a = 0; a < 8; ++a) {
        xc[0][a] = X(a, 0);
        xc[1][a] = X(a, 1);
        xc[2][a] = X(a, 2);
    }
    calc_b_bar_col(raw[0], xc[1], xc[2]);  // col1 = f(y,z)
    calc_b_bar_col(raw[1], xc[2], xc[0]);  // col2 = f(z,x)
    calc_b_bar_col(raw[2], xc[0], xc[1]);  // col3 = f(x,y)
    vol = calc_vol_bbar(raw[0], xc[0]);
    for (int a = 0; a < 8; ++a) {
        for (int j = 0; j < 3; ++j) {
            bii(a, j) = raw[j][a] / vol;
        }
    }
}

// Fortran FORM_B_MATRIX
Mat624 form_b_matrix(const Mat83& bii) {
    Mat624 B = Mat624::Zero();
    for (int k = 0; k < 8; ++k) {
        B(0, 3 * k + 0) = bii(k, 0);
        B(1, 3 * k + 1) = bii(k, 1);
        B(2, 3 * k + 2) = bii(k, 2);
        B(3, 3 * k + 0) = bii(k, 1);
        B(3, 3 * k + 1) = bii(k, 0);
        B(4, 3 * k + 1) = bii(k, 2);
        B(4, 3 * k + 2) = bii(k, 1);
        B(5, 3 * k + 0) = bii(k, 2);
        B(5, 3 * k + 2) = bii(k, 0);
    }
    return B;
}

// Fortran HOURGLASS_SHAPE_VECTORS
void hourglass_shape_vectors(const Mat83& bii, const Mat83& coords, Mat84& gammas) {
    gammas.setZero();
    for (int i = 0; i < 4; ++i) {
        double h_dot_x[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < 8; ++a) {
            for (int c = 0; c < 3; ++c) {
                h_dot_x[c] += kHVectors[i][a] * coords(a, c);
            }
        }
        for (int a = 0; a < 8; ++a) {
            const double h_dot_b = h_dot_x[0] * bii(a, 0)
                                 + h_dot_x[1] * bii(a, 1)
                                 + h_dot_x[2] * bii(a, 2);
            gammas(a, i) = kOneOverEight * (kHVectors[i][a] - h_dot_b);
        }
    }
}

// ===================================================================
// 材料 (uel_implicit_material.for)
// ===================================================================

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

// Fortran POLAR_DECOMP_FOR_J0HINV (USE_DIAGONAL_J0_INV=TRUE -> R=I)
// 注意: U_diag_inv(i,i) = 1/||J0_T 第 i 行|| = 1/||JAC_REF 第 i 列||
void polar_decomp_for_j0hinv(const Matrix3d& J0T, Matrix3d& R, Matrix3d& U_diag_inv) {
    constexpr double kSmall = 1.0e-20;
    double jn[3];
    for (int i = 0; i < 3; ++i) {
        jn[i] = std::sqrt(J0T(i, 0) * J0T(i, 0)
                        + J0T(i, 1) * J0T(i, 1)
                        + J0T(i, 2) * J0T(i, 2) + kSmall);
    }
    U_diag_inv.setZero();
    U_diag_inv(0, 0) = 1.0 / jn[0];
    U_diag_inv(1, 1) = 1.0 / jn[1];
    U_diag_inv(2, 2) = 1.0 / jn[2];
    R.setIdentity();
}

// Fortran ROT_DMTX: C_tilde = rj * T^T * D * T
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

// Fortran GET_CMTXH (USE_EXACT_J0_INV=FALSE, USE_DIAGONAL_J0_INV=TRUE)
void get_cmtxh(const Mat66& D, const Matrix3d& fjac, double detj,
               Mat66& cmtxh, Matrix3d& hat_j0_inv, double& rj) {
    Matrix3d R, U_diag_inv;
    polar_decomp_for_j0hinv(fjac.transpose(), R, U_diag_inv);
    hat_j0_inv = R * U_diag_inv;
    rj = detj * det3(hat_j0_inv);
    rot_dmtx(D, hat_j0_inv, rj, cmtxh);
}

// Fortran CALC_K_MATRICES (APPLY_KMAT_SYM_PROJECTION=FALSE)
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

// Fortran INVERT_6X6_FULL (Gauss-Jordan 全主元)
void invert_6x6_full(const Mat66& A, Mat66& Ainv) {
    Mat66 work = A;
    Ainv.setIdentity();
    for (int k = 0; k < 6; ++k) {
        double pivot = std::abs(work(k, k));
        int p = k;
        for (int i = k + 1; i < 6; ++i) {
            if (std::abs(work(i, k)) > pivot) {
                pivot = std::abs(work(i, k));
                p = i;
            }
        }
        if (pivot < 1.0e-20) {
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
    for (int i = 0; i < 6; ++i) {
        if (std::abs(A(i, i)) < 1.0e-20) {
            Ainv.setZero();
            return;
        }
        Ainv(i, i) = 1.0 / A(i, i);
    }
}

// Fortran INVERT_6X6 选择
void invert_6x6(const Mat66& A, int invert_method, Mat66& Ainv) {
    if (invert_method == 0) {
        invert_6x6_full(A, Ainv);
    } else {
        invert_6x6_diagonal(A, Ainv);
    }
}

// Fortran EIG_3X3_SYMMETRIC (循环 Jacobi)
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

// ===================================================================
// Puso §5.1 均值场运动学/应力 (uel_implicit_puso.for / material.for)
// ===================================================================

// Fortran COMPUTE_MEAN_GRADIENT_NL
void compute_mean_gradient_nl(const Mat83& X, Mat624& B, double& V) {
    Mat83 bii;
    calc_bbar_matrix(X, bii, V);
    B = form_b_matrix(bii);
}

// Hughes-Winget 客观更新中的旋转项 R σ_n Rᵀ
void rotate_stress_cauchy(const Vec6& sigma_n, const Matrix3d& DR, Vec6& sigma_rot) {
    Matrix3d sn = Matrix3d::Zero();
    sn(0, 0) = sigma_n(0);
    sn(1, 1) = sigma_n(1);
    sn(2, 2) = sigma_n(2);
    sn(0, 1) = sigma_n(3);
    sn(1, 0) = sigma_n(3);
    sn(1, 2) = sigma_n(4);
    sn(2, 1) = sigma_n(4);
    sn(0, 2) = sigma_n(5);
    sn(2, 0) = sigma_n(5);
    const Matrix3d srot = DR * sn * DR.transpose();
    sigma_rot << srot(0, 0), srot(1, 1), srot(2, 2), srot(0, 1), srot(1, 2), srot(0, 2);
}

// Fortran UPDATE_STRESS_CAUCHY_HW (Hughes-Winget 客观 Cauchy 应力更新)
void update_stress_cauchy_hw(const Vec6& sigma_n, const Matrix3d& DR,
                             const Vec6& de, const Mat66& dmat, Vec6& sigma_np1) {
    Vec6 srot_v;
    rotate_stress_cauchy(sigma_n, DR, srot_v);
    const Vec6 sinc = dmat * de;
    sigma_np1 = srot_v + sinc;
}

// Fortran COMPUTE_F0_NLGEOM: F_0 = B^T * S * V
void compute_f0_nlgeom(const Mat624& b_np1, const Vec6& s_np1, double v_ref, Vec24& f0) {
    const Vec6 sv = s_np1 * v_ref;
    f0 = b_np1.transpose() * sv;
}

// Fortran COMPUTE_F0_REFERENCE_SPLIT (T07 LG reference-split 均值力)
void compute_f0_reference_split(const Mat83& bii_0, const Vec24& u_np1,
                                const Mat83& x_end, const Vec6& sigma,
                                double v_end, Vec24& f0) {
    // F_bar_np1 = I + u_np1^T B0
    Matrix3d fbar = Matrix3d::Identity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int a = 0; a < 8; ++a) {
                fbar(i, j) += u_np1(3 * a + i) * bii_0(a, j);
            }
        }
    }
    double det_fbar;
    Matrix3d fbar_inv;
    jacobian_inverse(fbar, det_fbar, fbar_inv);
    Mat83 b_dev;
    for (int a = 0; a < 8; ++a) {
        b_dev.row(a).noalias() = bii_0.row(a) * fbar_inv;
    }
    Matrix3d s_ten = Matrix3d::Zero();
    s_ten(0, 0) = sigma(0);
    s_ten(1, 1) = sigma(1);
    s_ten(2, 2) = sigma(2);
    s_ten(0, 1) = sigma(3);
    s_ten(1, 0) = sigma(3);
    s_ten(1, 2) = sigma(4);
    s_ten(2, 1) = sigma(4);
    s_ten(0, 2) = sigma(5);
    s_ten(2, 0) = sigma(5);
    const double pressure = (s_ten(0, 0) + s_ten(1, 1) + s_ten(2, 2)) / 3.0;
    s_ten(0, 0) -= pressure;
    s_ten(1, 1) -= pressure;
    s_ten(2, 2) -= pressure;
    // Bv(x_end): 当前体积平均梯度
    Mat83 bi_raw;
    double vol_dummy;
    calc_bbar_matrix(x_end, bi_raw, vol_dummy);
    Mat83 bi_end = bi_raw;  // calc_bbar_matrix 已按其自身体积归一化 = /V_END
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            f0(3 * a + i) = v_end * (b_dev(a, 0) * s_ten(i, 0)
                + b_dev(a, 1) * s_ten(i, 1)
                + b_dev(a, 2) * s_ten(i, 2)
                + pressure * bi_end(a, i));
        }
    }
}

// Fortran HUGHES_WINGET_KINEMATICS
void hughes_winget_kinematics(const Mat83& x_mid, const Vec24& du,
                              Matrix3d& h_inc, Vec6& de, Matrix3d& dr) {
    Mat83 bii_avg;
    double v_mid;
    calc_bbar_matrix(x_mid, bii_avg, v_mid);
    Matrix3d h_avg = Matrix3d::Zero();
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            for (int a = 0; a < 8; ++a) {
                h_avg(i, j) += du(3 * a + i) * bii_avg(a, j);
            }
        }
    }
    h_inc = h_avg;
    de << h_avg(0, 0), h_avg(1, 1), h_avg(2, 2),
        h_avg(0, 1) + h_avg(1, 0),
        h_avg(1, 2) + h_avg(2, 1),
        h_avg(0, 2) + h_avg(2, 0);
    // Cayley 旋转: dR = (I - 0.5*DW)^{-1} * (I + 0.5*DW)
    Matrix3d dw;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            dw(i, j) = 0.5 * (h_avg(i, j) - h_avg(j, i));
        }
    }
    Matrix3d amat = Matrix3d::Identity() - 0.5 * dw;
    Matrix3d bmat = Matrix3d::Identity() + 0.5 * dw;
    double det_dummy;
    Matrix3d ainv;
    jacobian_inverse(amat, det_dummy, ainv);
    dr = ainv * bmat;
}

// Fortran COMPUTE_REFBAR_STRAIN_ROTATION (T07 LG 参考均值梯度运动学)
void compute_refbar_strain_rotation(const Mat83& bii_0, const Vec24& u_n,
                                    const Vec24& u_np1, const Matrix3d& h_vol,
                                    Vec6& de, Matrix3d& dr) {
    Matrix3d fbar_n = Matrix3d::Identity();
    Matrix3d fbar_np1 = Matrix3d::Identity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int a = 0; a < 8; ++a) {
                fbar_n(i, j) += u_n(3 * a + i) * bii_0(a, j);
                fbar_np1(i, j) += u_np1(3 * a + i) * bii_0(a, j);
            }
        }
    }
    const Matrix3d dfbar = fbar_np1 - fbar_n;
    const Matrix3d fbar_mid = 0.5 * (fbar_n + fbar_np1);
    double det_mid;
    Matrix3d fbar_mid_inv;
    jacobian_inverse(fbar_mid, det_mid, fbar_mid_inv);
    const Matrix3d h_ref = dfbar * fbar_mid_inv;

    const double tr_ref = h_ref(0, 0) + h_ref(1, 1) + h_ref(2, 2);
    const double tr_vol = h_vol(0, 0) + h_vol(1, 1) + h_vol(2, 2);
    Matrix3d e_sym;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            e_sym(i, j) = 0.5 * (h_ref(i, j) + h_ref(j, i));
        }
    }
    Matrix3d de_ten = e_sym;
    de_ten(0, 0) += (tr_vol - tr_ref) / 3.0;
    de_ten(1, 1) += (tr_vol - tr_ref) / 3.0;
    de_ten(2, 2) += (tr_vol - tr_ref) / 3.0;
    de << de_ten(0, 0), de_ten(1, 1), de_ten(2, 2),
        2.0 * e_sym(0, 1), 2.0 * e_sym(1, 2), 2.0 * e_sym(0, 2);

    Matrix3d dw;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            dw(i, j) = 0.5 * (h_ref(i, j) - h_ref(j, i));
        }
    }
    Matrix3d amat = Matrix3d::Identity() - 0.5 * dw;
    Matrix3d bmat = Matrix3d::Identity() + 0.5 * dw;
    double det_dummy;
    Matrix3d ainv;
    jacobian_inverse(amat, det_dummy, ainv);
    dr = ainv * bmat;
}

// ===================================================================
// Puso §5.1 EAS 增量算子 (uel_implicit_puso.for)
// ===================================================================

// Fortran COMPUTE_KI_MATRICES: K_I(k,l,i) = sum_j K_cond^ij * J0^T * Gamma_j^T
void compute_ki_matrices(const Eigen::Matrix<double, 3, 3> Kmat[4][4],
                         const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                         const Mat66& K_aa_inv, const Mat84& gammas,
                         const Matrix3d& jac_ref,
                         Eigen::Matrix<double, 3, 24> K_I[4]) {
    for (int i = 0; i < 4; ++i) {
        K_I[i].setZero();
        for (int j = 0; j < 4; ++j) {
            // Gamma_j^T (3x24)
            Eigen::Matrix<double, 3, 24> gamma_j_t = Eigen::Matrix<double, 3, 24>::Zero();
            for (int node = 0; node < 8; ++node) {
                for (int k = 0; k < 3; ++k) {
                    gamma_j_t(k, 3 * node + k) = gammas(node, j);
                }
            }
            // K_cond = K^ij - K_au_i^T * K_aa_inv * K_au_j
            const Eigen::Matrix<double, 3, 6> K_au_i_t = K_alpha_u[i].transpose();
            Eigen::Matrix<double, 3, 3> k_cond;
            k_cond.noalias() = Kmat[i][j] - (K_au_i_t * K_aa_inv) * K_alpha_u[j];
            // J0^T * Gamma_j^T (3x24): (J0T_G)(k,l) = sum_m JAC(m,k) * G(m,l)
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

// Fortran COMPUTE_CONDENSED_KIJ: K_COND(k,l,i,j)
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

// Fortran COMPUTE_DELTA_FI: DF_I(k,i) = sum_a K_I(k,a,i) * DU(a)
void compute_delta_fi(const Eigen::Matrix<double, 3, 24> K_I[4],
                      const Vec24& du_inc, Eigen::Matrix<double, 3, 4>& df_i) {
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 3; ++k) {
            df_i(k, i) = K_I[i].row(k).dot(du_inc);
        }
    }
}

// Fortran COMPUTE_VI_HG: v_i = Gamma_i^T du; vtilde_i = J0^T v_i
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

// Fortran COMPUTE_DELTA_ALPHA: DALPHA = -K_aa_inv * sum_i K_au^i * vtilde_i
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

// Fortran COMPUTE_FSTAB_INCR: F_stab(a) = sum_i Gamma(a,i) * J0 * f_i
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

// Fortran COMPUTE_K_HG (uel_implicit_eas_k.for, 单点/多点路径)
void compute_k_hg(const Eigen::Matrix<double, 3, 3> Kmat[4][4],
                  const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                  const Mat66& K_aa_inv, const Mat84& gammas,
                  const Matrix3d& jac_ref, double detj_ref,
                  const Mat83& x_start, Mat2424& K_hg) {
    K_hg.setZero();
    Matrix3d gp_jac[8];
    double gp_detj[8] = {};
    if (kUseMultipointJacobian) {
        const double g = 1.0 / std::sqrt(3.0);
        const double pts[2] = {-g, g};
        int gp = 0;
        for (int ig = 0; ig < 2; ++ig) {
            for (int jg = 0; jg < 2; ++jg) {
                for (int kg = 0; kg < 2; ++kg) {
                    jacobian_at_point(pts[ig], pts[jg], pts[kg], x_start,
                                      gp_jac[gp], gp_detj[gp]);
                    ++gp;
                }
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        // K_au_i^T * K_aa_inv 预计算 (3x6)
        const Eigen::Matrix<double, 3, 6> K_au_i_t_Kinv = K_alpha_u[i].transpose() * K_aa_inv;
        for (int j = 0; j < 4; ++j) {
            Eigen::Matrix<double, 3, 3> k_cond;
            k_cond.noalias() = Kmat[i][j] - K_au_i_t_Kinv * K_alpha_u[j];
            Eigen::Matrix<double, 3, 3> m_ij;
            if (kUseMultipointJacobian) {
                m_ij.setZero();
                for (int gp = 0; gp < 8; ++gp) {
                    m_ij.noalias() += gp_detj[gp] * (gp_jac[gp] * k_cond * gp_jac[gp].transpose());
                }
                m_ij *= kOneOverEight;
            } else {
                m_ij.noalias() = jac_ref * k_cond * jac_ref.transpose();
            }
            for (int a = 0; a < 8; ++a) {
                const double g_a = gammas(a, i);
                if (std::abs(g_a) < 1.0e-15) continue;
                for (int b = 0; b < 8; ++b) {
                    const double coef = kUseMultipointJacobian
                        ? g_a * gammas(b, j)
                        : detj_ref * g_a * gammas(b, j);
                    K_hg.block<3, 3>(3 * a, 3 * b).noalias() += coef * m_ij;
                }
            }
        }
    }
}

// Fortran COMPUTE_ENERGY_PUSO
void compute_energy_puso(const Vec6& s_n, const Vec6& s_np1, const Vec6& de_green,
                         const Eigen::Matrix<double, 3, 4>& f_old,
                         const Eigen::Matrix<double, 3, 4>& f_new,
                         const Eigen::Matrix<double, 3, 4>& vtilde_i,
                         double& elastic_e, double& stab_e) {
    const Vec6 s_avg = 0.5 * (s_n + s_np1);
    elastic_e = s_avg.dot(de_green);
    stab_e = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 3; ++k) {
            stab_e += 0.5 * (f_old(k, i) + f_new(k, i)) * vtilde_i(k, i);
        }
    }
}

// ===================================================================
// Puso §5.1 Appendix-B 精确递推稳定化 (COMPUTE_PUSO51_RECURSIVE_STAB)
// ===================================================================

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
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            x_end(a, i) = x_start(a, i) + du_inc(3 * a + i);
            dndxi[a][i] = kOneOverEight * kXiI[i][a];
        }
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
    calc_k_matrices(c_tilde, detj_start * kWG, geom_k_scale, Kmat, K_alpha_u, K_aa);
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

    // F2: 端点 Jacobian 变化引起的二阶凝聚force增量
    // (F2(k,p) = sum_{r,l} K_COND(k,l,p,r) * V2(l,r))
    Eigen::Matrix<double, 3, 4> v2 = Eigen::Matrix<double, 3, 4>::Zero();
    Force34 f2 = Force34::Zero();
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
                                // d[Gamma_A J_end Delta-f]/du_Bj
                                K_mat_exact(ia, ib) += detj_start * gamma_start(a, p)
                                    * j_end(i, k) * K_I[p](k, ib);
                                if (i == j) {
                                    K_mat_exact(ia, ib) += detj_start * gamma_start(a, p)
                                        * dndxi[b][k] * df_i(k, p)
                                        + detj_start * gamma_start(b, p)
                                        * dndxi[a][k] * df_i(k, p);
                                    // d[Gamma_A Delta-J f2]/du_Bj 与 d[q_i DNDXI_A f2]
                                    K_mat_exact(ia, ib) += detj_start * gamma_start(a, p)
                                        * dndxi[b][k] * f2(k, p)
                                        + detj_start * gamma_start(b, p)
                                        * dndxi[a][k] * f2(k, p);
                                }
                                // d[q_i delta-J Delta-f]/du_Bj
                                K_mat_exact(ia, ib) += detj_start * q_mode(i, p)
                                    * dndxi[a][k] * K_I[p](k, ib);
                                if (kUseExactStrain) {
                                    for (int r = 0; r < 4; ++r) {
                                        for (int l = 0; l < 3; ++l) {
                                            const double dv2 = dndxi[b][l] * q_mode(j, r)
                                                + (j_end(j, l) - j_start(j, l)) * gamma_start(b, r);
                                            // df2/du 经 K_COND*dv2, push 侧取 J_end
                                            K_mat_exact(ia, ib) += detj_start
                                                * gamma_start(a, p) * j_end(i, k)
                                                * K_cond[p][r](k, l) * dv2;
                                            // q 侧份额补全 d(R4b)/du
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

// ===================================================================
// FD 均值场切线 (uel_implicit_tangent.for)
// ===================================================================

// 均值内力 f0 = F(应力, 几何量) 的两条导数路径。两条路径都只让一半依赖随
// du_trial 变化，另一半固定在增量试算值上：
//   StressDerivative   几何量 (B-bar 梯度、当前体积、参考分裂的 F_bar) 固定，
//                      只让应力更新随 du_trial 变化。
//   GeometryDerivative 应力固定在试算应力，只让力表达中的几何量随 du_trial 变化。
// 两条路径之和还原对整个均值内力差分的切线。分项与 Abaqus 的配对按计算边界:
// 应力导数对应 elgenk -> abtdb 的乘积贡献, 几何导数对应其后的 elinis -> lbricd
// 初始应力刚度更新; 两边的线性化拆分约定未必相同。
enum class MeanfieldPath { StressDerivative, GeometryDerivative };

// Fortran COMPUTE_MEANFIELD_RESIDUAL_TRIAL
// sigma_trial / du_base 是增量试算值 (未扰动), 供被冻结的一侧使用。
void compute_meanfield_residual_trial(const Mat83& x0, const Mat83& bii_0,
                                      const Mat83& x_start, const Vec24& du_trial,
                                      const Vec6& sigma_n, const Mat66& dmat,
                                      bool ref_stress, bool ref_split,
                                      const Vec6& sigma_trial, const Vec24& du_base,
                                      MeanfieldPath path, Vec24& f_trial) {
    Mat83 x_mid, x_end;
    Vec24 u_n_t, u_np1_t;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            const int idof = 3 * a + i;
            x_mid(a, i) = x_start(a, i) + 0.5 * du_trial(idof);
            x_end(a, i) = x_start(a, i) + du_trial(idof);
            u_n_t(idof) = x_start(a, i) - x0(a, i);
            u_np1_t(idof) = x_end(a, i) - x0(a, i);
        }
    }
    Mat624 b_end;
    double v_end;
    compute_mean_gradient_nl(x_end, b_end, v_end);
    Vec6 de;
    Matrix3d h_inc, dr;
    hughes_winget_kinematics(x_mid, du_trial, h_inc, de, dr);
    if (ref_stress) {
        compute_refbar_strain_rotation(bii_0, u_n_t, u_np1_t, h_inc, de, dr);
    }
    Vec6 sigma_end;
    update_stress_cauchy_hw(sigma_n, dr, de, dmat, sigma_end);
    // 冻结必须发生在应力更新之后: 应力导数路径仍需扰动后的运动学,
    // 几何导数路径仍需扰动后的构形。
    if (path == MeanfieldPath::GeometryDerivative) {
        sigma_end = sigma_trial;
    } else {
        for (int a = 0; a < 8; ++a) {
            for (int i = 0; i < 3; ++i) {
                const int idof = 3 * a + i;
                x_end(a, i) = x_start(a, i) + du_base(idof);
                u_np1_t(idof) = x_end(a, i) - x0(a, i);
            }
        }
        compute_mean_gradient_nl(x_end, b_end, v_end);
    }
    if (ref_split) {
        compute_f0_reference_split(bii_0, u_np1_t, x_end, sigma_end, v_end, f_trial);
    } else {
        compute_f0_nlgeom(b_end, sigma_end, v_end, f_trial);
    }
}

// Fortran COMPUTE_MEANFIELD_FD_TANGENT (中心差分 + 对称化), 按路径分别求值
void compute_meanfield_fd_tangent(const Mat83& x0, const Mat83& bii_0,
                                  const Mat83& x_start, const Vec24& du_inc,
                                  const Vec6& sigma_n, const Mat66& dmat,
                                  bool ref_stress, bool ref_split,
                                  const Vec6& sigma_trial, MeanfieldPath path,
                                  Mat2424& k_fd) {
    double x_scale = 1.0;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            x_scale = std::max(x_scale, std::abs(x_start(a, i)));
        }
    }
    Vec24 du_plus, du_minus;
    Vec24 f_plus, f_minus;
    for (int j = 0; j < 24; ++j) {
        du_plus = du_inc;
        du_minus = du_inc;
        const double h = 1.0e-5 * std::max(x_scale, 1.0 + std::abs(du_inc(j)));
        du_plus(j) += h;
        du_minus(j) -= h;
        compute_meanfield_residual_trial(x0, bii_0, x_start, du_plus, sigma_n,
                                         dmat, ref_stress, ref_split,
                                         sigma_trial, du_inc, path, f_plus);
        compute_meanfield_residual_trial(x0, bii_0, x_start, du_minus, sigma_n,
                                         dmat, ref_stress, ref_split,
                                         sigma_trial, du_inc, path, f_minus);
        k_fd.col(j) = (f_plus - f_minus) / (2.0 * h);
    }
    // 对称化 (UEL 未声明 UNSYMM)
    for (int i = 0; i < 24; ++i) {
        for (int j = i + 1; j < 24; ++j) {
            const double k_sym = 0.5 * (k_fd(i, j) + k_fd(j, i));
            k_fd(i, j) = k_sym;
            k_fd(j, i) = k_sym;
        }
    }
}

// 单元体积对节点坐标的二阶导数。2x2x2 求积对三线性六面体体积精确，
// det(J) 对 J 的两个不同行元素求导给出下面的 Levi-Civita 形式。
void compute_volume_hessian(const Mat83& X, Mat2424& hessian) {
    hessian.setZero();
    const double g = 1.0 / std::sqrt(3.0);
    const double pts[2] = {-g, g};
    for (int ig = 0; ig < 2; ++ig) {
        for (int jg = 0; jg < 2; ++jg) {
            for (int kg = 0; kg < 2; ++kg) {
                Mat83 dn;
                for (int a = 0; a < 8; ++a) {
                    dn(a, 0) = kOneOverEight * kXiI[0][a]
                        * (1.0 + pts[jg] * kXiI[1][a]) * (1.0 + pts[kg] * kXiI[2][a]);
                    dn(a, 1) = kOneOverEight * kXiI[1][a]
                        * (1.0 + pts[ig] * kXiI[0][a]) * (1.0 + pts[kg] * kXiI[2][a]);
                    dn(a, 2) = kOneOverEight * kXiI[2][a]
                        * (1.0 + pts[ig] * kXiI[0][a]) * (1.0 + pts[jg] * kXiI[1][a]);
                }
                // J(i,j) = sum_a X(a,i) * dN_a/dxi_j
                const Matrix3d jac = X.transpose() * dn;
                for (int a = 0; a < 8; ++a) {
                    const Eigen::Vector3d ga = dn.row(a).transpose();
                    for (int b = 0; b < 8; ++b) {
                        const Eigen::Vector3d cross = ga.cross(dn.row(b).transpose());
                        for (int i = 0; i < 3; ++i) {
                            for (int k = 0; k < 3; ++k) {
                                if (i == k) continue;
                                const int m = 3 - i - k;
                                // Levi-Civita(i,k,m): (0,1,2) 及其轮换为 +1
                                const double sign = ((i + 1) % 3 == k) ? 1.0 : -1.0;
                                hessian(3 * a + i, 3 * b + k) +=
                                    sign * cross.dot(jac.row(m).transpose());
                            }
                        }
                    }
                }
            }
        }
    }
}

// 当前构形材料切线 V Bᵀ D B。
// B 为终点试算构形的应变算子: 偏应变取参考均值梯度按 F_bar 推前 (与
// compute_f0_reference_split 中的 b_dev 同一表达式), 体积应变取归一化的
// 当前体积梯度。Abaqus 的 abtdb 在两端都用该终点算子, 不含中点应变更新
// 的导数, 也不含旧应力旋转项的导数。
void compute_meanfield_abtdb_tangent(const Mat83& bii_0, const Vec24& u_np1,
                                     const Mat83& x_end, const Mat66& dmat,
                                     Mat2424& k_stress) {
    Matrix3d fbar = Matrix3d::Identity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int a = 0; a < 8; ++a) {
                fbar(i, j) += u_np1(3 * a + i) * bii_0(a, j);
            }
        }
    }
    double det_fbar = 0.0;
    Matrix3d fbar_inv;
    jacobian_inverse(fbar, det_fbar, fbar_inv);
    Mat83 gd;
    for (int a = 0; a < 8; ++a) {
        gd.row(a).noalias() = bii_0.row(a) * fbar_inv;
    }

    Mat83 gv;
    double volume = 0.0;
    calc_bbar_matrix(x_end, gv, volume);

    // Voigt 顺序 11,22,33,12,23,13, 剪切为工程剪应变 (与 form_b_matrix 一致)
    Mat624 b = Mat624::Zero();
    for (int a = 0; a < 8; ++a) {
        for (int k = 0; k < 3; ++k) {
            const int col = 3 * a + k;
            const double iso = (gv(a, k) - gd(a, k)) / 3.0;
            b(0, col) = iso;
            b(1, col) = iso;
            b(2, col) = iso;
            b(k, col) += gd(a, k);
        }
        b(3, 3 * a + 0) = gd(a, 1);
        b(3, 3 * a + 1) = gd(a, 0);
        b(4, 3 * a + 1) = gd(a, 2);
        b(4, 3 * a + 2) = gd(a, 1);
        b(5, 3 * a + 0) = gd(a, 2);
        b(5, 3 * a + 2) = gd(a, 0);
    }

    k_stress.noalias() = volume * (b.transpose() * (dmat * b));
}

void compute_meanfield_lbricd_tangent(const Mat83& bii_0, const Vec24& u_np1,
                                      const Mat83& x_end, const Vec6& sigma,
                                      Mat2424& k_geometry) {
    // 偏应力梯度: 参考均值梯度按 F_bar 推前 (与 compute_f0_reference_split
    // 中的 b_dev 同一表达式)
    Matrix3d fbar = Matrix3d::Identity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int a = 0; a < 8; ++a) {
                fbar(i, j) += u_np1(3 * a + i) * bii_0(a, j);
            }
        }
    }
    double det_fbar = 0.0;
    Matrix3d fbar_inv;
    jacobian_inverse(fbar, det_fbar, fbar_inv);
    Mat83 gd;
    for (int a = 0; a < 8; ++a) {
        gd.row(a).noalias() = bii_0.row(a) * fbar_inv;
    }

    // 当前体积与归一化体积梯度
    Mat83 gv;
    double volume = 0.0;
    calc_bbar_matrix(x_end, gv, volume);

    Mat2424 hessian;
    compute_volume_hessian(x_end, hessian);

    Matrix3d s_ten = Matrix3d::Zero();
    s_ten(0, 0) = sigma(0);
    s_ten(1, 1) = sigma(1);
    s_ten(2, 2) = sigma(2);
    s_ten(0, 1) = sigma(3);
    s_ten(1, 0) = sigma(3);
    s_ten(1, 2) = sigma(4);
    s_ten(2, 1) = sigma(4);
    s_ten(0, 2) = sigma(5);
    s_ten(2, 0) = sigma(5);
    const double pressure = (s_ten(0, 0) + s_ten(1, 1) + s_ten(2, 2)) / 3.0;
    const Matrix3d q = -volume * (s_ten - pressure * Matrix3d::Identity());

    k_geometry.setZero();
    for (int a = 0; a < 8; ++a) {
        const Eigen::Vector3d ga = gd.row(a).transpose();
        for (int b = 0; b < 8; ++b) {
            const Eigen::Vector3d gb = gd.row(b).transpose();
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    double value = 0.0;
                    if (i == j) {
                        const int o1 = (i + 1) % 3;
                        const int o2 = (i + 2) % 3;
                        value = q(i, i) * ga(i) * gb(i)
                            + 0.5 * (q(i, i) - q(o1, o1)) * ga(o1) * gb(o1)
                            + 0.5 * (q(i, i) - q(o2, o2)) * ga(o2) * gb(o2)
                            - 0.5 * q(o1, o2) * (ga(o1) * gb(o2) + ga(o2) * gb(o1));
                    } else {
                        const int k = 3 - i - j;
                        value = 0.5 * (q(i, i) + q(j, j)) * ga(j) * gb(i)
                            + 0.5 * q(j, k) * ga(k) * gb(i)
                            + q(i, j) * (ga(i) * gb(i) + ga(j) * gb(j)
                                         + 0.5 * ga(k) * gb(k))
                            + 0.5 * q(i, k) * ga(j) * gb(k);
                    }
                    const int row = 3 * a + i;
                    const int col = 3 * b + j;
                    k_geometry(row, col) = value
                        + pressure * (hessian(row, col) - volume * gv(a, i) * gv(b, j));
                }
            }
        }
    }
    // 对称化 (UEL 未声明 UNSYMM)
    for (int i = 0; i < 24; ++i) {
        for (int j = i + 1; j < 24; ++j) {
            const double k_sym = 0.5 * (k_geometry(i, j) + k_geometry(j, i));
            k_geometry(i, j) = k_sym;
            k_geometry(j, i) = k_sym;
        }
    }
}

// ===================================================================
// 诊断输出: 空间对数应变
// ===================================================================

// Fortran COMPUTE_SPATIAL_LOG_STRAIN: F = J_end J_ref^-1, LE = 0.5 log(F F^T)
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

}  // namespace

// ===================================================================
// 主入口: 对应 uel_implicit.for NLGEOM 分支 Phase A-G (MAT_MODEL=0)
// ===================================================================

C3D8LGElementResult compute_c3d8r_lg_element(
    const double* coords0, const double* u_trial, const double* u_n,
    const Component::C3D8LGState& state_n,
    double E, double nu, int invert_method, bool need_tangent,
    GeometryStressSource geometry_stress) {

    C3D8LGElementResult result;

    // ---- Phase A: 构形与几何检查 ----
    Mat83 x0, x_n, x_mid, x_np1;
    Vec24 u_np1_vec, u_n_vec, du_inc;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            const int idof = 3 * a + i;
            x0(a, i) = coords0[idof];
            u_n_vec(idof) = u_n[idof];
            u_np1_vec(idof) = u_trial[idof];
            du_inc(idof) = u_trial[idof] - u_n[idof];
            x_n(a, i) = x0(a, i) + u_n[idof];
            x_mid(a, i) = x_n(a, i) + 0.5 * du_inc(idof);
            x_np1(a, i) = x0(a, i) + u_trial[idof];
        }
    }

    // CHECK_HEX_CONFIGURATIONS: 中心 + 2x2x2 高斯点 detJ 全部为正
    {
        auto check_one = [](const Mat83& X, double& det_center, double& min_det) {
            Matrix3d jac;
            jacobian_at_point(0.0, 0.0, 0.0, X, jac, det_center);
            const double g = 1.0 / std::sqrt(3.0);
            min_det = det_center;
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    for (int k = 0; k < 2; ++k) {
                        double detj;
                        Matrix3d jac_gp;
                        jacobian_at_point(i ? g : -g, j ? g : -g, k ? g : -g, X, jac_gp, detj);
                        min_det = std::min(min_det, detj);
                    }
                }
            }
        };
        double det_ref, det_mid, det_np1, min_ref, min_mid, min_np1;
        check_one(x0, det_ref, min_ref);
        check_one(x_mid, det_mid, min_mid);
        check_one(x_np1, det_np1, min_np1);
        const double ref_tol = std::max(1.0e-12 * std::abs(det_ref), 1.0e-30);
        result.geom_ok = det_ref > ref_tol && min_ref > ref_tol
            && det_mid > ref_tol && min_mid > ref_tol
            && det_np1 > ref_tol && min_np1 > ref_tol;
        if (!result.geom_ok) {
            return result;
        }
    }

    // ---- Phase B: 参考构形 B-bar 与材料矩阵 ----
    Mat83 bii_0;
    double vol_0;
    calc_bbar_matrix(x0, bii_0, vol_0);
    const Matrix3d jac_ref = jacobian_center(x0);
    const double detj_ref = det3(jac_ref);
    Mat66 dmat;
    calc_dmat(dmat, E, nu);

    // ---- Phase C: 均值场运动学与空间应力 ----
    Mat624 b_n, b_mid, b_np1;
    double v_n, v_mid, v_np1;
    compute_mean_gradient_nl(x_n, b_n, v_n);
    compute_mean_gradient_nl(x_mid, b_mid, v_mid);
    compute_mean_gradient_nl(x_np1, b_np1, v_np1);
    Vec6 de_small;
    Matrix3d h_inc_nl, dr_nl;
    hughes_winget_kinematics(x_mid, du_inc, h_inc_nl, de_small, dr_nl);
    if (kUseRefbarStressUpdate) {
        compute_refbar_strain_rotation(bii_0, u_n_vec, u_np1_vec, h_inc_nl,
                                       de_small, dr_nl);
    }
    // S_n: 首增量为零, 其后为收敛的空间 Cauchy 应力
    const bool first_increment = !state_n.initialized;
    Vec6 s_n = Vec6::Zero();
    if (!first_increment) {
        for (int i = 0; i < 6; ++i) s_n(i) = state_n.stress[i];
    }
    Vec6 s_np1;
    update_stress_cauchy_hw(s_n, dr_nl, de_small, dmat, s_np1);
    // 剪应力 roundoff 截断 (相对法向应力尺度)
    {
        const double cutoff = 1.0e-12
            * std::max({1.0, std::abs(s_np1(0)), std::abs(s_np1(1)), std::abs(s_np1(2))});
        for (int i = 3; i < 6; ++i) {
            if (std::abs(s_np1(i)) < cutoff) s_np1(i) = 0.0;
        }
    }
    // 几何切线的应力来源: 由分析流程按增量内线性求解计数选择 (见头文件)。
    // 旋转后的收敛应力取自同一次应力更新的旋转项, 不含弹性增量。
    Vec6 s_geometry = s_np1;
    if (geometry_stress == GeometryStressSource::RotatedCommittedStress) {
        rotate_stress_cauchy(s_n, dr_nl, s_geometry);
    }

    // ---- Phase D/E: Puso §5.1 递推稳定化 ----
    // F_OLD: svars(49:60) / detJ_center(X_start)
    Eigen::Matrix<double, 3, 4> f_old = Eigen::Matrix<double, 3, 4>::Zero();
    double detj_hg_st = 0.0;
    if (!first_increment) {
        const Matrix3d jac_hg_st = jacobian_center(x_n);
        detj_hg_st = det3(jac_hg_st);
        for (int mode = 0; mode < 4; ++mode) {
            for (int dof = 0; dof < 3; ++dof) {
                f_old(dof, mode) = state_n.hg_force_q[mode * 3 + dof] / detj_hg_st;
            }
        }
    }
    Eigen::Matrix<double, 3, 4> f_new;
    Vec6 dalpha;
    Eigen::Matrix<double, 3, 4> vtilde_i;
    Vec24 f_stab;
    Mat2424 k_hg;
    double detj_stab_start = 0.0;
    compute_puso51_recursive_stab(x_n, du_inc, dmat, f_old, invert_method,
                                  f_new, dalpha, vtilde_i, f_stab, k_hg,
                                  detj_stab_start);
    Vec6 alpha_eas = Vec6::Zero();
    if (!first_increment) {
        for (int i = 0; i < 6; ++i) alpha_eas(i) = state_n.alpha_eas[i];
    }
    alpha_eas += dalpha;

    // 累计稳定化能量 (诊断)
    double elastic_inc = 0.0, stab_e_inc = 0.0;
    compute_energy_puso(s_n, s_np1, de_small, f_old, f_new, vtilde_i,
                        elastic_inc, stab_e_inc);
    stab_e_inc *= detj_stab_start;
    const double stab_e = first_increment ? stab_e_inc
        : state_n.stab_energy + stab_e_inc;

    // ---- Phase F: 残差与切线 ----
    const double v_curr = v_np1;
    Vec24 f_0;
    if (kUseReferenceSplitMeanforce) {
        compute_f0_reference_split(bii_0, u_np1_vec, x_np1, s_np1, v_curr, f_0);
    } else {
        compute_f0_nlgeom(b_np1, s_np1, v_curr, f_0);
    }
    const Vec24 f_int = f_0 + f_stab;
    for (int i = 0; i < 24; ++i) result.f_int[i] = f_int(i);

    if (need_tangent) {
        // 均值场切线按两条导数路径分别求值后相加 。
        Mat2424 k_stress, k_geometry;
        if (kUseReferenceSplitMeanforce) {
            compute_meanfield_abtdb_tangent(bii_0, u_np1_vec, x_np1, dmat,
                                            k_stress);
        } else {
            compute_meanfield_fd_tangent(x0, bii_0, x_n, du_inc, s_n, dmat,
                                         kUseRefbarStressUpdate,
                                         kUseReferenceSplitMeanforce, s_np1,
                                         MeanfieldPath::StressDerivative, k_stress);
        }
        if (kUseReferenceSplitMeanforce) {
            compute_meanfield_lbricd_tangent(bii_0, u_np1_vec, x_np1, s_geometry,
                                             k_geometry);
        } else {
            compute_meanfield_fd_tangent(x0, bii_0, x_n, du_inc, s_n, dmat,
                                         kUseRefbarStressUpdate,
                                         kUseReferenceSplitMeanforce, s_geometry,
                                         MeanfieldPath::GeometryDerivative,
                                         k_geometry);
        }
        const Mat2424 k_uu = k_stress + k_geometry;
        const Mat2424 k_t = k_uu + k_hg;
        for (int i = 0; i < 24; ++i) {
            for (int j = 0; j < 24; ++j) {
                result.ke[i * 24 + j] = k_t(i, j);
                result.ke_mean_stress[i * 24 + j] = k_stress(i, j);
                result.ke_mean_geometry[i * 24 + j] = k_geometry(i, j);
            }
        }
        result.tangent_valid = true;
        result.mean_split_valid = true;
    }

    // ---- 诊断输出: 空间对数应变与当前体积 ----
    const Matrix3d jac_np1 = jacobian_center(x_np1);
    Vec6 le_spatial;
    compute_spatial_log_strain(jac_ref, jac_np1, le_spatial);
    // Abaqus 的 LE 迹使用单元总体积比，而非中心点 Jacobian 体积比。
    // 只修正输出应变法向分量的各向同性体积部分，不参与应力更新或切线。
    const double j_center = det3(jac_np1) / detj_ref;
    const double j_volume = v_np1 / vol_0;
    const double volume_correction = (std::log(j_volume) - std::log(j_center)) / 3.0;
    for (int i = 0; i < 3; ++i) le_spatial(i) += volume_correction;

    // ---- Phase G: trial 状态 (NEED_STATE_UPDATE 语义, 收敛后由调用方提交) ----
    Component::C3D8LGState& trial = result.trial;
    for (int i = 0; i < 6; ++i) {
        trial.stress[i] = s_np1(i);
        trial.alpha_eas[i] = alpha_eas(i);
        trial.le_strain[i] = le_spatial(i);
    }
    // Q = DETJ_STAB_START * F_NEW_HG, mode-major 存储 (对应 svars 49:60)
    for (int mode = 0; mode < 4; ++mode) {
        for (int dof = 0; dof < 3; ++dof) {
            trial.hg_force_q[mode * 3 + dof] = detj_stab_start * f_new(dof, mode);
        }
    }
    if (first_increment) {
        for (int i = 0; i < 24; ++i) trial.x0[i] = coords0[i];
    } else {
        for (int i = 0; i < 24; ++i) trial.x0[i] = state_n.x0[i];
    }
    trial.stab_energy = stab_e;
    // EVOL = detJ_center(X_NP1) * WG (对应 vuel debug CSV 的 evol_val)
    trial.evol = det3(jac_np1) * kWG;
    trial.initialized = true;

    return result;
}

}  // namespace c3d8r_lg
