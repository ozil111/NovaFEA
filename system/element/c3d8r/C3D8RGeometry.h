// C3D8RGeometry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 *
 * C3D8R 单元公共几何层：UL (Hughes-Winget)、TL Reduced Polynomial 与
 * TL Hyperfoam 三条运动学路径共用的参考均值梯度、当前真实体积及其导数、
 * 平均/体积修正变形梯度以及偏应变/体积空间梯度。
 */
#pragma once

#include <Eigen/Dense>

namespace c3d8r_geometry {

using Matrix3d = Eigen::Matrix3d;
using Mat83 = Eigen::Matrix<double, 8, 3>;
using Mat84 = Eigen::Matrix<double, 8, 4>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec24 = Eigen::Matrix<double, 24, 1>;
using Mat2424 = Eigen::Matrix<double, 24, 24>;

double det3(const Matrix3d& J);

// Fortran JACOBIAN_INVERSE（伴随矩阵转置惯例 = 标准逆）
void jacobian_inverse(const Matrix3d& J, double& detj, Matrix3d& Jinv);

// Fortran JACOBIAN_CENTER: J(i,j) = dX_i/dxi_j（共享 hex8 形函数导数）
Matrix3d jacobian_center(const Mat83& coords);

// Fortran JACOBIAN_AT_POINT
void jacobian_at_point(double xi, double eta, double zeta,
                       const Mat83& X, Matrix3d& JAC, double& detj);

// Fortran CALC_B_BAR / CALC_VOL_BBAR
void calc_b_bar_col(double* out8, const double* y, const double* z);
double calc_vol_bbar(const double* b1i, const double* x8);

// 归一化参考/当前均值梯度 B0 = B_raw / V (8x3) 与单元体积 V
void calc_bbar_matrix(const Mat83& X, Mat83& bii, double& vol);

// 当前构形真实体积 V(x) 及其对节点坐标的一阶导数
struct CurrentVolume {
    double volume = 0.0;      // V = ∫ dV（三线性精确体积）
    Mat83 grad_volume;        // ∂V/∂x_A（未归一化）
    Mat83 volume_gradient;    // v_A = (1/V) ∂V/∂x_A
};
void current_volume_geometry(const Mat83& X, CurrentVolume& out);

// Fortran CURRENT_VOLUME_DELTA_PUSO53: 位移形式体积增量 (V(X0+u)-V0)/V0，
// 保留小变形下的数值精度（避免 V/V0-1 的相消）
double current_volume_delta(const Mat83& x0, const Vec24& u, double vol_0);

// 单元体积对节点坐标的二阶导数 H_AB = ∂²V/∂x_A∂x_B
void volume_hessian(const Mat83& X, Mat2424& hessian);

// 平均变形梯度 F_bar = I + u B0（B0 为参考均值梯度，8x3）
Matrix3d mean_deformation_gradient(const Mat83& bii_0, const Vec24& u_total);

// 体积修正变形梯度 F* = (J_V / det F_bar)^(1/3) F_bar；j_corr 返回缩放因子
Matrix3d volume_corrected_deformation(const Matrix3d& f_bar, double j_vol,
                                      double j_bar, double* j_corr = nullptr);

// 偏应变空间梯度 g_A = B0_A F_bar^{-1}（行向量）
Mat83 deviatoric_gradient(const Mat83& bii_0, const Matrix3d& f_bar_inv);

// Fortran EIG_3X3_SYMMETRIC + COMPUTE_SPATIAL_LOG_STRAIN
void eig_3x3_symmetric(const Matrix3d& A, double eval[3], Matrix3d& evect);
void compute_spatial_log_strain(const Matrix3d& jac_ref, const Matrix3d& jac_end,
                                Vec6& le_spatial);

}  // namespace c3d8r_geometry
