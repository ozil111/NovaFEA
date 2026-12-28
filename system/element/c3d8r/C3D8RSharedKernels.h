// C3D8RSharedKernels.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <Eigen/Dense>

// -------------------------------------------------------------------
// **C3D8R 共享稳定化/EAS 例程** (UL / TL Reduced Polynomial / TL Hyperfoam)
// 移植自 extern/vuel/src/uel_implicit_geom/_linalg/_material/_eas_k.for
// 与 uel_implicit_puso.for 的 COMPUTE_PUSO51_RECURSIVE_STAB（Puso §5.1
// Appendix-B 精确递推内核，供 §5.3 总位移回放与 §5.1 递推稳定化共用）。
// 公共几何例程 (参考均值梯度、当前体积/梯度/Hessian、F_bar/F*/g/v、
// 空间对数应变) 统一由 C3D8RGeometry 提供。
// -------------------------------------------------------------------

namespace c3d8r_hyper_shared {

using Mat83 = Eigen::Matrix<double, 8, 3>;
using Mat84 = Eigen::Matrix<double, 8, 4>;
using Mat66 = Eigen::Matrix<double, 6, 6>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec24 = Eigen::Matrix<double, 24, 1>;
using Mat2424 = Eigen::Matrix<double, 24, 24>;
using Matrix3d = Eigen::Matrix3d;

// Fortran HOURGLASS_SHAPE_VECTORS
void hourglass_shape_vectors(const Mat83& bii, const Mat83& coords, Mat84& gammas);

// Fortran CALC_DDSDDE
void calc_dmat(Mat66& D, double E, double nu);

// Fortran GET_CMTXH（USE_EXACT_J0_INV=FALSE, USE_DIAGONAL_J0_INV=TRUE）
void get_cmtxh(const Mat66& D, const Matrix3d& fjac, double detj,
               Mat66& cmtxh, Matrix3d& hat_j0_inv, double& rj);

// Fortran CALC_K_MATRICES（APPLY_KMAT_SYM_PROJECTION=FALSE）
void calc_k_matrices(const Mat66& c_tilde, double vol, double geom_k_scale,
                     Eigen::Matrix<double, 3, 3> Kmat[4][4],
                     Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                     Mat66& Kaa);

void invert_6x6_full(const Mat66& A, Mat66& Ainv);
void invert_6x6_diagonal(const Mat66& A, Mat66& Ainv);
void invert_6x6(const Mat66& A, int invert_method, Mat66& Ainv);

// Fortran COMPUTE_KI_MATRICES / COMPUTE_CONDENSED_KIJ / COMPUTE_DELTA_FI
//       / COMPUTE_VI_HG / COMPUTE_DELTA_ALPHA / COMPUTE_FSTAB_INCR
void compute_ki_matrices(const Eigen::Matrix<double, 3, 3> Kmat[4][4],
                         const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                         const Mat66& K_aa_inv, const Mat84& gammas,
                         const Matrix3d& jac_ref,
                         Eigen::Matrix<double, 3, 24> K_I[4]);
void compute_condensed_kij(const Eigen::Matrix<double, 3, 3> Kmat[4][4],
                           const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                           const Mat66& K_aa_inv,
                           Eigen::Matrix<double, 3, 3> K_cond[4][4]);
void compute_delta_fi(const Eigen::Matrix<double, 3, 24> K_I[4],
                      const Vec24& du_inc, Eigen::Matrix<double, 3, 4>& df_i);
void compute_vi_hg(const Mat84& gammas, const Vec24& du_inc,
                   const Matrix3d& jac_ref,
                   Eigen::Matrix<double, 3, 4>& v_i,
                   Eigen::Matrix<double, 3, 4>& vtilde_i);
void compute_delta_alpha(const Mat66& K_aa_inv,
                         const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                         const Eigen::Matrix<double, 3, 4>& vtilde_i,
                         Vec6& dalpha);
void compute_fstab_incr(const Mat84& gammas, const Matrix3d& jac_ref,
                        const Eigen::Matrix<double, 3, 4>& f_i_n, Vec24& f_stab);

// Fortran COMPUTE_K_HG（单点路径）
void compute_k_hg(const Eigen::Matrix<double, 3, 3> Kmat[4][4],
                  const Eigen::Matrix<double, 6, 3> K_alpha_u[4],
                  const Mat66& K_aa_inv, const Mat84& gammas,
                  const Matrix3d& jac_ref, double detj_ref,
                  const Mat83& x_start, Mat2424& K_hg);

// Fortran COMPUTE_PUSO51_RECURSIVE_STAB（Appendix-B 精确递推内核；
// §5.3 回放路径以 x_start=X0、du_inc=总位移、f_old=0 调用）
void compute_puso51_recursive_stab(const Mat83& x_start, const Vec24& du_inc,
                                   const Mat66& dmat_hg,
                                   const Eigen::Matrix<double, 3, 4>& f_old,
                                   int invert_method,
                                   Eigen::Matrix<double, 3, 4>& f_new,
                                   Vec6& dalpha,
                                   Eigen::Matrix<double, 3, 4>& vtilde_i,
                                   Vec24& f_stab, Mat2424& k_stab,
                                   double& detj_start);

// 公共几何（参考均值梯度、当前体积/梯度/Hessian、空间对数应变）见
// C3D8RGeometry.h；本模块只保留 C3D8R 沙漏稳定化/EAS 递推内核。

}  // namespace c3d8r_hyper_shared
