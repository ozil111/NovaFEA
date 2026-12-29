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

#include "C3D8RGeometry.h"
#include "C3D8RSharedKernels.h"
#include "C3D8RLGConstants.h"
#include "element/ElementGeometryCheck.h"
#include "element/hex8/Hex8Geometry.h"

#include "element/large_deformation/HughesWinget.h"
#include "element/large_deformation/SpatialOperator.h"
#include "element/large_deformation/SpatialTangent.h"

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
namespace ld = element::large_deformation;
namespace geom = c3d8r_geometry;
using namespace c3d8r_hyper_shared;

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

// ===================================================================
// Puso §5.1 均值场运动学/应力 (uel_implicit_puso.for / material.for)
// ===================================================================

// Fortran COMPUTE_MEAN_GRADIENT_NL
void compute_mean_gradient_nl(const Mat83& X, Mat624& B, double& V) {
    Mat83 bii;
    geom::calc_bbar_matrix(X, bii, V);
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
    // F_bar_np1 = I + u_np1 B0
    const Matrix3d fbar = geom::mean_deformation_gradient(bii_0, u_np1);
    double det_fbar = 0.0;
    Matrix3d fbar_inv;
    geom::jacobian_inverse(fbar, det_fbar, fbar_inv);
    // 偏应变梯度: 参考均值梯度按 F_bar 推前
    const Mat83 b_dev = geom::deviatoric_gradient(bii_0, fbar_inv);
    // 体积梯度: 当前体积平均梯度 v_A = (1/V) ∂V/∂x_A
    geom::CurrentVolume current;
    geom::current_volume_geometry(x_end, current);
    // 公共内力 f_A = w·(s·g_A + p·v_A)，w = V_end
    const Matrix3d sigma_ten = ld::stress_from_voigt(sigma);
    for (int a = 0; a < 8; ++a) {
        f0.segment<3>(3 * a) =
            ld::internal_force(sigma_ten, b_dev.row(a).transpose(),
                               current.volume_gradient.row(a).transpose(),
                               v_end);
    }
}

// Fortran HUGHES_WINGET_KINEMATICS
void hughes_winget_kinematics(const Mat83& x_mid, const Vec24& du,
                              Matrix3d& h_inc, Vec6& de, Matrix3d& dr) {
    Mat83 bii_avg;
    double v_mid;
    geom::calc_bbar_matrix(x_mid, bii_avg, v_mid);
    Matrix3d h_avg = Matrix3d::Zero();
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            for (int a = 0; a < 8; ++a) {
                h_avg(i, j) += du(3 * a + i) * bii_avg(a, j);
            }
        }
    }
    h_inc = h_avg;
    // 公共算子: de = sym(H)（Voigt 工程剪）与 Cayley 旋转
    de = ld::symmetric_strain_increment(h_avg);
    dr = ld::cayley_rotation(h_avg);
}

// Fortran COMPUTE_REFBAR_STRAIN_ROTATION (T07 LG 参考均值梯度运动学)
void compute_refbar_strain_rotation(const Mat83& bii_0, const Vec24& u_n,
                                    const Vec24& u_np1, const Matrix3d& h_vol,
                                    Vec6& de, Matrix3d& dr) {
    const Matrix3d fbar_n = geom::mean_deformation_gradient(bii_0, u_n);
    const Matrix3d fbar_np1 = geom::mean_deformation_gradient(bii_0, u_np1);
    const Matrix3d dfbar = fbar_np1 - fbar_n;
    const Matrix3d fbar_mid = 0.5 * (fbar_n + fbar_np1);
    double det_mid;
    Matrix3d fbar_mid_inv;
    geom::jacobian_inverse(fbar_mid, det_mid, fbar_mid_inv);
    const Matrix3d h_ref = dfbar * fbar_mid_inv;

    const double tr_ref = h_ref(0, 0) + h_ref(1, 1) + h_ref(2, 2);
    const double tr_vol = h_vol(0, 0) + h_vol(1, 1) + h_vol(2, 2);
    Matrix3d de_ten;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            de_ten(i, j) = 0.5 * (h_ref(i, j) + h_ref(j, i));
        }
    }
    de_ten(0, 0) += (tr_vol - tr_ref) / 3.0;
    de_ten(1, 1) += (tr_vol - tr_ref) / 3.0;
    de_ten(2, 2) += (tr_vol - tr_ref) / 3.0;
    // 公共算子: 对称张量 -> Voigt 工程剪；Cayley 旋转取参考均值梯度的自旋
    de = ld::symmetric_strain_increment(de_ten);
    dr = ld::cayley_rotation(h_ref);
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

// 当前构形材料切线 V Bᵀ D B。
// B 为终点试算构形的应变算子: 偏应变取参考均值梯度按 F_bar 推前 (与
// compute_f0_reference_split 中的 b_dev 同一表达式), 体积应变取归一化的
// 当前体积梯度。Abaqus 的 abtdb 在两端都用该终点算子, 不含中点应变更新
// 的导数, 也不含旧应力旋转项的导数。
void compute_meanfield_abtdb_tangent(const Mat83& bii_0, const Vec24& u_np1,
                                     const Mat83& x_end, const Mat66& dmat,
                                     Mat2424& k_stress) {
    const Matrix3d fbar = geom::mean_deformation_gradient(bii_0, u_np1);
    double det_fbar = 0.0;
    Matrix3d fbar_inv;
    geom::jacobian_inverse(fbar, det_fbar, fbar_inv);
    // 偏应变梯度 gd: 参考均值梯度按 F_bar 推前
    const Mat83 gd = geom::deviatoric_gradient(bii_0, fbar_inv);
    // 体积应变梯度 gv: 归一化的当前体积梯度
    geom::CurrentVolume current;
    geom::current_volume_geometry(x_end, current);
    const Mat83& gv = current.volume_gradient;
    const double volume = current.volume;

    // 公共材料切线块 w·B̄_Aᵀ·D·B̄_B（Voigt 顺序 11,22,33,12,23,13，工程剪）
    k_stress.setZero();
    for (int a = 0; a < 8; ++a) {
        for (int b = 0; b < 8; ++b) {
            k_stress.block<3, 3>(3 * a, 3 * b) = ld::material_tangent_block(
                gd.row(a).transpose(), gv.row(a).transpose(),
                gd.row(b).transpose(), gv.row(b).transpose(), dmat, volume);
        }
    }
}

void compute_meanfield_lbricd_tangent(const Mat83& bii_0, const Vec24& u_np1,
                                      const Mat83& x_end, const Vec6& sigma,
                                      Mat2424& k_geometry) {
    // 偏应力梯度: 参考均值梯度按 F_bar 推前 (与 compute_f0_reference_split
    // 中的 b_dev 同一表达式)
    const Matrix3d fbar = geom::mean_deformation_gradient(bii_0, u_np1);
    double det_fbar = 0.0;
    Matrix3d fbar_inv;
    geom::jacobian_inverse(fbar, det_fbar, fbar_inv);
    const Mat83 gd = geom::deviatoric_gradient(bii_0, fbar_inv);

    // 当前体积与归一化体积梯度
    geom::CurrentVolume current;
    geom::current_volume_geometry(x_end, current);
    const Mat83& gv = current.volume_gradient;
    const double volume = current.volume;

    Mat2424 hessian;
    geom::volume_hessian(x_end, hessian);

    const Matrix3d s_ten = ld::stress_from_voigt(sigma);
    const double pressure = (s_ten(0, 0) + s_ten(1, 1) + s_ten(2, 2)) / 3.0;
    const Matrix3d deviatoric = s_ten - pressure * Matrix3d::Identity();

    // 公共几何切线: w·G(g_A,g_B,s) + (w·p)·L_AB，
    // L_AB = ∂²lnV/∂x∂x = Hᵥ/V − v·vᵀ
    k_geometry.setZero();
    for (int a = 0; a < 8; ++a) {
        const Eigen::Vector3d ga = gd.row(a).transpose();
        for (int b = 0; b < 8; ++b) {
            const Eigen::Vector3d gb = gd.row(b).transpose();
            Matrix3d l_ab;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    l_ab(i, j) = hessian(3 * a + i, 3 * b + j) / volume
                        - gv(a, i) * gv(b, j);
                }
            }
            k_geometry.block<3, 3>(3 * a, 3 * b) =
                ld::geometric_tangent_block(ga, gb, deviatoric, volume)
                + ld::pressure_tangent_block(volume * pressure, l_ab);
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

    // 统一几何采样 (center + 8 Gauss + 8 corners): reference / midpoint / endpoint.
    {
        auto check_config = [&](const Mat83& X, element::Configuration config) {
            double raw[24];
            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) raw[3 * a + i] = X(a, i);
            }
            return element::check_geometry_configuration(
                element::hex8::geometry_spec(), raw, config,
                &result.evaluation_failure);
        };
        if (!check_config(x0, element::Configuration::Reference) ||
            !check_config(x_mid, element::Configuration::TrialMidpoint) ||
            !check_config(x_np1, element::Configuration::TrialEndpoint)) {
            return result;
        }
    }

    // CHECK_HEX_CONFIGURATIONS: 保留 C3D8R 相对参考构形的体积阈值
    // (中心 + 2x2x2 高斯点 detJ > 1e-12 * |det_ref_center|).
    {
        auto check_one = [](const Mat83& X, double& det_center, double& min_det) {
            Matrix3d jac;
            geom::jacobian_at_point(0.0, 0.0, 0.0, X, jac, det_center);
            const double g = 1.0 / std::sqrt(3.0);
            min_det = det_center;
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    for (int k = 0; k < 2; ++k) {
                        double detj;
                        Matrix3d jac_gp;
                        geom::jacobian_at_point(i ? g : -g, j ? g : -g, k ? g : -g, X, jac_gp, detj);
                        min_det = std::min(min_det, detj);
                    }
                }
            }
        };
        double det_ref, det_mid, det_np1, min_ref, min_mid, min_np1;
        check_one(x0, det_ref, min_ref);
        check_one(x_mid, det_mid, min_mid);
        check_one(x_np1, det_np1, min_np1);
        const double ref_tol = 1.0e-12 * det_ref;
        const bool ref_ok = det_ref > ref_tol && min_ref > ref_tol;
        const bool mid_ok = det_mid > ref_tol && min_mid > ref_tol;
        const bool end_ok = det_np1 > ref_tol && min_np1 > ref_tol;
        if (!ref_ok || !mid_ok || !end_ok) {
            const element::Configuration config =
                !ref_ok ? element::Configuration::Reference
                : !mid_ok ? element::Configuration::TrialMidpoint
                          : element::Configuration::TrialEndpoint;
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Kinematics, config,
                "C3D8R relative reference-volume threshold failed "
                "(center/Gauss detJ <= 1e-12 * |detJ_ref_center|)");
            return result;
        }
    }
    result.eval_ok = true;

    // ---- Phase B: 参考构形 B-bar 与材料矩阵 ----
    Mat83 bii_0;
    double vol_0;
    geom::calc_bbar_matrix(x0, bii_0, vol_0);
    const Matrix3d jac_ref = geom::jacobian_center(x0);
    const double detj_ref = geom::det3(jac_ref);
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
    // 公共算子: Cauchy 应力增量更新 σ = dR σ_n dRᵀ + C:de
    const ld::HughesWingetUpdate stress_update = ld::update_stress(
        dr_nl, de_small, ld::stress_from_voigt(s_n), dmat);
    s_np1 = ld::stress_to_voigt(stress_update.trial_stress);
    // 剪应力 roundoff 截断 (相对法向应力尺度)
    {
        const double cutoff = 1.0e-12
            * std::max({1.0, std::abs(s_np1(0)), std::abs(s_np1(1)), std::abs(s_np1(2))});
        for (int i = 3; i < 6; ++i) {
            if (std::abs(s_np1(i)) < cutoff) s_np1(i) = 0.0;
        }
    }
    // 几何切线的应力来源: 由分析流程按增量内线性求解计数选择 (见头文件)，
    // 按公共选择规则取试算应力或同一次应力更新的旋转项 (不含弹性增量)。
    const Vec6 s_geometry = ld::stress_to_voigt(ld::select_geometry_stress(
        geometry_stress, stress_update.trial_stress,
        stress_update.rotated_stress));

    // ---- Phase D/E: Puso §5.1 递推稳定化 ----
    // F_OLD: svars(49:60) / detJ_center(X_start)
    Eigen::Matrix<double, 3, 4> f_old = Eigen::Matrix<double, 3, 4>::Zero();
    double detj_hg_st = 0.0;
    if (!first_increment) {
        const Matrix3d jac_hg_st = geom::jacobian_center(x_n);
        detj_hg_st = geom::det3(jac_hg_st);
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
    const Matrix3d jac_np1 = geom::jacobian_center(x_np1);
    Vec6 le_spatial;
    geom::compute_spatial_log_strain(jac_ref, jac_np1, le_spatial);
    // Abaqus 的 LE 迹使用单元总体积比，而非中心点 Jacobian 体积比。
    // 只修正输出应变法向分量的各向同性体积部分，不参与应力更新或切线。
    const double j_center = geom::det3(jac_np1) / detj_ref;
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
    trial.evol = geom::det3(jac_np1) * kWG;
    trial.initialized = true;

    return result;
}

}  // namespace c3d8r_lg
