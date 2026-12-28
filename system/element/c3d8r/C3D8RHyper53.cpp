// C3D8RHyper53.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * C3D8R 超弹 (NLGEOM) 单元内核 — Puso (2000) §5.3 总位移超弹。
 * 移植源: extern/vuel/src/uel_implicit_puso53.for (UEL_PUSO53_DRIVER 生产路径)
 *         uel_implicit_puso53_const.for (_const: N3 本构)
 *         uel_implicit_puso53_vol.for   (_vol: 精确三线性体积算子)
 *         uel_implicit_puso53_mf_tan.for(_mf_tan: 解析均值场切线)
 *         uel_implicit_puso53_stab.for / uel_implicit_puso.for (§5.1 回放内核)
 *
 * 移植约定:
 *   - 节点位移/坐标采用 node-major 布局 idx = A*3 + i (A=节点 0..7, i=分量 0..2)。
 *   - Voigt 应力顺序 11,22,33,12,23,13 (UEL 生产约定; 剪应为张量分量)。
 *   - 仅移植生产开关组合生效路径（见 C3D8RHyper53.h 注释），死分支不移植。
 */

#include "C3D8RHyper53.h"

#include "C3D8RSharedKernels.h"
#include "element/hex8/Hex8Geometry.h"
#include "material/hyperfoam/HyperfoamKernel.h"

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <vector>

namespace c3d8r_hyper53 {
namespace {

using namespace c3d8r_hyper_shared;
using Eigen::Matrix3d;
using Mat83 = Eigen::Matrix<double, 8, 3>;
using Mat66 = Eigen::Matrix<double, 6, 6>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec24 = Eigen::Matrix<double, 24, 1>;
using Mat2424 = Eigen::Matrix<double, 24, 24>;

// ===================================================================
// 体积/几何算子 (uel_implicit_puso53_vol.for)
// ===================================================================

// Fortran CURRENT_VOLUME_GRADIENT_PUSO53: 精确三线性体积与 dV/dx_A
// （GRAD_VOL 为未除以体积的积分梯度，对应 Fortran GRAD_VOL/BiI_CURR_RAW）
void current_volume_gradient(const Mat83& X, double& vol, Mat83& grad_vol) {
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
            grad_vol(a, j) = raw[j][a];
        }
    }
}

// Fortran CURRENT_VOLUME_DELTA_PUSO53: 位移形式体积增量 (V(X0+u)-V0)/V0
double current_volume_delta(const Mat83& x0, const Vec24& u, double vol_0) {
    double u1[8], u2[8], u3[8], x1[8];
    for (int a = 0; a < 8; ++a) {
        u1[a] = u(3 * a + 0);
        u2[a] = u(3 * a + 1);
        u3[a] = u(3 * a + 2);
        x1[a] = x0(a, 0) + u1[a];
    }
    double b0[8], t1[8], t2[8], t3[8];
    double y2_0[8], y3_0[8], y2_u[8], y3_u[8];
    for (int a = 0; a < 8; ++a) {
        y2_0[a] = x0(a, 1);
        y3_0[a] = x0(a, 2);
        y2_u[a] = u2[a];
        y3_u[a] = u3[a];
    }
    calc_b_bar_col(b0, y2_0, y3_0);
    calc_b_bar_col(t1, y2_u, y3_0);
    calc_b_bar_col(t2, y2_0, y3_u);
    calc_b_bar_col(t3, y2_u, y3_u);
    double sum1 = 0.0, sum2 = 0.0;
    for (int a = 0; a < 8; ++a) {
        const double db = t1[a] + t2[a] + t3[a];
        sum1 += u1[a] * b0[a];
        sum2 += x1[a] * db;
    }
    return (sum1 + sum2) / vol_0;
}

// Fortran COMPUTE_F0_CURRENT_PUSO53: F_0(A,i) = sum_j GRAD_VOL(A,j)*SIGMA(i,j)
void compute_f0_current(const Matrix3d& sigma, const Mat83& grad_vol, Vec24& f0) {
    f0.setZero();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            double s = 0.0;
            for (int j = 0; j < 3; ++j) {
                s += sigma(i, j) * grad_vol(a, j);
            }
            f0(3 * a + i) = s;
        }
    }
}

// Fortran VOLUME_GRADIENT_DG: dG(A,j)/du(B,K)（CALC_B_BAR 双线性闭式）
void volume_gradient_dg(const Mat83& X, int b_node, int k_comp, Mat83& dg) {
    double x1[8], x2[8], x3[8], eb[8];
    for (int a = 0; a < 8; ++a) {
        x1[a] = X(a, 0);
        x2[a] = X(a, 1);
        x3[a] = X(a, 2);
        eb[a] = 0.0;
    }
    eb[b_node] = 1.0;
    dg.setZero();
    double col[8];
    if (k_comp == 0) {
        calc_b_bar_col(col, x3, eb); for (int a = 0; a < 8; ++a) dg(a, 1) = col[a];
        calc_b_bar_col(col, eb, x2); for (int a = 0; a < 8; ++a) dg(a, 2) = col[a];
    } else if (k_comp == 1) {
        calc_b_bar_col(col, eb, x3); for (int a = 0; a < 8; ++a) dg(a, 0) = col[a];
        calc_b_bar_col(col, x1, eb); for (int a = 0; a < 8; ++a) dg(a, 2) = col[a];
    } else {
        calc_b_bar_col(col, x2, eb); for (int a = 0; a < 8; ++a) dg(a, 0) = col[a];
        calc_b_bar_col(col, eb, x1); for (int a = 0; a < 8; ++a) dg(a, 1) = col[a];
    }
}

// ===================================================================
// 生产均值场残差 (uel_implicit_puso53_mf_tan.for EVALUATE_TRUE_VOLUME_MEANFIELD,
// 仅 USE_STATE_FORMULA=T036/T041 分支；含 T05c 偏量交叉项)
// ===================================================================

void evaluate_true_volume_meanfield(const Mat83& x0, const Vec24& u_total,
                                    const Mat83& bii_0, double vol_0,
                                    const Hyper53Params& m, Vec24& f0) {
    Mat83 x, grad_vol;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            x(a, i) = x0(a, i) + u_total(3 * a + i);
        }
    }
    double vol;
    current_volume_gradient(x, vol, grad_vol);
    const double jv_m1 = current_volume_delta(x0, u_total, vol_0);
    const double j_vol = vol / vol_0;

    // 均值梯度变形 F_bar = I + u.B0（B0 = BiI_0）
    Matrix3d f_bar = Matrix3d::Identity();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                f_bar(i, j) += u_total(3 * a + i) * bii_0(a, j);
            }
        }
    }
    double det_fbar;
    Matrix3d f_bar_inv;
    jacobian_inverse(f_bar, det_fbar, f_bar_inv);
    Matrix3d bbar_c = std::pow(det_fbar, -2.0 / 3.0) * (f_bar * f_bar.transpose());
    const double trb_c = bbar_c.trace();
    double w1_cur, w11_unused;
    mat102_rpoly::distortional_moduli(trb_c - 3.0, m, w1_cur, w11_unused);
    Matrix3d s_dev = bbar_c;
    s_dev(0, 0) -= trb_c / 3.0;
    s_dev(1, 1) -= trb_c / 3.0;
    s_dev(2, 2) -= trb_c / 3.0;
    s_dev *= (2.0 * w1_cur / j_vol);
    double pressure, dp_dj, w_vol;
    mat102_rpoly::volume_response_jm1(jv_m1, m, pressure, dp_dj, w_vol);
    Matrix3d sigma = s_dev;
    sigma(0, 0) += pressure;
    sigma(1, 1) += pressure;
    sigma(2, 2) += pressure;
    compute_f0_current(sigma, grad_vol, f0);
    // 偏量交叉项: (V*B_dev - G) s_dev^T，B_dev = B0 * F_bar^-1
    Mat83 b_dev;
    for (int a = 0; a < 8; ++a) {
        b_dev.row(a).noalias() = bii_0.row(a) * f_bar_inv;
    }
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                f0(3 * a + i) += (vol * b_dev(a, j) - grad_vol(a, j)) * s_dev(i, j);
            }
        }
    }
}

// ===================================================================
// 解析均值场切线 (uel_implicit_puso53_mf_tan.for
// MEANFIELD_TANGENT_STATE_FORMULA; 生产模式 MEANFIELD_TANGENT_USES_ANALYTIC)
// ===================================================================

void meanfield_tangent_state_formula(const Mat83& x0, const Vec24& u_total,
                                     const Mat83& bii_0, double vol_0,
                                     const Hyper53Params& m, Mat2424& k_mf) {
    Mat83 x, grad_vol;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            x(a, i) = x0(a, i) + u_total(3 * a + i);
        }
    }
    double vol;
    current_volume_gradient(x, vol, grad_vol);
    const double jv_m1 = current_volume_delta(x0, u_total, vol_0);
    const double j_vol = vol / vol_0;
    k_mf.setZero();

    Matrix3d f_bar = Matrix3d::Identity();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                f_bar(i, j) += u_total(3 * a + i) * bii_0(a, j);
            }
        }
    }
    double det_fbar;
    Matrix3d f_bar_inv;
    jacobian_inverse(f_bar, det_fbar, f_bar_inv);
    Matrix3d bbar_c = std::pow(det_fbar, -2.0 / 3.0) * (f_bar * f_bar.transpose());
    const double trb_c = bbar_c.trace();
    double w1, w11;
    mat102_rpoly::distortional_moduli(trb_c - 3.0, m, w1, w11);

    Mat83 b_dev;
    for (int a = 0; a < 8; ++a) {
        b_dev.row(a).noalias() = bii_0.row(a) * f_bar_inv;
    }
    Mat83 p_c, pdf;
    for (int a = 0; a < 8; ++a) {
        p_c.row(a).noalias() = b_dev.row(a) * bbar_c;
        for (int i = 0; i < 3; ++i) {
            pdf(a, i) = p_c(a, i) - (trb_c / 3.0) * b_dev(a, i);
        }
    }
    double pressure, dp_dj, w_vol;
    mat102_rpoly::volume_response_jm1(jv_m1, m, pressure, dp_dj, w_vol);

    for (int b = 0; b < 8; ++b) {
        for (int k = 0; k < 3; ++k) {
            // dF_bar/du(B,K): DF_BAR(m,n) = delta(m,K)*BiI_0(B,n)
            Matrix3d df_bar = Matrix3d::Zero();
            for (int n = 0; n < 3; ++n) {
                df_bar(k, n) = bii_0(b, n);
            }
            const double djbar = det_fbar * b_dev(b, k);
            Matrix3d dbbar = std::pow(det_fbar, -2.0 / 3.0)
                * (df_bar * f_bar.transpose() + f_bar * df_bar.transpose())
                - (2.0 / 3.0) * (djbar / det_fbar) * bbar_c;
            const double dtrb = dbbar.trace();
            Mat83 db_dev;
            for (int a = 0; a < 8; ++a) {
                for (int j = 0; j < 3; ++j) {
                    db_dev(a, j) = -b_dev(a, k) * b_dev(b, j);
                }
            }
            Mat83 dp = db_dev * bbar_c + b_dev * dbbar;
            Mat83 dpdf;
            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) {
                    dpdf(a, i) = dp(a, i) - (dtrb / 3.0) * b_dev(a, i)
                               - (trb_c / 3.0) * db_dev(a, i);
                }
            }
            Mat83 dg;
            volume_gradient_dg(x, b, k, dg);
            const double djv = grad_vol(b, k) / vol_0;
            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) {
                    const double val = 2.0 * vol_0 * (w1 * dpdf(a, i) + w11 * dtrb * pdf(a, i))
                        + (dp_dj * djv) * grad_vol(a, i) + pressure * dg(a, i);
                    k_mf(3 * a + i, 3 * b + k) = val;
                }
            }
        }
    }
}

// 切线对称化（对称 UEL 矩阵契约）
void symmetrize(Mat2424& K) {
    for (int i = 0; i < 24; ++i) {
        for (int j = i; j < 24; ++j) {
            const double v = 0.5 * (K(i, j) + K(j, i));
            K(i, j) = v;
            K(j, i) = v;
        }
    }
}

// ===================================================================
// 构形检查 (uel_implicit_interface.for CHECK_HEX_CONFIGURATIONS;
// 驱动以 (X0, X0, X_NP1) 调用)
// ===================================================================

bool check_hex_configurations(const Mat83& x0, const Mat83& x_np1) {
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
    double det_ref, min_ref, det_dummy, min_dummy, det_np1, min_np1;
    check_one(x0, det_ref, min_ref);
    check_one(x0, det_dummy, min_dummy);
    check_one(x_np1, det_np1, min_np1);
    const double ref_tol = 1.0e-12 * det_ref;
    return det_ref > ref_tol && min_ref > ref_tol
        && det_dummy > ref_tol && min_dummy > ref_tol
        && det_np1 > ref_tol && min_np1 > ref_tol;
}

// 一阶 Piola 应力切线 c(k,n,i,j) = dP(i,j)/dF(k,n)，对总 F 做中心差分。
bool hyperfoam_first_piola_tangent(
    const Matrix3d& F, const std::vector<Component::HyperfoamTerm>& terms,
    double c[3][3][3][3], hyperfoam_mat::Result* failure) {
    double scale = 1.0;
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            scale = std::max(scale, std::abs(F(r, col)));
        }
    }
    const double h = std::cbrt(std::numeric_limits<double>::epsilon()) * scale;
    for (int k = 0; k < 3; ++k) {
        for (int n = 0; n < 3; ++n) {
            Matrix3d fp = F;
            Matrix3d fm = F;
            fp(k, n) += h;
            fm(k, n) -= h;
            const hyperfoam_mat::Result rp = hyperfoam_mat::evaluate(fp, terms);
            if (!rp.ok) {
                if (failure != nullptr) *failure = rp;
                return false;
            }
            const hyperfoam_mat::Result rm = hyperfoam_mat::evaluate(fm, terms);
            if (!rm.ok) {
                if (failure != nullptr) *failure = rm;
                return false;
            }
            const Matrix3d dp = (rp.P - rm.P) / (2.0 * h);
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    c[k][n][i][j] = dp(i, j);
                }
            }
        }
    }
    return true;
}

}  // namespace

// ===================================================================
// 主入口: 对应 uel_implicit_puso53.for UEL_PUSO53_DRIVER 生产路径
// (TRUE_VOLUME + STATE_FORMULA + STAB_REPLAY_TOTAL + CURRENT_J_PUSH)
// ===================================================================

C3D8Hyper53ElementResult compute_c3d8r_hyper53_element(
    const double* coords0, const double* u_trial, const double* u_n,
    const Component::C3D8LGState& state_n,
    const Hyper53Params& mat, int invert_method, bool need_tangent) {

    C3D8Hyper53ElementResult result;

    // ---- 构形: X0 / X_N(增量起点) / X_NP1(增量终点) ----
    Mat83 x0, x_n, x_np1;
    Vec24 u_np1_vec, u_n_vec;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            const int idof = 3 * a + i;
            x0(a, i) = coords0[idof];
            u_n_vec(idof) = u_n[idof];
            u_np1_vec(idof) = u_trial[idof];
            x_n(a, i) = x0(a, i) + u_n[idof];
            x_np1(a, i) = x0(a, i) + u_trial[idof];
        }
    }

    // 统一几何采样 (center + 8 Gauss + 8 corners): reference / trial endpoint.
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
            !check_config(x_np1, element::Configuration::TrialEndpoint)) {
            return result;
        }
    }

    // CHECK_HEX_CONFIGURATIONS(COORD_X0, COORD_X0, X_NP1): 保留相对参考体积阈值
    if (!check_hex_configurations(x0, x_np1)) {
        const bool ref_ok = check_hex_configurations(x0, x0);
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            ref_ok ? element::Configuration::TrialEndpoint
                   : element::Configuration::Reference,
            "C3D8R hyperelastic relative reference-volume threshold failed "
            "(center/Gauss detJ <= 1e-12 * |detJ_ref_center|)");
        return result;
    }
    result.eval_ok = true;

    // ---- 参考构形 B0、V0、JAC_REF ----
    Mat83 bii_0;
    double vol_0;
    calc_bbar_matrix(x0, bii_0, vol_0);
    const Matrix3d jac_ref = jacobian_center(x0);
    const double detj_ref = det3(jac_ref);

    // ---- 均值变形 F_bar = I + u.B0 (Eq. 89) ----
    Matrix3d f_bar = Matrix3d::Identity();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                f_bar(i, j) += u_np1_vec(3 * a + i) * bii_0(a, j);
            }
        }
    }
    const double j_bar = det3(f_bar);
    if (j_bar <= 1.0e-10) {
        result.eval_ok = false;
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "hyperelastic mean deformation volume ratio j_bar <= 1e-10");
        return result;
    }

    // ---- 精确三线性当前体积 (真体积均值场闭合) ----
    Mat83 bii_curr_raw, grad_dummy;
    double vol_curr;
    current_volume_gradient(x_np1, vol_curr, bii_curr_raw);
    const double jv_m1 = current_volume_delta(x0, u_np1_vec, vol_0);
    const double j_vol = vol_curr / vol_0;
    if (j_vol <= 1.0e-10) {
        result.eval_ok = false;
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "hyperelastic current volume ratio j_vol <= 1e-10");
        return result;
    }

    // ---- T036/T041 状态公式: 沙漏模量冻结在增量起点 u_prev = u - du ----
    // 材料模量推导 (状态公式 + 回退) 在独立材料内核 mat102_rpoly 中;
    // 这里只负责运动学标量 (jv_prev / trb_prev / bbar_prev 对角分量)。
    double e_state = mat.e_hg;
    double nu_state = mat.nu_hg;
    {
        double vol_prev;
        Mat83 grad_prev;
        current_volume_gradient(x_n, vol_prev, grad_prev);
        const double jv_prev = vol_prev / vol_0;
        // T06b 修复: prev 状态 HG 模量使用参考均值梯度 (B0)
        Matrix3d fc_prev = Matrix3d::Identity();
        for (int a = 0; a < 8; ++a) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    fc_prev(i, j) += (x_n(a, i) - x0(a, i)) * bii_0(a, j);
                }
            }
        }
        const double jc_prev = det3(fc_prev);
        if (jv_prev > 1.0e-10 && jc_prev > 1.0e-10) {
            Matrix3d bbar_prev = std::pow(jc_prev, -2.0 / 3.0)
                * (fc_prev * fc_prev.transpose());
            const double trb_prev = bbar_prev.trace();
            const double bbar_prev_ii[3] = {bbar_prev(0, 0), bbar_prev(1, 1),
                                            bbar_prev(2, 2)};
            mat102_rpoly::hourglass_state_moduli(trb_prev, bbar_prev_ii, jv_prev,
                                                 mat, e_state, nu_state);
        }
        // e_hg <= 0 且状态公式失败时由 mu0=2*C10、K0=2/D1 推导回退模量
        // （jsonc 未提供 E/nu）
        if (e_state <= 0.0) {
            mat102_rpoly::fallback_hourglass_moduli(mat, e_state, nu_state);
        }
    }
    Mat66 dmat_recursive;
    calc_dmat(dmat_recursive, e_state, nu_state);

    // ---- 均值场内力 (真体积 + T05c 偏量交叉项) ----
    double pressure_vol, dp_dj, w_vol;
    mat102_rpoly::volume_response_jm1(jv_m1, mat, pressure_vol, dp_dj, w_vol);
    Matrix3d bbar_c = std::pow(j_bar, -2.0 / 3.0) * (f_bar * f_bar.transpose());
    const double trb_c = bbar_c.trace();
    double w1_cur, w11_cur_unused;
    mat102_rpoly::distortional_moduli(trb_c - 3.0, mat, w1_cur, w11_cur_unused);
    Matrix3d s_dev = bbar_c;
    s_dev(0, 0) -= trb_c / 3.0;
    s_dev(1, 1) -= trb_c / 3.0;
    s_dev(2, 2) -= trb_c / 3.0;
    s_dev *= (2.0 * w1_cur / j_vol);
    Matrix3d sigma_ten = s_dev;
    sigma_ten(0, 0) += pressure_vol;
    sigma_ten(1, 1) += pressure_vol;
    sigma_ten(2, 2) += pressure_vol;
    Vec6 s_cauchy;
    s_cauchy << sigma_ten(0, 0), sigma_ten(1, 1), sigma_ten(2, 2),
        sigma_ten(0, 1), sigma_ten(1, 2), sigma_ten(0, 2);

    Mat83 b_dev;
    {
        double det_fbar;
        Matrix3d f_bar_inv;
        jacobian_inverse(f_bar, det_fbar, f_bar_inv);
        for (int a = 0; a < 8; ++a) {
            b_dev.row(a).noalias() = bii_0.row(a) * f_bar_inv;
        }
    }
    Vec24 f_mf;
    compute_f0_current(sigma_ten, bii_curr_raw, f_mf);
    Vec24 f_corr = Vec24::Zero();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                f_corr(3 * a + i) += (vol_curr * b_dev(a, j) - bii_curr_raw(a, j)) * s_dev(i, j);
            }
        }
    }

    // ---- §5.3 稳定化 (Puso51 内核 X0 -> X0+u 总位移回放, 零广义历史) ----
    const Eigen::Matrix<double, 3, 4> f_old_hg =
        Eigen::Matrix<double, 3, 4>::Zero();
    Eigen::Matrix<double, 3, 4> f_new_hg;
    Vec6 dalpha;
    Eigen::Matrix<double, 3, 4> vtilde_i;
    Vec24 f_stab;
    Mat2424 k_hg;
    double detj_stab_start = 0.0;
    compute_puso51_recursive_stab(x0, u_np1_vec, dmat_recursive, f_old_hg,
                                  invert_method, f_new_hg, dalpha, vtilde_i,
                                  f_stab, k_hg, detj_stab_start);

    const Vec24 f_int = f_mf + f_corr + f_stab;
    for (int i = 0; i < 24; ++i) result.f_int[i] = f_int(i);

    // ---- 切线: K_t = 解析均值场线性化 + K_hg(冻结 C) ----
    if (need_tangent) {
        Mat2424 k_mf;
        meanfield_tangent_state_formula(x0, u_np1_vec, bii_0, vol_0, mat, k_mf);
        symmetrize(k_mf);
        const Mat2424 k_t = k_mf + k_hg;
        for (int i = 0; i < 24; ++i) {
            for (int j = 0; j < 24; ++j) {
                result.ke[i * 24 + j] = k_t(i, j);
            }
        }
        result.tangent_valid = true;
    }

    // ---- 诊断输出: 空间对数应变 (svars 1:6 的 E_GL 不进入 C3D8LGState) ----
    Vec6 le_spatial;
    const Matrix3d jac_mean_curr = f_bar * jac_ref;
    compute_spatial_log_strain(jac_ref, jac_mean_curr, le_spatial);

    // ---- trial 状态 (NEED_STATE_UPDATE 语义, 收敛后由调用方提交) ----
    Component::C3D8LGState& trial = result.trial;
    for (int i = 0; i < 6; ++i) {
        trial.stress[i] = s_cauchy(i);
        trial.alpha_eas[i] = dalpha(i);
        trial.le_strain[i] = le_spatial(i);
    }
    // svars 49:60 恒零 (总位移回放无递推历史) -> hg_force_q 保持零
    const bool first_increment = !state_n.initialized;
    if (first_increment) {
        for (int i = 0; i < 24; ++i) trial.x0[i] = coords0[i];
    } else {
        for (int i = 0; i < 24; ++i) trial.x0[i] = state_n.x0[i];
    }
    // energy(6) = 0.5 * u . F_stab (非累积, 对应 svars(20))
    trial.stab_energy = 0.5 * u_np1_vec.dot(f_stab);
    // EVOL = 精确三线性当前体积 (对应 vuel debug CSV 的 VOL_REPORT)
    trial.evol = vol_curr;
    trial.initialized = true;

    return result;
}

// ===================================================================
// Hyperfoam 首版接入: 总拉格朗日单点均值场 + Puso §5.1 稳定化
// ===================================================================

C3D8Hyper53ElementResult compute_c3d8r_hyperfoam_element(
    const double* coords0, const double* u_trial, const double* u_n,
    const Component::C3D8LGState& state_n,
    const Component::HyperfoamParams& params, int invert_method,
    bool need_tangent, HyperfoamHourglassDiagnostics* diagnostics) {
    C3D8Hyper53ElementResult result;

    Mat83 x0, x_n, x_np1;
    Vec24 u_n_vec, u_np1_vec;
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            const int idof = 3 * a + i;
            x0(a, i) = coords0[idof];
            u_n_vec(idof) = u_n[idof];
            x_n(a, i) = x0(a, i) + u_n[idof];
            u_np1_vec(idof) = u_trial[idof];
            x_np1(a, i) = x0(a, i) + u_trial[idof];
        }
    }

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
            !check_config(x_n, element::Configuration::AcceptedStart) ||
            !check_config(x_np1, element::Configuration::TrialEndpoint)) {
            return result;
        }
    }

    if (!check_hex_configurations(x0, x_np1)) {
        const bool ref_ok = check_hex_configurations(x0, x0);
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            ref_ok ? element::Configuration::TrialEndpoint
                   : element::Configuration::Reference,
            "C3D8R hyperfoam relative reference-volume threshold failed "
            "(center/Gauss detJ <= 1e-12 * |detJ_ref_center|)");
        return result;
    }

    Mat83 bii_0;
    double vol_0 = 0.0;
    calc_bbar_matrix(x0, bii_0, vol_0);
    if (!(std::isfinite(vol_0) && vol_0 > 0.0)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::Reference,
            "C3D8R hyperfoam reference volume is not finite and positive");
        return result;
    }
    const Matrix3d jac_ref = jacobian_center(x0);

    // 参考构形 B-bar 均值梯度 F_bar = I + u.B0
    Matrix3d f_bar = Matrix3d::Identity();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                f_bar(i, j) += u_np1_vec(3 * a + i) * bii_0(a, j);
            }
        }
    }
    const double j_bar = det3(f_bar);
    if (!(std::isfinite(j_bar) && j_bar > 1.0e-10)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "hyperfoam mean deformation volume ratio j_bar <= 1e-10");
        return result;
    }

    // 精确三线性当前体积比 J_V = V(x)/V(X)；翘曲非仿射变形下与 det(F_bar) 不等
    Mat83 grad_vol_curr;
    double vol_curr = 0.0;
    current_volume_gradient(x_np1, vol_curr, grad_vol_curr);
    const double j_vol = vol_curr / vol_0;
    if (!(std::isfinite(j_vol) && j_vol > 1.0e-10)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "hyperfoam current volume ratio j_vol <= 1e-10");
        return result;
    }
    // 体积修正后的变形梯度 F* = (J_V / det(F_bar))^(1/3) * F_bar
    const double j_corr = std::cbrt(j_vol / j_bar);
    const Matrix3d f_star = j_corr * f_bar;

    const hyperfoam_mat::Result mat =
        hyperfoam_mat::evaluate(f_star, params.terms);
    if (!mat.ok) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Material,
            element::Configuration::TrialEndpoint,
            mat.reason != nullptr ? mat.reason
                                  : "hyperfoam material evaluation failed");
        return result;
    }

    // 均值场内力: 偏应力和体积压力分别计算 (与 Abaqus abts1 一致)
    //   f_A = v L (sigma - p I) + p grad_x v,  L = B0 F_bar^{-1}, p = tr(sigma)/3
    double det_fbar_unused = 0.0;
    Matrix3d f_bar_inv;
    jacobian_inverse(f_bar, det_fbar_unused, f_bar_inv);
    Mat83 b_dev;
    for (int a = 0; a < 8; ++a) {
        b_dev.row(a).noalias() = bii_0.row(a) * f_bar_inv;
    }
    const double pressure = mat.sigma.trace() / 3.0;
    const Matrix3d sigma_dev = mat.sigma - pressure * Matrix3d::Identity();
    const Mat83 l_sdev = b_dev * sigma_dev;
    Vec24 f_mf = Vec24::Zero();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            f_mf(3 * a + i) =
                vol_curr * l_sdev(a, i) + pressure * grad_vol_curr(a, i);
        }
    }

    // 沙漏稳定化模量：由上一接受构形 (u_n) 的等效模量计算，而非初始模量。
    Mat83 grad_vol_n;
    double vol_n = 0.0;
    current_volume_gradient(x_n, vol_n, grad_vol_n);
    const double j_vol_n = vol_n / vol_0;
    if (!(std::isfinite(j_vol_n) && j_vol_n > 1.0e-10)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::AcceptedStart,
            "hyperfoam accepted current volume ratio <= 1e-10");
        return result;
    }
    Matrix3d f_bar_n = Matrix3d::Identity();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                f_bar_n(i, j) += u_n_vec(3 * a + i) * bii_0(a, j);
            }
        }
    }
    const double j_bar_n = det3(f_bar_n);
    if (!(std::isfinite(j_bar_n) && j_bar_n > 1.0e-10)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::AcceptedStart,
            "hyperfoam accepted mean deformation volume ratio <= 1e-10");
        return result;
    }
    const Matrix3d f_star_n =
        std::cbrt(j_vol_n / j_bar_n) * f_bar_n;
    double k_h = 0.0;
    double g_h = 0.0;
    if (!hyperfoam_mat::equivalent_moduli(f_star_n, params.terms, &k_h, &g_h) ||
        !(std::isfinite(k_h) && k_h > 0.0 && std::isfinite(g_h) && g_h > 0.0)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Material,
            element::Configuration::AcceptedStart,
            "hyperfoam accepted equivalent moduli are not finite and positive");
        return result;
    }
    const double e_hg = 9.0 * k_h * g_h / (3.0 * k_h + g_h);
    const double nu_hg = (3.0 * k_h - 2.0 * g_h) / (2.0 * (3.0 * k_h + g_h));
    Mat66 dmat_recursive;
    calc_dmat(dmat_recursive, e_hg, nu_hg);

    const Eigen::Matrix<double, 3, 4> f_old_hg =
        Eigen::Matrix<double, 3, 4>::Zero();
    Eigen::Matrix<double, 3, 4> f_new_hg;
    Vec6 dalpha;
    Eigen::Matrix<double, 3, 4> vtilde_i;
    Vec24 f_stab;
    Mat2424 k_hg;
    double detj_stab_start = 0.0;
    compute_puso51_recursive_stab(x0, u_np1_vec, dmat_recursive, f_old_hg,
                                  invert_method, f_new_hg, dalpha, vtilde_i,
                                  f_stab, k_hg, detj_stab_start);

    if (diagnostics) {
        // Read the isotropic matrix actually used by the stabilization kernel.
        diagnostics->bulk = dmat_recursive.row(0).head<3>().sum() / 3.0;
        diagnostics->shear = dmat_recursive(3, 3);
        for (int i = 0; i < 24; ++i) diagnostics->force[i] = f_stab(i);
    }
    const Vec24 f_int = f_mf + f_stab;
    for (int i = 0; i < 24; ++i) result.f_int[i] = f_int(i);

    if (need_tangent) {
        double c[3][3][3][3] = {};
        hyperfoam_mat::Result tangent_failure;
        if (!hyperfoam_first_piola_tangent(f_star, params.terms, c,
                                           &tangent_failure)) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Material,
                element::Configuration::TrialEndpoint,
                tangent_failure.reason != nullptr
                    ? tangent_failure.reason
                    : "hyperfoam tangent evaluation failed");
            return result;
        }
        Mat2424 k_mf = Mat2424::Zero();
        const double inv_vol = 1.0 / vol_curr;
        for (int b = 0; b < 8; ++b) {
            for (int k = 0; k < 3; ++k) {
                // F* = c F_bar, c = (J_V / det F_bar)^(1/3), 故
                // dc/c = (dv/v - d(det F_bar)/det F_bar) / 3 = (gv/v - L) / 3
                const double dlnc =
                    (grad_vol_curr(b, k) * inv_vol - b_dev(b, k)) / 3.0;
                Matrix3d dF = j_corr * dlnc * f_bar;
                for (int n = 0; n < 3; ++n) {
                    dF(k, n) += j_corr * bii_0(b, n);
                }
                Matrix3d dP = Matrix3d::Zero();
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        double s = 0.0;
                        for (int m = 0; m < 3; ++m) {
                            for (int n = 0; n < 3; ++n) {
                                s += c[m][n][i][j] * dF(m, n);
                            }
                        }
                        dP(i, j) = s;
                    }
                }
                // sigma = P F*^T / J,  dJ/J = dv/v
                const double dJ_over_J = grad_vol_curr(b, k) * inv_vol;
                const Matrix3d dSigma =
                    (dP * f_star.transpose() + mat.P * dF.transpose()) / mat.J
                    - mat.sigma * dJ_over_J;
                const double dpressure = dSigma.trace() / 3.0;
                const Matrix3d dSigmaDev =
                    dSigma - dpressure * Matrix3d::Identity();
                Mat83 dg;
                volume_gradient_dg(x_np1, b, k, dg);
                for (int a = 0; a < 8; ++a) {
                    for (int i = 0; i < 3; ++i) {
                        // dL(a,j) = -L(a,k) * L(b,j)
                        double sum = 0.0;
                        for (int j = 0; j < 3; ++j) {
                            const double dLaj = -b_dev(a, k) * b_dev(b, j);
                            sum += dLaj * sigma_dev(j, i)
                                 + b_dev(a, j) * dSigmaDev(j, i);
                        }
                        const double val =
                            grad_vol_curr(b, k) * l_sdev(a, i)
                            + vol_curr * sum
                            + dpressure * grad_vol_curr(a, i)
                            + pressure * dg(a, i);
                        k_mf(3 * a + i, 3 * b + k) = val;
                    }
                }
            }
        }
        const Mat2424 k_t = k_mf + k_hg;
        for (int i = 0; i < 24; ++i) {
            for (int j = 0; j < 24; ++j) {
                result.ke[i * 24 + j] = k_t(i, j);
            }
        }
        result.tangent_valid = true;
    }

    // 输出: Cauchy 应力, 空间对数应变 (工程剪), EVOL = J*V0
    Vec6 le_spatial;
    compute_spatial_log_strain(jac_ref, f_star * jac_ref, le_spatial);

    Component::C3D8LGState& trial = result.trial;
    trial.stress[0] = mat.sigma(0, 0);
    trial.stress[1] = mat.sigma(1, 1);
    trial.stress[2] = mat.sigma(2, 2);
    trial.stress[3] = mat.sigma(0, 1);
    trial.stress[4] = mat.sigma(1, 2);
    trial.stress[5] = mat.sigma(0, 2);
    for (int i = 0; i < 6; ++i) {
        trial.alpha_eas[i] = dalpha(i);
        trial.le_strain[i] = le_spatial(i);
    }
    if (!state_n.initialized) {
        for (int i = 0; i < 24; ++i) trial.x0[i] = coords0[i];
    } else {
        for (int i = 0; i < 24; ++i) trial.x0[i] = state_n.x0[i];
    }
    trial.stab_energy = 0.5 * u_np1_vec.dot(f_stab);
    trial.evol = vol_curr;
    trial.initialized = true;

    result.eval_ok = true;
    return result;
}

}  // namespace c3d8r_hyper53
