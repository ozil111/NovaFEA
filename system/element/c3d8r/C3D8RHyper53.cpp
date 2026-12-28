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
 * 运动学契约 (TL C3D8R):
 *   - 几何量 (V, ∂V/∂x, Hessian, F_bar, F*, g, v) 由 C3D8RGeometry 提供；
 *   - 均值场内力由公共空间算子 internal_force 计算
 *     f_A = V (s g_A + p v_A)；
 *   - 均值场切线由公共空间算子统一装配
 *     K_AB = V B̄_Aᵀ D B̄_B + V G(g_A,g_B,s) + Vp L_AB + K_hg，
 *     其中 s = dev σ, p = tr(σ)/3, L_AB = ∂²lnV/∂x_A∂x_B，
 *     D 为 Kirchhoff 应力 Jaumann 率空间材料矩阵 (材料层提供)；
 *   - Reduced Polynomial 保留 current_volume_delta() 的小变形体积精度处理；
 *   - Hyperfoam 沙漏模量取上一接受构形等效模量。
 *
 * 移植约定:
 *   - 节点位移/坐标采用 node-major 布局 idx = A*3 + i (A=节点 0..7, i=分量 0..2)。
 *   - Voigt 应力顺序 11,22,33,12,23,13 (UEL 生产约定; 剪应为张量分量)。
 *   - 仅移植生产开关组合生效路径（见 C3D8RHyper53.h 注释），死分支不移植。
 */

#include "C3D8RHyper53.h"

#include "C3D8RGeometry.h"
#include "C3D8RSharedKernels.h"
#include "element/hex8/Hex8Geometry.h"
#include "element/large_deformation/SpatialOperator.h"
#include "element/large_deformation/SpatialTangent.h"
#include "material/hyperfoam/HyperfoamKernel.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace c3d8r_hyper53 {
namespace {

using namespace c3d8r_hyper_shared;
using Eigen::Matrix3d;
using Mat83 = Eigen::Matrix<double, 8, 3>;
using Mat66 = Eigen::Matrix<double, 6, 6>;
using Mat624 = Eigen::Matrix<double, 6, 24>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec24 = Eigen::Matrix<double, 24, 1>;
using Mat2424 = Eigen::Matrix<double, 24, 24>;
namespace geom = c3d8r_geometry;
namespace ld = element::large_deformation;

// ===================================================================
// 公共均值场切线装配 (公共空间切线算子)
// ===================================================================

// K_AB = V B̄_Aᵀ D B̄_B + V G(g_A,g_B,s) + (V p) L_AB，
// L_AB = H_V/V − v_A v_Bᵀ (体积对数二阶导数)。
Mat2424 assemble_meanfield_tangent(const Mat83& g, const Mat83& v,
                                   double volume, const Mat66& d,
                                   const Matrix3d& sigma,
                                   const Mat2424& hessian) {
    Mat2424 k = Mat2424::Zero();
    Mat624 b_bar;
    for (int a = 0; a < 8; ++a) {
        b_bar.block<6, 3>(0, 3 * a) = ld::bbar_columns(
            g.row(a).transpose(), v.row(a).transpose());
    }
    ld::accumulate_material_tangent(b_bar, d, volume, k);

    const double pressure = sigma.trace() / 3.0;
    const Matrix3d deviatoric = sigma - pressure * Matrix3d::Identity();
    for (int a = 0; a < 8; ++a) {
        const Eigen::Vector3d ga = g.row(a).transpose();
        const Eigen::Vector3d va = v.row(a).transpose();
        for (int b = 0; b < 8; ++b) {
            const Eigen::Vector3d gb = g.row(b).transpose();
            const Eigen::Vector3d vb = v.row(b).transpose();
            Matrix3d l_ab;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    l_ab(i, j) = hessian(3 * a + i, 3 * b + j) / volume
                        - va(i) * vb(j);
                }
            }
            k.block<3, 3>(3 * a, 3 * b) +=
                ld::geometric_tangent_block(ga, gb, deviatoric, volume)
                + ld::pressure_tangent_block(volume * pressure, l_ab);
        }
    }
    return k;
}

// 切线对称化（对称 UEL 矩阵契约，Reduced Polynomial 既有行为）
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
        geom::jacobian_at_point(0.0, 0.0, 0.0, X, jac, det_center);
        const double g = 1.0 / std::sqrt(3.0);
        min_det = det_center;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                for (int k = 0; k < 2; ++k) {
                    double detj;
                    Matrix3d jac_gp;
                    geom::jacobian_at_point(i ? g : -g, j ? g : -g, k ? g : -g,
                                            X, jac_gp, detj);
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

    // ---- 公共几何: 参考均值梯度 B0、V0、JAC_REF ----
    Mat83 bii_0;
    double vol_0;
    geom::calc_bbar_matrix(x0, bii_0, vol_0);
    const Matrix3d jac_ref = geom::jacobian_center(x0);

    // ---- 平均变形 F_bar = I + u.B0 (Eq. 89) ----
    const Matrix3d f_bar = geom::mean_deformation_gradient(bii_0, u_np1_vec);
    const double j_bar = geom::det3(f_bar);
    if (j_bar <= 1.0e-10) {
        result.eval_ok = false;
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "hyperelastic mean deformation volume ratio j_bar <= 1e-10");
        return result;
    }

    // ---- 精确三线性当前体积与体积/偏量空间梯度 ----
    geom::CurrentVolume current;
    geom::current_volume_geometry(x_np1, current);
    const double vol_curr = current.volume;
    const double jv_m1 = geom::current_volume_delta(x0, u_np1_vec, vol_0);
    const double j_vol = vol_curr / vol_0;
    if (j_vol <= 1.0e-10) {
        result.eval_ok = false;
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "hyperelastic current volume ratio j_vol <= 1e-10");
        return result;
    }
    double det_fbar_unused = 0.0;
    Matrix3d f_bar_inv;
    geom::jacobian_inverse(f_bar, det_fbar_unused, f_bar_inv);
    const Mat83 b_dev = geom::deviatoric_gradient(bii_0, f_bar_inv);

    // ---- T036/T041 状态公式: 沙漏模量冻结在增量起点 u_prev = u - du ----
    // 材料模量推导 (状态公式 + 回退) 在独立材料内核 mat102_rpoly 中;
    // 这里只负责运动学标量 (jv_prev / trb_prev / bbar_prev 对角分量)。
    double e_state = mat.e_hg;
    double nu_state = mat.nu_hg;
    {
        geom::CurrentVolume prev;
        geom::current_volume_geometry(x_n, prev);
        const double jv_prev = prev.volume / vol_0;
        // T06b 修复: prev 状态 HG 模量使用参考均值梯度 (B0)
        const Matrix3d fc_prev = geom::mean_deformation_gradient(bii_0, u_n_vec);
        const double jc_prev = geom::det3(fc_prev);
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

    // ---- 材料响应 (mat102_rpoly 独立材料内核) ----
    const mat102_rpoly::SpatialState material =
        mat102_rpoly::spatial_state(f_bar, j_bar, j_vol, jv_m1, mat);

    // ---- 均值场内力 (公共算子 f_A = V (s g_A + p v_A)) ----
    Vec24 f_mf = Vec24::Zero();
    for (int a = 0; a < 8; ++a) {
        f_mf.segment<3>(3 * a) = ld::internal_force(
            material.sigma, b_dev.row(a).transpose(),
            current.volume_gradient.row(a).transpose(), vol_curr);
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

    const Vec24 f_int = f_mf + f_stab;
    for (int i = 0; i < 24; ++i) result.f_int[i] = f_int(i);

    // ---- 切线: 解析空间材料矩阵 + 公共材料/几何/压力算子 + K_hg ----
    if (need_tangent) {
        const Mat66 dmat = mat102_rpoly::spatial_tangent(material);
        Mat2424 hessian;
        geom::volume_hessian(x_np1, hessian);
        Mat2424 k_mf = assemble_meanfield_tangent(
            b_dev, current.volume_gradient, vol_curr, dmat,
            material.sigma, hessian);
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
    geom::compute_spatial_log_strain(jac_ref, jac_mean_curr, le_spatial);

    // ---- trial 状态 (NEED_STATE_UPDATE 语义, 收敛后由调用方提交) ----
    Component::C3D8LGState& trial = result.trial;
    trial.stress[0] = material.sigma(0, 0);
    trial.stress[1] = material.sigma(1, 1);
    trial.stress[2] = material.sigma(2, 2);
    trial.stress[3] = material.sigma(0, 1);
    trial.stress[4] = material.sigma(1, 2);
    trial.stress[5] = material.sigma(0, 2);
    for (int i = 0; i < 6; ++i) {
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
// Hyperfoam: TL 单点均值场 + Puso §5.1 稳定化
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

    // ---- 公共几何: 参考均值梯度/参考体积/中心 Jacobian ----
    Mat83 bii_0;
    double vol_0 = 0.0;
    geom::calc_bbar_matrix(x0, bii_0, vol_0);
    if (!(std::isfinite(vol_0) && vol_0 > 0.0)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::Reference,
            "C3D8R hyperfoam reference volume is not finite and positive");
        return result;
    }
    const Matrix3d jac_ref = geom::jacobian_center(x0);

    // ---- 平均变形 F_bar = I + u.B0 与体积修正 F* ----
    const Matrix3d f_bar = geom::mean_deformation_gradient(bii_0, u_np1_vec);
    const double j_bar = geom::det3(f_bar);
    if (!(std::isfinite(j_bar) && j_bar > 1.0e-10)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "hyperfoam mean deformation volume ratio j_bar <= 1e-10");
        return result;
    }

    // 精确三线性当前体积比 J_V = V(x)/V(X)；翘曲非仿射变形下与 det(F_bar) 不等
    geom::CurrentVolume current;
    geom::current_volume_geometry(x_np1, current);
    const double vol_curr = current.volume;
    const double j_vol = vol_curr / vol_0;
    if (!(std::isfinite(j_vol) && j_vol > 1.0e-10)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "hyperfoam current volume ratio j_vol <= 1e-10");
        return result;
    }
    // 体积修正后的变形梯度 F* = (J_V / det(F_bar))^(1/3) * F_bar
    const Matrix3d f_star =
        geom::volume_corrected_deformation(f_bar, j_vol, j_bar);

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

    // 偏应变空间梯度 g_A = B0_A F_bar^{-1}；体积梯度 v_A 由当前体积几何给出
    double det_fbar_unused = 0.0;
    Matrix3d f_bar_inv;
    geom::jacobian_inverse(f_bar, det_fbar_unused, f_bar_inv);
    const Mat83 b_dev = geom::deviatoric_gradient(bii_0, f_bar_inv);

    // ---- 均值场内力 (公共算子 f_A = V (s g_A + p v_A)) ----
    Vec24 f_mf = Vec24::Zero();
    for (int a = 0; a < 8; ++a) {
        f_mf.segment<3>(3 * a) = ld::internal_force(
            mat.sigma, b_dev.row(a).transpose(),
            current.volume_gradient.row(a).transpose(), vol_curr);
    }

    // ---- 沙漏稳定化模量: 由上一接受构形 (u_n) 的等效模量计算 ----
    geom::CurrentVolume accepted;
    geom::current_volume_geometry(x_n, accepted);
    const double j_vol_n = accepted.volume / vol_0;
    if (!(std::isfinite(j_vol_n) && j_vol_n > 1.0e-10)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::AcceptedStart,
            "hyperfoam accepted current volume ratio <= 1e-10");
        return result;
    }
    const Matrix3d f_bar_n = geom::mean_deformation_gradient(bii_0, u_n_vec);
    const double j_bar_n = geom::det3(f_bar_n);
    if (!(std::isfinite(j_bar_n) && j_bar_n > 1.0e-10)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::AcceptedStart,
            "hyperfoam accepted mean deformation volume ratio <= 1e-10");
        return result;
    }
    const Matrix3d f_star_n =
        geom::volume_corrected_deformation(f_bar_n, j_vol_n, j_bar_n);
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
        Mat66 dmat;
        hyperfoam_mat::Result tangent_failure;
        if (!hyperfoam_mat::spatial_tangent(f_star, params.terms, &dmat,
                                            &tangent_failure)) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Material,
                element::Configuration::TrialEndpoint,
                tangent_failure.reason != nullptr
                    ? tangent_failure.reason
                    : "hyperfoam tangent evaluation failed");
            return result;
        }
        Mat2424 hessian;
        geom::volume_hessian(x_np1, hessian);
        const Mat2424 k_mf = assemble_meanfield_tangent(
            b_dev, current.volume_gradient, vol_curr, dmat,
            mat.sigma, hessian);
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
    geom::compute_spatial_log_strain(jac_ref, f_star * jac_ref, le_spatial);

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
