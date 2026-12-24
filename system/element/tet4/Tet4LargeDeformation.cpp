// Tet4LargeDeformation.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 *
 * Tet4 (C3D4) 大变形 (NLGEOM) 单元内核 — Hughes-Winget 中点增量格式。
 * 运动学与 Cauchy 应力增量更新复用 C3D8R (hughes_winget_kinematics /
 * update_stress_cauchy_hw) 的算法约定, 数值定位证据见
 * docs/validation/tet4-lg-algorithm-diff-20261106.md:
 *   - x_mid = x_n + 0.5 (u_trial - u_n), 增量位移梯度 H 在中点构形求值
 *     (Tet4 常应变单元退化为中点常梯度);
 *   - de = sym(H) (Voigt 剪应变使用工程分量), W = skew(H),
 *     dR = (I - W/2)^-1 (I + W/2) (Cayley 旋转);
 *   - sigma_trial = dR sigma_n dR^T + C : de (Cauchy 增量更新,
 *     sigma_n 取自已提交 state_n.stress, 首增量为零);
 *   - 内力 f_A = v_end sigma grad_current(N_A) (当前构形 Cauchy 应力,
 *     v_end = |det T_end| / 6, 常梯度为 T_end 逆矩阵的列);
 *   - 切线为中心差分 FD 切线 + 对称化 (参照 C3D8R
 *     compute_meanfield_fd_tangent; 装配端 LDLT 只读下三角)。
 */

#include "Tet4LargeDeformation.h"

#include "Tet4Geometry.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>

namespace tet4_lg {
namespace {

using Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat12 = Eigen::Matrix<double, 12, 12>;

// 构形梯度: x 为 node-major 12 个 double。T 行向量 x_i - x_4 (i = 1..3),
// grad N_i (i=1..3) 为 T^{-1} 的列, grad N_4 = -(grad N_1+grad N_2+grad N_3)。
// 返回 det T (退化/非有限时调用方按几何失败处理)。
double tet4_gradients(const double* x, double grad[4][3]) {
    Matrix3d t;
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            t(i, d) = x[3 * i + d] - x[9 + d];
        }
    }
    const double det = t.determinant();
    if (!std::isfinite(det) || det == 0.0) {
        return det;
    }
    const Matrix3d t_inv = t.inverse();
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            grad[i][d] = t_inv(d, i);
        }
    }
    for (int d = 0; d < 3; ++d) {
        grad[3][d] = -(grad[0][d] + grad[1][d] + grad[2][d]);
    }
    return det;
}

// 线弹性矩阵 (Voigt [11,22,33,12,23,13], 工程剪; 同小应变 D 矩阵)。
Mat6 tet4_dmat(double e, double nu) {
    const double c1 = e / (1.0 + nu) / (1.0 - 2.0 * nu);
    const double c2 = e / (2.0 * (1.0 + nu));
    Mat6 d = Mat6::Zero();
    d(0, 0) = c1 * (1.0 - nu);
    d(1, 1) = d(0, 0);
    d(2, 2) = d(0, 0);
    d(0, 1) = c1 * nu;
    d(0, 2) = d(0, 1);
    d(1, 0) = d(0, 1);
    d(1, 2) = d(0, 1);
    d(2, 0) = d(0, 1);
    d(2, 1) = d(0, 1);
    d(3, 3) = c2;
    d(4, 4) = c2;
    d(5, 5) = c2;
    return d;
}

// HW 核心计算结果 (FD 切线复用)。
struct Tet4LGCore {
    bool ok = false;
    element::ElementFailure evaluation_failure;
    Matrix3d sigma = Matrix3d::Zero();  // trial Cauchy 应力
    double v_end = 0.0;                 // 当前构形体积
    double f_int[12] = {};              // 当前构形内力
};

// 中点构形 HW 增量运动学 + Cauchy 应力更新 + 当前构形内力 (纯函数)。
// 每次试算均从已提交状态 (u_n, sigma_n) 出发。
Tet4LGCore tet4_lg_core(const double* coords0, const double* u_n,
                        const Matrix3d& s_n, const double* u_trial,
                        double e, double nu) {
    Tet4LGCore core;

    double x_n[12], x_mid[12], x_end[12];
    for (int i = 0; i < 12; ++i) {
        x_n[i] = coords0[i] + u_n[i];
        x_mid[i] = x_n[i] + 0.5 * (u_trial[i] - u_n[i]);
        x_end[i] = coords0[i] + u_trial[i];
    }

    double g0[4][3], g_mid[4][3], g_end[4][3];
    const double det0 = tet4_gradients(coords0, g0);
    const double det_mid = tet4_gradients(x_mid, g_mid);
    const double det_end = tet4_gradients(x_end, g_end);
    // 翻转检查: det F = det T / det T0 (保留符号), 中点与终点构形均须有效。
    const double jac_mid = det_mid / det0;
    const double jac_end = det_end / det0;
    // Tet4 内核的 T 以 (X_i - X_4) 为行，det(T) < 0 对应正有向体积。
    if (!std::isfinite(det0) || !(det0 < 0.0)) {
        core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Geometry,
                element::Configuration::Reference, "Tet4 reference oriented volume is invalid");
        return core;
    }
    if (!(jac_mid > 1.0e-12) || !std::isfinite(jac_mid)) {
        core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialMidpoint, "Tet4 trial midpoint volume ratio det(F) <= 1e-12");
        return core;  // 退化/当前构形翻转 -> cutback
    }
    if (!(jac_end > 1.0e-12) || !std::isfinite(jac_end)) {
        core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, "Tet4 trial endpoint volume ratio det(F) <= 1e-12");
        return core;  // 退化/当前构形翻转 -> cutback
    }

    // --- HW 中点增量运动学 (常梯度, 同 C3D8R hughes_winget_kinematics) ---
    // H = grad_mid(u_trial - u_n)
    Matrix3d h_inc = Matrix3d::Zero();
    for (int a_idx = 0; a_idx < 4; ++a_idx) {
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                h_inc(a, b) += (u_trial[3 * a_idx + a] - u_n[3 * a_idx + a]) * g_mid[a_idx][b];
            }
        }
    }
    // 增量应变 (Voigt 工程剪)
    Vec6 de;
    de << h_inc(0, 0), h_inc(1, 1), h_inc(2, 2),
        h_inc(0, 1) + h_inc(1, 0),
        h_inc(1, 2) + h_inc(2, 1),
        h_inc(0, 2) + h_inc(2, 0);
    // Cayley 旋转: dR = (I - W/2)^-1 (I + W/2), W = skew(H)
    const Matrix3d dw = 0.5 * (h_inc - h_inc.transpose());
    const Matrix3d amat = Matrix3d::Identity() - 0.5 * dw;
    const Matrix3d bmat = Matrix3d::Identity() + 0.5 * dw;
    const Matrix3d dr = amat.inverse() * bmat;

    // --- Cauchy 应力增量更新: sigma = dR sigma_n dR^T + C:de ---
    const Vec6 ds = tet4_dmat(e, nu) * de;
    core.sigma = dr * s_n * dr.transpose();
    core.sigma(0, 0) += ds(0);
    core.sigma(1, 1) += ds(1);
    core.sigma(2, 2) += ds(2);
    core.sigma(0, 1) += ds(3);
    core.sigma(1, 0) += ds(3);
    core.sigma(1, 2) += ds(4);
    core.sigma(2, 1) += ds(4);
    core.sigma(0, 2) += ds(5);
    core.sigma(2, 0) += ds(5);

    // --- 当前构形内力: f_Aa = v_end * sigma_aj * grad_end(N_A)_j ---
    core.v_end = std::abs(det_end) / 6.0;
    for (int a_idx = 0; a_idx < 4; ++a_idx) {
        for (int a = 0; a < 3; ++a) {
            double acc = 0.0;
            for (int j = 0; j < 3; ++j) {
                acc += core.sigma(a, j) * g_end[a_idx][j];
            }
            core.f_int[3 * a_idx + a] = core.v_end * acc;
        }
    }

    core.ok = true;
    return core;
}

}  // namespace

Tet4LGElementResult compute_tet4_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8LGState& state_n,
    double E, double nu,
    bool need_tangent)
{
    Tet4LGElementResult result;

    // --- 0) 统一几何采样: reference / trial midpoint / trial endpoint ---
    double x_n[12], x_mid[12], x_end[12];
    for (int i = 0; i < 12; ++i) {
        x_n[i] = coords0[i] + u_n[i];
        x_mid[i] = x_n[i] + 0.5 * (u_trial[i] - u_n[i]);
        x_end[i] = coords0[i] + u_trial[i];
    }
    if (!element::check_geometry_configuration(element::tet4::geometry_spec(), coords0,
        element::Configuration::Reference,
        &result.evaluation_failure) ||
        !element::check_geometry_configuration(element::tet4::geometry_spec(), x_mid,
        element::Configuration::TrialMidpoint,
        &result.evaluation_failure) ||
        !element::check_geometry_configuration(element::tet4::geometry_spec(), x_end,
        element::Configuration::TrialEndpoint,
        &result.evaluation_failure)) {
        return result;
    }

    // --- 1) 初始构形几何: 形函数梯度 (LE 输出用) ---
    Eigen::Matrix3d T;
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            T(i, d) = coords0[3 * i + d] - coords0[9 + d];
        }
    }
    const double det_t = T.determinant();
    const double v0 = -det_t / 6.0;
    if (!(det_t < 0.0) || !std::isfinite(det_t)) {
        result.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Geometry,
                element::Configuration::Reference, "Tet4 reference oriented volume is invalid");
        return result;  // 退化/无效初始单元
    }
    const Eigen::Matrix3d t_inv = T.inverse();
    double grad_n[4][3];
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            grad_n[i][d] = t_inv(d, i);
        }
    }
    for (int d = 0; d < 3; ++d) {
        grad_n[3][d] = -(grad_n[0][d] + grad_n[1][d] + grad_n[2][d]);
    }

    // --- 2) 已提交 Cauchy 应力 (首增量取零) ---
    Matrix3d s_n = Matrix3d::Zero();
    if (state_n.initialized) {
        s_n(0, 0) = state_n.stress[0];
        s_n(1, 1) = state_n.stress[1];
        s_n(2, 2) = state_n.stress[2];
        s_n(0, 1) = state_n.stress[3];
        s_n(1, 0) = state_n.stress[3];
        s_n(1, 2) = state_n.stress[4];
        s_n(2, 1) = state_n.stress[4];
        s_n(0, 2) = state_n.stress[5];
        s_n(2, 0) = state_n.stress[5];
    }

    // --- 3) HW 中点增量 + 当前构形内力 ---
    const Tet4LGCore core = tet4_lg_core(coords0, u_n, s_n, u_trial, E, nu);
    if (!core.ok) {
        result.evaluation_failure = core.evaluation_failure;
        return result;  // 中点/终点构形翻转 (detJ 失效) -> cutback
    }
    for (int i = 0; i < 12; ++i) {
        result.f_int[i] = core.f_int[i];
    }

    // --- 4) 切线: FD 中心差分 + 对称化 (参照 C3D8R
    //        compute_meanfield_fd_tangent; 内力对试位移线性化) ---
    if (need_tangent) {
        // FD 步长由单元局部几何导出, 与绝对坐标量级解耦:
        //   h = 1e-5 * l_max (当前提交构形 x_n = coords0 + u_n 的最大边长);
        // 数值下限 h_floor = 1e4 * eps * x_mag 仅在大坐标 (x±h 舍入后无差别,
        // 中心差分失效) 时生效; 对有效单元 h 仍远小于边长, 不会翻转构形。
        double x_n_cur[12];
        double l_max2 = 0.0, x_mag = 0.0;
        for (int i = 0; i < 12; ++i) {
            x_n_cur[i] = coords0[i] + u_n[i];
            x_mag = std::max(x_mag, std::abs(x_n_cur[i]));
        }
        static constexpr int kEdges[6][2] = {
            {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
        for (const auto& edge : kEdges) {
            double l2 = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double dd = x_n_cur[3 * edge[0] + d] - x_n_cur[3 * edge[1] + d];
                l2 += dd * dd;
            }
            l_max2 = std::max(l_max2, l2);
        }
        const double l_max = std::sqrt(l_max2);
        const double h_floor = 1.0e4 * std::numeric_limits<double>::epsilon() * x_mag;
        const double h_step = std::max(1.0e-5 * l_max, h_floor);
        if (!std::isfinite(l_max) || !(h_step > 0.0) || !std::isfinite(h_step)) {
            result.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, "Tet4 tangent perturbation scale is invalid");
            return result;  // 无有效局部尺度 -> cutback, 不产出无意义切线
        }
        Mat12 ke = Mat12::Zero();
        double u_plus[12], u_minus[12];
        for (int j = 0; j < 12; ++j) {
            std::copy(u_trial, u_trial + 12, u_plus);
            std::copy(u_trial, u_trial + 12, u_minus);
            const double h = h_step;
            u_plus[j] += h;
            u_minus[j] -= h;
            const Tet4LGCore rp = tet4_lg_core(coords0, u_n, s_n, u_plus, E, nu);
            const Tet4LGCore rm = tet4_lg_core(coords0, u_n, s_n, u_minus, E, nu);
            if (!rp.ok || !rm.ok) {
                result.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, "Tet4 tangent FD perturbation configuration is degenerate");
                return result;  // 扰动构形失效 -> cutback, 不产出不一致切线
            }
            for (int i = 0; i < 12; ++i) {
                ke(i, j) = (rp.f_int[i] - rm.f_int[i]) / (2.0 * h);
            }
        }
        // 对称化 (装配端 LDLT 只读下三角会静默对称化)
        for (int i = 0; i < 12; ++i) {
            for (int j = i + 1; j < 12; ++j) {
                const double k_sym = 0.5 * (ke(i, j) + ke(j, i));
                ke(i, j) = k_sym;
                ke(j, i) = k_sym;
            }
        }
        // 行主序拷贝 (装配端 nonlinearstatic_runner.cpp 按 ke[i*12+j] 读取)
        for (int r = 0; r < 12; ++r) {
            for (int c = 0; c < 12; ++c) {
                result.ke[r * 12 + c] = ke(r, c);
            }
        }
        result.tangent_valid = true;
    }

    // --- 5) trial 状态 (输出子集): 当前构形 Cauchy 应力、对数应变、体积 ---
    // 空间对数应变 (相对初始构形): b = F F^T 谱分解, LE = Q diag(0.5 ln b_i) Q^T,
    // 剪分量输出工程剪 (约定同 C3D8R compute_spatial_log_strain)
    Eigen::Matrix3d F = Eigen::Matrix3d::Identity();
    for (int i = 0; i < 4; ++i) {
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                F(a, b) += u_trial[3 * i + a] * grad_n[i][b];
            }
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(F * F.transpose());
    Eigen::Matrix3d le = Eigen::Matrix3d::Zero();
    if (es.info() == Eigen::Success) {
        Eigen::Matrix3d le_diag = Eigen::Matrix3d::Zero();
        for (int i = 0; i < 3; ++i) {
            const double c = es.eigenvalues()(i);
            le_diag(i, i) = (c > 1.0e-300) ? 0.5 * std::log(c) : -345.0;
        }
        le = es.eigenvectors() * le_diag * es.eigenvectors().transpose();
    }

    result.trial.stress[0] = core.sigma(0, 0);
    result.trial.stress[1] = core.sigma(1, 1);
    result.trial.stress[2] = core.sigma(2, 2);
    result.trial.stress[3] = core.sigma(0, 1);
    result.trial.stress[4] = core.sigma(1, 2);
    result.trial.stress[5] = core.sigma(0, 2);
    result.trial.le_strain[0] = le(0, 0);
    result.trial.le_strain[1] = le(1, 1);
    result.trial.le_strain[2] = le(2, 2);
    result.trial.le_strain[3] = 2.0 * le(0, 1);
    result.trial.le_strain[4] = 2.0 * le(1, 2);
    result.trial.le_strain[5] = 2.0 * le(0, 2);
    result.trial.evol = core.v_end;
    result.trial.initialized = true;

    result.eval_ok = true;
    return result;
}

}  // namespace tet4_lg
