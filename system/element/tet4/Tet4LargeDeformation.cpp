// Tet4LargeDeformation.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 *
 * Tet4 (C3D4) 大变形 (NLGEOM) 单元内核 — 初版。
 * 总 Lagrange + Saint-Venant-Kirchhoff 线弹性，见 Tet4LargeDeformation.h 说明。
 * 形函数梯度推导与小应变路径 (compute_tet4_stress_strain) 一致：对单位
 * 四面体解析验证过的常数梯度，本内核用 T^{-1} 列的闭式表达。
 */

#include "Tet4LargeDeformation.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <cmath>

namespace tet4_lg {

Tet4LGElementResult compute_tet4_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* /*u_n*/,
    const Component::C3D8LGState& /*state_n*/,
    double E, double nu,
    bool need_tangent)
{
    Tet4LGElementResult result;

    // --- 1) 初始构形几何: 形函数梯度 ---
    // T 行向量: x_i - x_4 (i = 1..3)。grad N_i (i=1..3) 为 T^{-1} 的列,
    // grad N_4 = -(grad N_1 + grad N_2 + grad N_3); 单元体积
    // V0 = |det(x2-x1, x3-x1, x4-x1)| / 6 = |det T| / 6。
    Eigen::Matrix3d T;
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            T(i, d) = coords0[3 * i + d] - coords0[9 + d];
        }
    }
    const double det_t = T.determinant();
    const double v0 = std::abs(det_t) / 6.0;
    if (!(v0 > 1.0e-20) || !std::isfinite(v0) || std::abs(det_t) < 1.0e-20) {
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

    // --- 2) 变形梯度 F = I + grad u (相对初始构形) ---
    Eigen::Matrix3d F = Eigen::Matrix3d::Identity();
    for (int i = 0; i < 4; ++i) {
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                F(a, b) += u_trial[3 * i + a] * grad_n[i][b];
            }
        }
    }
    const double jac = F.determinant();
    if (!(jac > 1.0e-12) || !std::isfinite(jac)) {
        return result;  // 当前构形翻转 (detJ 失效) -> cutback
    }

    // --- 3) Green-Lagrange 应变 (张量分量) ---
    const Eigen::Matrix3d eg = 0.5 * (F.transpose() * F - Eigen::Matrix3d::Identity());

    // --- 4) 第二 Piola 应力 S = C : E (SVK), Voigt [11,22,33,12,23,13],
    //        工程剪应变约定 (与小应变 D 矩阵一致) ---
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double mu = E / (2.0 * (1.0 + nu));

    Eigen::Matrix<double, 6, 1> s_voigt;
    s_voigt[0] = (lam + 2.0 * mu) * eg(0, 0) + lam * (eg(1, 1) + eg(2, 2));
    s_voigt[1] = (lam + 2.0 * mu) * eg(1, 1) + lam * (eg(0, 0) + eg(2, 2));
    s_voigt[2] = (lam + 2.0 * mu) * eg(2, 2) + lam * (eg(0, 0) + eg(1, 1));
    s_voigt[3] = 2.0 * mu * eg(0, 1);  // S12 张量分量
    s_voigt[4] = 2.0 * mu * eg(1, 2);  // S23 张量分量
    s_voigt[5] = 2.0 * mu * eg(0, 2);  // S13 张量分量

    Eigen::Matrix3d s_tensor;
    s_tensor << s_voigt[0], s_voigt[3], s_voigt[5],
                s_voigt[3], s_voigt[1], s_voigt[4],
                s_voigt[5], s_voigt[4], s_voigt[2];

    // --- 5) 内力 f_int = V0 * B_L^T * S
    //     f_Aa = V0 * sum_j gradN[A][j] * S_aj ---
    for (int a_idx = 0; a_idx < 4; ++a_idx) {
        for (int a = 0; a < 3; ++a) {
            double acc = 0.0;
            for (int j = 0; j < 3; ++j) {
                acc += grad_n[a_idx][j] * s_tensor(a, j);
            }
            result.f_int[3 * a_idx + a] = v0 * acc;
        }
    }

    // --- 6) 切线: f_int 对单位节点位移扰动的解析变分 (精确, 含材料/初始
    //     位移/几何刚度), 组装 12x12 ---
    if (need_tangent) {
        // 单位扰动 (B, b): dF[a][c] = delta_ab * gradN[B][c]
        // dE[i][j] = 1/2 (F[b][i] gradN[B][j] + gradN[B][i] F[b][j])
        // dS[i][j] = lam * delta_ij * tr(dE) + 2 mu * dE[i][j]
        // d f_Aa   = V0 * sum_j gradN[A][j] * dS_aj
        Eigen::Matrix<double, 12, 12> ke = Eigen::Matrix<double, 12, 12>::Zero();
        for (int b_idx = 0; b_idx < 4; ++b_idx) {
            for (int b = 0; b < 3; ++b) {
                Eigen::Matrix3d de;
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        de(i, j) = 0.5 * (F(b, i) * grad_n[b_idx][j] +
                                          grad_n[b_idx][i] * F(b, j));
                    }
                }
                const double tr_de = de.trace();
                Eigen::Matrix3d ds;
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        ds(i, j) = 2.0 * mu * de(i, j);
                    }
                    ds(i, i) += lam * tr_de;
                }
                for (int a_idx = 0; a_idx < 4; ++a_idx) {
                    for (int a = 0; a < 3; ++a) {
                        double acc = 0.0;
                        for (int j = 0; j < 3; ++j) {
                            acc += grad_n[a_idx][j] * ds(a, j);
                        }
                        ke(3 * a_idx + a, 3 * b_idx + b) = v0 * acc;
                    }
                }
            }
        }
        for (int i = 0; i < 144; ++i) {
            result.ke[i] = ke(i);
        }
        result.tangent_valid = true;
    }

    // --- 7) trial 状态 (输出子集): 当前构形 Cauchy 应力、对数应变、体积 ---
    const Eigen::Matrix3d sigma = (1.0 / jac) * F * s_tensor * F.transpose();
    // 对数应变: C = F^T F 的谱分解, LE = Q diag(0.5 ln c_i) Q^T
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(F.transpose() * F);
    Eigen::Matrix3d le = Eigen::Matrix3d::Zero();
    if (es.info() == Eigen::Success) {
        Eigen::Matrix3d le_diag = Eigen::Matrix3d::Zero();
        for (int i = 0; i < 3; ++i) {
            const double c = es.eigenvalues()(i);
            le_diag(i, i) = (c > 1.0e-300) ? 0.5 * std::log(c) : -345.0;
        }
        le = es.eigenvectors() * le_diag * es.eigenvectors().transpose();
    }

    result.trial.stress[0] = sigma(0, 0);
    result.trial.stress[1] = sigma(1, 1);
    result.trial.stress[2] = sigma(2, 2);
    result.trial.stress[3] = sigma(0, 1);
    result.trial.stress[4] = sigma(1, 2);
    result.trial.stress[5] = sigma(0, 2);
    result.trial.le_strain[0] = le(0, 0);
    result.trial.le_strain[1] = le(1, 1);
    result.trial.le_strain[2] = le(2, 2);
    result.trial.le_strain[3] = le(0, 1);
    result.trial.le_strain[4] = le(1, 2);
    result.trial.le_strain[5] = le(0, 2);
    result.trial.evol = jac * v0;
    result.trial.initialized = true;

    result.geom_ok = true;
    return result;
}

}  // namespace tet4_lg
