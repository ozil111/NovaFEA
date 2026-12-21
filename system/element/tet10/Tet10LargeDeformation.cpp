// Tet10LargeDeformation.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 *
 * C3D10 (二阶四面体) 大变形 (NLGEOM) 单元内核 — 4 高斯点 Hughes-Winget 中点增量格式。
 * 算法约定复用 tet4_lg / c3d8_lg 的 HW 增量运动学 / Cauchy 应力增量更新 /
 * 当前构形内力 / FD 切线框架，几何机械（高斯表、形函数导数、相对 Hadamard
 * detJ 准则）复用小应变 Tet10 核 (Tet10StiffnessMatrix.cpp) 的约定，逐积分点
 * 独立计算：
 *   - 4 个高斯点（第 k 点 = 第 k 个体积坐标取 b，权重 w = 1/24），每点独立
 *     初始/中点/终点构形梯度与 HW 应力历史；
 *   - 任一构形任一 IP detJ 非有限/非正或相对 Hadamard 上界近奇异
 *     -> geom_ok=false -> 调用方 cutback；
 *   - sigma_trial^ip = dR^ip sigma_n^ip dR^ipᵀ + C : de^ip；
 *   - f_Aa = Σ_ip w·detJ_end^ip·sigma_aj^ip·∂N_A/∂x_j|_end；
 *   - 切线：对试位移的中心差分 FD + 对称化（装配端 LDLT 只读下三角）；
 *   - 逐 IP LE = 0.5 log(FFᵀ)（工程剪输出），EVOL = Σ w·detJ_end。
 */

#include "Tet10LargeDeformation.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace tet10_lg {
namespace {

using Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat30 = Eigen::Matrix<double, 30, 30>;

// 高斯点坐标与权重（与 Tet10StiffnessMatrix.cpp 同一张表）。
constexpr double kGaussA = 0.13819660112501050798;  // (5-√5)/20
constexpr double kGaussB = 0.58541019662496845446;  // (5+√5)/20
constexpr double kGaussWeight = 1.0 / 24.0;

// (L1,L2,L3,L4)：第 k 个积分点 = 第 k 个体积坐标取 b。
constexpr double kGaussL[4][4] = {
    {kGaussB, kGaussA, kGaussA, kGaussA},
    {kGaussA, kGaussB, kGaussA, kGaussA},
    {kGaussA, kGaussA, kGaussB, kGaussA},
    {kGaussA, kGaussA, kGaussA, kGaussB},
};

// 边中点节点（局部编号 5..10，0 基为 4..9）对应的 (L_p, L_q)。
constexpr int kMidEdge[6][2] = {
    {0, 1},  // 5  = mid(1,2)
    {1, 2},  // 6  = mid(2,3)
    {0, 2},  // 7  = mid(1,3)
    {0, 3},  // 8  = mid(1,4)
    {1, 3},  // 9  = mid(2,4)
    {2, 3},  // 10 = mid(3,4)
};

// detJ 相对奇异性准则（与小应变 Tet10 核同一几何相对准则）。
constexpr double kMinRelDetJ = 1.0e-12;

// 形函数导数 ∂N_A/∂L_i（A = 0..9 节点，i = 0..3 对应 L1..L4）。
void shape_derivatives_L(const double (&L)[4], double (&dNdL)[10][4]) {
    for (int A = 0; A < 10; ++A) {
        for (int i = 0; i < 4; ++i) {
            dNdL[A][i] = 0.0;
        }
    }
    for (int i = 0; i < 4; ++i) {
        dNdL[i][i] = 4.0 * L[i] - 1.0;  // 角点 N_i = L_i(2L_i-1)
    }
    for (int e = 0; e < 6; ++e) {
        const int p = kMidEdge[e][0];
        const int q = kMidEdge[e][1];
        dNdL[4 + e][p] = 4.0 * L[q];  // N_e = 4 L_p L_q
        dNdL[4 + e][q] = 4.0 * L[p];
    }
}

// 任一构形 x (node-major 30 double) 在积分点处的物理梯度与 detJ。
// (ξ,η,ζ) = (L2,L3,L4)，链式法则：∂N/∂ξ = -∂N/∂L1 + ∂N/∂L2 等。
// detJ 非有限/非正或相对 Hadamard 上界近奇异时返回 false。
bool config_gradients(const double* x, const double (&L)[4],
                      double (&grad)[10][3], double& detJ) {
    double dNdL[10][4];
    shape_derivatives_L(L, dNdL);

    double dNdxi[10][3];
    for (int A = 0; A < 10; ++A) {
        dNdxi[A][0] = -dNdL[A][0] + dNdL[A][1];
        dNdxi[A][1] = -dNdL[A][0] + dNdL[A][2];
        dNdxi[A][2] = -dNdL[A][0] + dNdL[A][3];
    }

    Matrix3d J = Matrix3d::Zero();
    for (int A = 0; A < 10; ++A) {
        for (int i = 0; i < 3; ++i) {
            J(i, 0) += x[3 * A + i] * dNdxi[A][0];
            J(i, 1) += x[3 * A + i] * dNdxi[A][1];
            J(i, 2) += x[3 * A + i] * dNdxi[A][2];
        }
    }

    detJ = J.determinant();
    if (!std::isfinite(detJ) || detJ <= 0.0) {
        return false;
    }
    const double hadamard = J.col(0).norm() * J.col(1).norm() * J.col(2).norm();
    if (detJ < kMinRelDetJ * hadamard) {
        return false;  // 近奇异 Jacobian（相对意义下）
    }

    const Matrix3d JinvT = J.inverse().transpose();
    for (int A = 0; A < 10; ++A) {
        const Eigen::Vector3d q(dNdxi[A][0], dNdxi[A][1], dNdxi[A][2]);
        const Eigen::Vector3d g = JinvT * q;
        grad[A][0] = g(0);
        grad[A][1] = g(1);
        grad[A][2] = g(2);
    }
    return true;
}

// 单一构形在 4 个高斯点的几何。
struct ConfigGeom {
    double det[4] = {};            // detJ
    double grad[4][10][3] = {};    // g[ip][A][i] = ∂N_A/∂x_i
};

bool build_config_geom(const double* x, ConfigGeom& g) {
    for (int ip = 0; ip < 4; ++ip) {
        double gr[10][3];
        double det = 0.0;
        if (!config_gradients(x, kGaussL[ip], gr, det)) {
            return false;
        }
        g.det[ip] = det;
        for (int A = 0; A < 10; ++A) {
            for (int i = 0; i < 3; ++i) {
                g.grad[ip][A][i] = gr[A][i];
            }
        }
    }
    return true;
}

// 线弹性矩阵 (Voigt [11,22,33,12,23,13]，工程剪；同小应变 D 矩阵)。
Mat6 tet10_dmat(double e, double nu) {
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

// HW 核心计算结果（FD 切线复用；LE 仅 trial 输出需要，不在核心内计算）。
struct Tet10LGCore {
    bool ok = false;
    std::array<Matrix3d, 4> sigma{};  // trial Cauchy 应力（逐 IP）
    double f_int[30] = {};            // 当前构形内力
    double evol = 0.0;                // 当前构形体积 Σ w·detJ_end
};

// 4 点 HW 中点增量 + 逐 IP Cauchy 应力更新 + 当前构形内力（纯函数）。
// 每次试算均从已提交状态 (u_n, sigma_n^ip) 出发。
Tet10LGCore tet10_lg_core(const double* u_n,
                          const std::array<Matrix3d, 4>& s_n,
                          const double* u_trial, double e, double nu,
                          const ConfigGeom& geom_mid,
                          const ConfigGeom& geom_end) {
    Tet10LGCore core;
    const Mat6 D = tet10_dmat(e, nu);

    for (int ip = 0; ip < 4; ++ip) {
        const double (&g_mid)[10][3] = geom_mid.grad[ip];
        const double (&g_end)[10][3] = geom_end.grad[ip];
        const double det_end = geom_end.det[ip];

        // --- HW 中点增量运动学（同 tet4_lg / c3d8_lg，逐 IP）---
        // H = grad_mid(u_trial - u_n)
        Matrix3d h_inc = Matrix3d::Zero();
        for (int A = 0; A < 10; ++A) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    h_inc(a, b) +=
                        (u_trial[3 * A + a] - u_n[3 * A + a]) * g_mid[A][b];
                }
            }
        }
        // 增量应变（Voigt 工程剪 [11,22,33,12,23,13]）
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
        const Vec6 ds = D * de;
        Matrix3d& sig = core.sigma[static_cast<size_t>(ip)];
        sig = dr * s_n[static_cast<size_t>(ip)] * dr.transpose();
        sig(0, 0) += ds(0);
        sig(1, 1) += ds(1);
        sig(2, 2) += ds(2);
        sig(0, 1) += ds(3);
        sig(1, 0) += ds(3);
        sig(1, 2) += ds(4);
        sig(2, 1) += ds(4);
        sig(0, 2) += ds(5);
        sig(2, 0) += ds(5);

        // --- 当前构形内力: f_Aa += w·detJ_end·sigma_aj·∂N_A/∂x_j|_end ---
        const double weight = kGaussWeight * det_end;
        core.evol += weight;
        for (int A = 0; A < 10; ++A) {
            for (int a = 0; a < 3; ++a) {
                double acc = 0.0;
                for (int j = 0; j < 3; ++j) {
                    acc += sig(a, j) * g_end[A][j];
                }
                core.f_int[3 * A + a] += weight * acc;
            }
        }
    }

    core.ok = true;
    return core;
}

// 空间对数应变 LE = 0.5 Q diag(ln λ_i) Q^T（b = FF^T 谱分解），
// 剪分量输出工程剪（约定同 tet4_lg / c3d8_lg）。
void spatial_log_strain(const Matrix3d& F, double (&le6)[6]) {
    for (int c = 0; c < 6; ++c) le6[c] = 0.0;
    Eigen::SelfAdjointEigenSolver<Matrix3d> es(F * F.transpose());
    if (es.info() != Eigen::Success) {
        return;  // 谱分解失败：输出零（同 tet4_lg 兜底）
    }
    Matrix3d le_diag = Matrix3d::Zero();
    for (int i = 0; i < 3; ++i) {
        const double c = es.eigenvalues()(i);
        le_diag(i, i) = (c > 1.0e-300) ? 0.5 * std::log(c) : -345.0;
    }
    const Matrix3d le = es.eigenvectors() * le_diag * es.eigenvectors().transpose();
    le6[0] = le(0, 0);
    le6[1] = le(1, 1);
    le6[2] = le(2, 2);
    le6[3] = 2.0 * le(0, 1);
    le6[4] = 2.0 * le(1, 2);
    le6[5] = 2.0 * le(0, 2);
}

}  // namespace

Tet10LGElementResult compute_tet10_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D10LGState& state_n,
    double E, double nu,
    bool need_tangent)
{
    Tet10LGElementResult result;

    // --- 1) 初始构形几何校验 + 参考物理梯度（LE 输出用）---
    // 准则同小应变 Tet10 核：任一 IP detJ0 非有限/非正或相对奇异
    // -> geom_ok=false（cutback 至步长下限后显式失败，报告单元号）。
    double g0[4][10][3];  // g0[ip][A][i] = ∂N_A/∂X_i at Gauss point ip
    for (int ip = 0; ip < 4; ++ip) {
        double det0 = 0.0;
        double g[10][3];
        if (!config_gradients(coords0, kGaussL[ip], g, det0)) {
            return result;  // 退化/无效初始单元
        }
        for (int A = 0; A < 10; ++A) {
            for (int i = 0; i < 3; ++i) {
                g0[ip][A][i] = g[A][i];
            }
        }
    }

    // --- 2) 已提交逐 IP Cauchy 应力（首增量取零）---
    std::array<Matrix3d, 4> s_n;
    s_n.fill(Matrix3d::Zero());
    if (state_n.initialized) {
        for (int ip = 0; ip < 4; ++ip) {
            Matrix3d& s = s_n[static_cast<size_t>(ip)];
            s(0, 0) = state_n.stress[ip][0];
            s(1, 1) = state_n.stress[ip][1];
            s(2, 2) = state_n.stress[ip][2];
            s(0, 1) = state_n.stress[ip][3];
            s(1, 0) = state_n.stress[ip][3];
            s(1, 2) = state_n.stress[ip][4];
            s(2, 1) = state_n.stress[ip][4];
            s(0, 2) = state_n.stress[ip][5];
            s(2, 0) = state_n.stress[ip][5];
        }
    }

    // --- 3) 4 点 HW 中点增量 + 当前构形内力 ---
    double x_mid[30], x_end[30];
    for (int i = 0; i < 30; ++i) {
        const double x_n_i = coords0[i] + u_n[i];
        x_mid[i] = x_n_i + 0.5 * (u_trial[i] - u_n[i]);
        x_end[i] = coords0[i] + u_trial[i];
    }
    ConfigGeom geom_mid, geom_end;
    if (!build_config_geom(x_mid, geom_mid) ||
        !build_config_geom(x_end, geom_end)) {
        return result;  // 中点/终点构形翻转或退化 -> cutback
    }
    const Tet10LGCore core =
        tet10_lg_core(u_n, s_n, u_trial, E, nu, geom_mid, geom_end);
    if (!core.ok) {
        return result;
    }
    for (int i = 0; i < 30; ++i) {
        result.f_int[i] = core.f_int[i];
    }

    // --- 4) 切线: 对试位移的中心差分 FD + 对称化 ---
    //     步长由单元局部几何导出，与绝对坐标量级解耦（同 tet4_lg）：
    //       h = 1e-5 * l_max（当前提交构形角点最大边长）；
    //     数值下限 h_floor = 1e4 * eps * x_mag 仅在大坐标下生效。
    if (need_tangent) {
        double x_n_cur[30];
        double l_max2 = 0.0, x_mag = 0.0;
        for (int i = 0; i < 30; ++i) {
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
            return result;  // 无有效局部尺度 -> cutback, 不产出无意义切线
        }

        Mat30 ke = Mat30::Zero();
        double u_plus[30], u_minus[30];
        double x_mid_p[30], x_mid_m[30], x_end_p[30], x_end_m[30];
        for (int j = 0; j < 30; ++j) {
            std::copy(u_trial, u_trial + 30, u_plus);
            std::copy(u_trial, u_trial + 30, u_minus);
            u_plus[j] += h_step;
            u_minus[j] -= h_step;
            for (int i = 0; i < 30; ++i) {
                const double x_n_i = coords0[i] + u_n[i];
                x_mid_p[i] = x_n_i + 0.5 * (u_plus[i] - u_n[i]);
                x_mid_m[i] = x_n_i + 0.5 * (u_minus[i] - u_n[i]);
                x_end_p[i] = coords0[i] + u_plus[i];
                x_end_m[i] = coords0[i] + u_minus[i];
            }
            ConfigGeom geom_mid_p, geom_end_p, geom_mid_m, geom_end_m;
            if (!build_config_geom(x_mid_p, geom_mid_p) ||
                !build_config_geom(x_end_p, geom_end_p) ||
                !build_config_geom(x_mid_m, geom_mid_m) ||
                !build_config_geom(x_end_m, geom_end_m)) {
                return result;  // 扰动构形失效 -> cutback, 不产出不一致切线
            }
            const Tet10LGCore rp =
                tet10_lg_core(u_n, s_n, u_plus, E, nu, geom_mid_p, geom_end_p);
            const Tet10LGCore rm =
                tet10_lg_core(u_n, s_n, u_minus, E, nu, geom_mid_m, geom_end_m);
            if (!rp.ok || !rm.ok) {
                return result;
            }
            for (int i = 0; i < 30; ++i) {
                ke(i, j) = (rp.f_int[i] - rm.f_int[i]) / (2.0 * h_step);
            }
        }
        // 对称化 (装配端 LDLT 只读下三角会静默对称化)
        for (int i = 0; i < 30; ++i) {
            for (int j = i + 1; j < 30; ++j) {
                const double k_sym = 0.5 * (ke(i, j) + ke(j, i));
                ke(i, j) = k_sym;
                ke(j, i) = k_sym;
            }
        }
        // 行主序拷贝 (装配端 NonlinearAssembly.cpp 按 ke[i*30+j] 读取)
        for (int r = 0; r < 30; ++r) {
            for (int c = 0; c < 30; ++c) {
                result.ke[r * 30 + c] = ke(r, c);
            }
        }
        result.tangent_valid = true;
    }

    // --- 5) trial 状态: 逐 IP 当前构形 Cauchy 应力、对数应变、体积 ---
    for (int ip = 0; ip < 4; ++ip) {
        const Matrix3d& sig = core.sigma[static_cast<size_t>(ip)];
        result.trial.stress[ip][0] = sig(0, 0);
        result.trial.stress[ip][1] = sig(1, 1);
        result.trial.stress[ip][2] = sig(2, 2);
        result.trial.stress[ip][3] = sig(0, 1);
        result.trial.stress[ip][4] = sig(1, 2);
        result.trial.stress[ip][5] = sig(0, 2);

        // 空间对数应变（相对初始构形）: F_ip = I + grad_0(u_trial)
        Matrix3d F = Matrix3d::Identity();
        for (int A = 0; A < 10; ++A) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    F(a, b) += u_trial[3 * A + a] * g0[ip][A][b];
                }
            }
        }
        spatial_log_strain(F, result.trial.le_strain[ip]);
    }
    result.trial.evol = core.evol;
    result.trial.initialized = true;

    result.geom_ok = true;
    return result;
}

}  // namespace tet10_lg
