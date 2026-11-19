// C3D8LargeDeformation.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 *
 * C3D8 全积分大变形 (NLGEOM) 单元内核 — 8 高斯点 Hughes-Winget 中点增量格式。
 * 算法约定复用 tet4_lg (Tet4LargeDeformation.cpp) 的 HW 增量运动学 /
 * Cauchy 应力增量更新 / 当前构形内力 / FD 切线框架，几何机械（高斯表、
 * 形函数导数、相对 Hadamard detJ 准则）复用小应变 C3D8 核
 * (C3D8StiffnessMatrix.cpp) 的约定，逐积分点独立计算：
 *   - 8 个高斯点（2×2×2，IP 编号顺序与 Abaqus 一致：ζ 外层、η 中层、
 *     ξ 内层），每点独立 J0/J_mid/J_end 与 HW 应力历史；
 *   - 有限变形 B-bar（选择性缩减积分，同小应变核 β̄ 技术，lg09 归因
 *     修复）：应变增量正分量做中点构形体积平均修正，内力虚功梯度做
 *     终点构形体积平均修正，LE 输出用 F̄ = F(J̄/J)^(1/3)；
 *   - 中点/终点构形任一 IP detJ 非有限/非正（或相对初始体积退化）
 *     -> geom_ok=false -> 调用方 cutback（LG12 行为护栏）；
 *   - sigma_trial^ip = dR^ip sigma_n^ip dR^ipᵀ + C : dē^ip；
 *   - f_A = Σ_ip J̄·detJ0^ip · (B̄_end^ip)ᵀ · sigma^ip（修正体积权重
 *     J̄ = V_end/V_0，lg09 内力候选 A/B；平均梯度仍按 detJ_end 加权）；
 *   - 切线为中心差分 FD 切线 + 对称化（内力对试位移线性化）；
 *   - 逐 IP LE = 0.5 log(F̄F̄ᵀ)（工程剪输出），EVOL = Σ w·detJ_end。
 */

#include "C3D8LargeDeformation.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace c3d8_lg {
namespace {

using Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat24 = Eigen::Matrix<double, 24, 24>;

// 节点参数坐标（与 C3D8StiffnessMatrix.cpp 一致，Abaqus 六面体节点编号）
constexpr double kXiNode[8]   = {-1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0};
constexpr double kEtaNode[8]  = {-1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0};
constexpr double kZetaNode[8] = {-1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0};

// 2×2×2 高斯点，顺序与 Abaqus 六面体积分点编号一致（ζ 外层、η 中层、
// ξ 内层循环；与小应变 C3D8 核同一张表）。权重恒为 1。
constexpr double kGauss = 0.57735026918962576451;  // 1/√3
constexpr double kGpXi[8]   = {-kGauss,  kGauss, -kGauss,  kGauss,
                               -kGauss,  kGauss, -kGauss,  kGauss};
constexpr double kGpEta[8]  = {-kGauss, -kGauss,  kGauss,  kGauss,
                               -kGauss, -kGauss,  kGauss,  kGauss};
constexpr double kGpZeta[8] = {-kGauss, -kGauss, -kGauss, -kGauss,
                                kGauss,  kGauss,  kGauss,  kGauss};

// detJ 相对奇异性准则（同小应变 C3D8 核 / kMinRelDetJ）
constexpr double kMinRelDetJ = 1.0e-12;

// -------------------------------------------------------------------
// 形函数导数 ∂N_A/∂ξ, ∂N_A/∂η, ∂N_A/∂ζ（8 个节点；同小应变核）
// -------------------------------------------------------------------
void shape_derivatives(
    double xi, double eta, double zeta,
    double (&dNdxi)[8], double (&dNdeta)[8], double (&dNdzeta)[8]
) {
    for (int A = 0; A < 8; ++A) {
        const double xi_A   = kXiNode[A];
        const double eta_A  = kEtaNode[A];
        const double zeta_A = kZetaNode[A];
        dNdxi[A]   = 0.125 * xi_A   * (1.0 + eta  * eta_A)  * (1.0 + zeta * zeta_A);
        dNdeta[A]  = 0.125 * eta_A  * (1.0 + xi   * xi_A)   * (1.0 + zeta * zeta_A);
        dNdzeta[A] = 0.125 * zeta_A * (1.0 + xi   * xi_A)   * (1.0 + eta  * eta_A);
    }
}

// -------------------------------------------------------------------
// 任一构形 x (node-major 24 double) 在参数坐标处的 Jacobian 与物理梯度。
// 物理梯度: grad(A,i) = ∂N_A/∂x_i = Σ_j J^{-1}(j,i) · ∂N_A/∂ξ_j。
// detJ 非有限/非正或相对 Hadamard 上界近奇异时返回 false。
// -------------------------------------------------------------------
bool config_gradients(const double* x, double xi, double eta, double zeta,
                      double (&grad)[8][3], double& detJ) {
    double dNdxi[8], dNdeta[8], dNdzeta[8];
    shape_derivatives(xi, eta, zeta, dNdxi, dNdeta, dNdzeta);

    Matrix3d J = Matrix3d::Zero();
    for (int A = 0; A < 8; ++A) {
        J(0, 0) += x[3 * A + 0] * dNdxi[A];
        J(0, 1) += x[3 * A + 0] * dNdeta[A];
        J(0, 2) += x[3 * A + 0] * dNdzeta[A];
        J(1, 0) += x[3 * A + 1] * dNdxi[A];
        J(1, 1) += x[3 * A + 1] * dNdeta[A];
        J(1, 2) += x[3 * A + 1] * dNdzeta[A];
        J(2, 0) += x[3 * A + 2] * dNdxi[A];
        J(2, 1) += x[3 * A + 2] * dNdeta[A];
        J(2, 2) += x[3 * A + 2] * dNdzeta[A];
    }

    detJ = J.determinant();
    if (!std::isfinite(detJ) || detJ <= 0.0) {
        return false;
    }
    const double hadamard = J.col(0).norm() * J.col(1).norm() * J.col(2).norm();
    if (detJ < kMinRelDetJ * hadamard) {
        return false;  // 近奇异 Jacobian（相对意义下）
    }

    const Matrix3d Jinv = J.inverse();
    for (int A = 0; A < 8; ++A) {
        for (int i = 0; i < 3; ++i) {
            grad[A][i] = dNdxi[A] * Jinv(0, i)
                       + dNdeta[A] * Jinv(1, i)
                       + dNdzeta[A] * Jinv(2, i);
        }
    }
    return true;
}

// 线弹性矩阵（Voigt [11,22,33,12,23,13]，工程剪；同 tet4_lg / 小应变 D）
Mat6 c3d8_dmat(double e, double nu) {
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
struct C3D8LGCore {
    bool ok = false;
    std::array<Matrix3d, 8> sigma{};  // trial Cauchy 应力（逐 IP）
    double f_int[24] = {};            // 当前构形内力
    double evol = 0.0;                // 当前构形体积 Σ w·detJ_end
};

// 8 点 HW 中点增量 + 逐 IP Cauchy 应力更新 + 当前构形内力（纯函数）。
// 每次试算均从已提交状态 (u_n, sigma_n^ip) 出发。
// 初始构形各 IP 的 detJ0 与参考梯度由调用方先行计算并校验（几何护栏同
// 小应变核）：coords0 不随 FD 扰动变化，49 次 core 调用（1 次 primal +
// 24 dof × ±h）共享同一 g0_ip/det0_ip/vol0，避免每次重算 8 个初始构形梯度。
//
// 有限变形 B-bar（选择性缩减积分，同小应变 C3D8 核的 β̄ 技术；参考
// Solid_isoparametric_quadrilaterals_and_hexahedra.md "Fully integrated
// first-order isoparametric elements"）：
//   - 应变增量（中点构形）：dē_ii = H_ii + (⟨tr H⟩_mid − tr H)/3，
//     ⟨tr H⟩_mid = Σ_{A,a} Δu_Aa·⟨∂N_A/∂x_a⟩_mid，剪分量不变；
//   - 内力虚功（终点构形）：f_Aa += J̄·detJ0·(tr σ/3)·
//     (⟨∂N_A/∂x_a⟩_end − ∂N_A/∂x_a|_end)，即 B̄ᵀ σ 的体积修正项，
//     剪切项不变；积分权重用修正体积 J̄·detJ0 而非逐点 detJ_end
//     （lg09 残差归因候选 A/B，平均梯度仍按 detJ_end 加权）；
//   - 均匀变形 / 常应变 / 无散场下修正恒为零，退化为逐点 HW 格式
//     （LG00–LG08 全绿的均匀场不退化）。
C3D8LGCore c3d8_lg_core(const double* coords0, const double* u_n,
                        const std::array<Matrix3d, 8>& s_n,
                        const double* u_trial, double e, double nu,
                        const double (&g0_ip)[8][8][3],
                        const double (&det0_ip)[8], double vol0) {
    C3D8LGCore core;

    double x_mid[24], x_end[24];
    for (int i = 0; i < 24; ++i) {
        const double x_n_i = coords0[i] + u_n[i];
        x_mid[i] = x_n_i + 0.5 * (u_trial[i] - u_n[i]);
        x_end[i] = coords0[i] + u_trial[i];
    }

    // --- Pass 1: 收集中点/终点梯度与 detJ，计算体积平均梯度 ---
    // （初始构形梯度 g0_ip/det0_ip/vol0 由调用方一次算好后传入）
    double g_mid_ip[8][8][3], g_end_ip[8][8][3];
    double det_mid_ip[8], det_end_ip[8];
    double sum_mid[8][3] = {}, sum_end[8][3] = {};
    double vol_mid = 0.0, vol_end = 0.0;
    for (int ip = 0; ip < 8; ++ip) {
        if (!config_gradients(x_mid, kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                              g_mid_ip[ip], det_mid_ip[ip]) ||
            !config_gradients(x_end, kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                              g_end_ip[ip], det_end_ip[ip])) {
            return core;  // 中点/终点构形翻转或退化 -> cutback
        }
        vol_mid += det_mid_ip[ip];
        vol_end += det_end_ip[ip];
        for (int K = 0; K < 8; ++K) {
            for (int j = 0; j < 3; ++j) {
                sum_mid[K][j] += det_mid_ip[ip] * g_mid_ip[ip][K][j];
                sum_end[K][j] += det_end_ip[ip] * g_end_ip[ip][K][j];
            }
        }
    }
    // ⟨∂N_K/∂x_j⟩（中点构形加权 / 终点构形加权；构造同小应变核 avg_grad）
    double avg_mid[8][3], avg_end[8][3];
    for (int K = 0; K < 8; ++K) {
        for (int j = 0; j < 3; ++j) {
            avg_mid[K][j] = sum_mid[K][j] / vol_mid;
            avg_end[K][j] = sum_end[K][j] / vol_end;
        }
    }

    const Mat6 D = c3d8_dmat(e, nu);
    std::fill(core.sigma.begin(), core.sigma.end(), Matrix3d::Zero());

    // --- Pass 2: 逐 IP HW 增量 + B-bar 应变修正 + 当前构形内力 ---
    for (int ip = 0; ip < 8; ++ip) {
        const double(&g_mid)[8][3] = g_mid_ip[ip];
        const double(&g_end)[8][3] = g_end_ip[ip];
        const double det_end = det_end_ip[ip];

        // --- HW 中点增量运动学（同 tet4_lg，逐 IP）---
        // H = grad_mid(u_trial - u_n)
        Matrix3d h_inc = Matrix3d::Zero();
        for (int A = 0; A < 8; ++A) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    h_inc(a, b) +=
                        (u_trial[3 * A + a] - u_n[3 * A + a]) * g_mid[A][b];
                }
            }
        }
        // 增量应变（Voigt 工程剪 [11,22,33,12,23,13]）+ 体积平均修正：
        // 正应变 dē_ii = H_ii + (⟨tr H⟩_mid − tr H)/3，剪分量不变。
        Vec6 de;
        de << h_inc(0, 0), h_inc(1, 1), h_inc(2, 2),
            h_inc(0, 1) + h_inc(1, 0),
            h_inc(1, 2) + h_inc(2, 1),
            h_inc(0, 2) + h_inc(2, 0);
        const double tr_h = h_inc(0, 0) + h_inc(1, 1) + h_inc(2, 2);
        double tr_h_avg = 0.0;  // ⟨tr H⟩ = Σ_{A,a} Δu_Aa·⟨∂N_A/∂x_a⟩_mid
        for (int A = 0; A < 8; ++A) {
            for (int a = 0; a < 3; ++a) {
                tr_h_avg +=
                    (u_trial[3 * A + a] - u_n[3 * A + a]) * avg_mid[A][a];
            }
        }
        const double vol_corr = (tr_h_avg - tr_h) / 3.0;
        de(0) += vol_corr;
        de(1) += vol_corr;
        de(2) += vol_corr;
        // Cayley 旋转: dR = (I - W/2)^-1 (I + W/2), W = skew(H)
        const Matrix3d dw = 0.5 * (h_inc - h_inc.transpose());
        const Matrix3d amat = Matrix3d::Identity() - 0.5 * dw;
        const Matrix3d bmat = Matrix3d::Identity() + 0.5 * dw;
        const Matrix3d dr = amat.inverse() * bmat;

        // --- Cauchy 应力增量更新: sigma = dR sigma_n dR^T + C:dē ---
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

        // --- 当前构形内力贡献（B̄ᵀ σ 体积修正项）---
        // f_Aa += J̄·detJ0 · [ sigma_aj·grad_end(N_A)_j
        //        + (tr σ/3)·(⟨∂N_A/∂x_a⟩_end − ∂N_A/∂x_a|_end) ]
        // （修正体积权重 J̄ = V_end/V_0，lg09 内力候选 A/B；均匀变形下
        //   J̄·detJ0 = detJ_end，退化回标准格式；平均梯度 avg_end 仍按
        //   detJ_end 加权；EVOL 保持实际当前体积 Σ detJ_end）
        const double tr_sig_third =
            (sig(0, 0) + sig(1, 1) + sig(2, 2)) / 3.0;
        const double f_weight = (vol_end / vol0) * det0_ip[ip];
        core.evol += det_end;
        for (int A = 0; A < 8; ++A) {
            for (int a = 0; a < 3; ++a) {
                double acc = 0.0;
                for (int j = 0; j < 3; ++j) {
                    acc += sig(a, j) * g_end[A][j];
                }
                acc += tr_sig_third * (avg_end[A][a] - g_end[A][a]);
                core.f_int[3 * A + a] += f_weight * acc;
            }
        }
    }

    core.ok = true;
    return core;
}

// 空间对数应变 LE = 0.5 Q diag(ln λ_i) Q^T（b = FF^T 谱分解），
// 剪分量输出工程剪（约定同 tet4_lg / C3D8R compute_spatial_log_strain）。
void spatial_log_strain(const Matrix3d& F, double (&le6)[6]) {
    for (int c = 0; c < 6; ++c) le6[c] = 0.0;
    Eigen::SelfAdjointEigenSolver<Matrix3d> es(F * F.transpose());
    if (es.info() != Eigen::Success) {
        return;  // 谱分解失败：输出零（同 tet4_lg 兜底）
    }
    Eigen::Matrix3d le_diag = Eigen::Matrix3d::Zero();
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

C3D8FullLGElementResult compute_c3d8_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8FullLGState& state_n,
    double E, double nu,
    bool need_tangent)
{
    C3D8FullLGElementResult result;

    // --- 1) 初始构形几何校验 + 参考物理梯度（LE 输出与 core 共享）---
    // 准则同小应变 C3D8 核：任一 IP detJ0 非有限/非正或相对奇异
    // -> geom_ok=false（cutback 至步长下限后显式失败，报告单元号）。
    double g0[8][8][3];  // g0[ip][A][i] = ∂N_A/∂X_i at Gauss point ip
    double det0_ip[8];   // 逐 IP 初始构形 detJ0（core 复用）
    double vol0 = 0.0;   // 初始构形单元体积 Σ detJ0（LE 输出与 core 共享）
    for (int ip = 0; ip < 8; ++ip) {
        double det0 = 0.0;
        double g[8][3];
        if (!config_gradients(coords0, kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                              g, det0)) {
            return result;  // 退化/无效初始单元
        }
        det0_ip[ip] = det0;
        vol0 += det0;
        for (int A = 0; A < 8; ++A) {
            for (int i = 0; i < 3; ++i) {
                g0[ip][A][i] = g[A][i];
            }
        }
    }

    // --- 2) 已提交逐 IP Cauchy 应力（首增量取零）---
    std::array<Matrix3d, 8> s_n;
    s_n.fill(Matrix3d::Zero());
    if (state_n.initialized) {
        for (int ip = 0; ip < 8; ++ip) {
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

    // --- 3) 8 点 HW 中点增量 + 当前构形内力 ---
    const C3D8LGCore core =
        c3d8_lg_core(coords0, u_n, s_n, u_trial, E, nu, g0, det0_ip, vol0);
    if (!core.ok) {
        return result;  // 中点/终点构形翻转 (detJ 失效) -> cutback
    }
    for (int i = 0; i < 24; ++i) {
        result.f_int[i] = core.f_int[i];
    }

    // --- 4) 切线: FD 中心差分 + 对称化（参照 tet4_lg / C3D8R
    //        compute_meanfield_fd_tangent; 内力对试位移线性化）---
    if (need_tangent) {
        // FD 步长由单元局部几何导出，与绝对坐标量级解耦：
        //   h = 1e-5 * l_max（当前提交构形 coords0 + u_n 的最大边长）；
        // 数值下限 h_floor = 1e4 * eps * x_mag 仅在大坐标（x±h 舍入后
        // 无差别，中心差分失效）时生效。
        double x_n_cur[24];
        double l_max2 = 0.0, x_mag = 0.0;
        for (int i = 0; i < 24; ++i) {
            x_n_cur[i] = coords0[i] + u_n[i];
            x_mag = std::max(x_mag, std::abs(x_n_cur[i]));
        }
        static constexpr int kEdges[12][2] = {
            {0, 1}, {1, 2}, {2, 3}, {3, 0},
            {4, 5}, {5, 6}, {6, 7}, {7, 4},
            {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        for (const auto& edge : kEdges) {
            double l2 = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double dd =
                    x_n_cur[3 * edge[0] + d] - x_n_cur[3 * edge[1] + d];
                l2 += dd * dd;
            }
            l_max2 = std::max(l_max2, l2);
        }
        const double l_max = std::sqrt(l_max2);
        const double h_floor =
            1.0e4 * std::numeric_limits<double>::epsilon() * x_mag;
        const double h_step = std::max(1.0e-5 * l_max, h_floor);
        if (!std::isfinite(l_max) || !(h_step > 0.0) || !std::isfinite(h_step)) {
            return result;  // 无有效局部尺度 -> cutback, 不产出无意义切线
        }
        Mat24 ke = Mat24::Zero();
        double u_plus[24], u_minus[24];
        for (int j = 0; j < 24; ++j) {
            std::copy(u_trial, u_trial + 24, u_plus);
            std::copy(u_trial, u_trial + 24, u_minus);
            const double h = h_step;
            u_plus[j] += h;
            u_minus[j] -= h;
            const C3D8LGCore rp =
                c3d8_lg_core(coords0, u_n, s_n, u_plus, E, nu, g0, det0_ip, vol0);
            const C3D8LGCore rm =
                c3d8_lg_core(coords0, u_n, s_n, u_minus, E, nu, g0, det0_ip, vol0);
            if (!rp.ok || !rm.ok) {
                return result;  // 扰动构形失效 -> cutback, 不产出不一致切线
            }
            for (int i = 0; i < 24; ++i) {
                ke(i, j) = (rp.f_int[i] - rm.f_int[i]) / (2.0 * h);
            }
        }
        // 对称化（装配端 LDLT 只读下三角会静默对称化）
        for (int i = 0; i < 24; ++i) {
            for (int j = i + 1; j < 24; ++j) {
                const double k_sym = 0.5 * (ke(i, j) + ke(j, i));
                ke(i, j) = k_sym;
                ke(j, i) = k_sym;
            }
        }
        // 行主序拷贝（装配端 NonlinearAssembly.cpp 按 ke[i*24+j] 读取）
        for (int r = 0; r < 24; ++r) {
            for (int c = 0; c < 24; ++c) {
                result.ke[r * 24 + c] = ke(r, c);
            }
        }
        result.tangent_valid = true;
    }

    // --- 5) trial 状态: 逐 IP 当前构形 Cauchy 应力、对数应变、体积 ---
    for (int ip = 0; ip < 8; ++ip) {
        const Matrix3d& sig = core.sigma[static_cast<size_t>(ip)];
        result.trial.stress[ip][0] = sig(0, 0);
        result.trial.stress[ip][1] = sig(1, 1);
        result.trial.stress[ip][2] = sig(2, 2);
        result.trial.stress[ip][3] = sig(0, 1);
        result.trial.stress[ip][4] = sig(1, 2);
        result.trial.stress[ip][5] = sig(0, 2);

        // 空间对数应变（相对初始构形）: F_ip = I + grad_0(u_trial)
        Matrix3d F = Matrix3d::Identity();
        for (int A = 0; A < 8; ++A) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    F(a, b) += u_trial[3 * A + a] * g0[ip][A][b];
                }
            }
        }
        // 有限变形 B-bar 输出: F̄ = F·(J̄/J_ip)^(1/3)，J̄ = V_end/V_0
        // （逐 IP 体积替换为单元平均体积；tr(LE) = ln J̄ 单元内均匀，
        // 对齐 Abaqus 全积分一阶单元的选择性缩减积分输出）
        const double j_ip = F.determinant();
        const double j_bar = core.evol / vol0;
        if (std::isfinite(j_ip) && j_ip > 0.0 &&
            std::isfinite(j_bar) && j_bar > 0.0) {
            F *= std::cbrt(j_bar / j_ip);
        }
        spatial_log_strain(F, result.trial.le_strain[ip]);
    }
    result.trial.evol = core.evol;
    result.trial.initialized = true;

    result.geom_ok = true;
    return result;
}

}  // namespace c3d8_lg
