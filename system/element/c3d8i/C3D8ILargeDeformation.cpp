// C3D8ILargeDeformation.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 *
 * C3D8I 大变形 (NLGEOM) 单元内核 — 8 高斯点 Hughes-Winget 中点增量
 * + 当前构形不相容模式 (13 个内部自由度逐增量静力凝聚)。
 *
 * 几何机械（高斯表、形函数导数、相对 Hadamard detJ 准则、增强模态矩阵
 * B_q 的布局）复用小应变 C3D8I 核 (C3D8IStiffnessMatrix.cpp)；增量运动学、
 * Cauchy 客观应力更新、当前构形内力与解析切线复用大变形公共算子
 * (element::large_deformation) 与 C3D8 全积分大变形核
 * (C3D8LargeDeformation.cpp)。与两者的差别只有一处: 不相容模式的
 * Jacobian (t, j(ξ)) 取试算终点构形, 且内部自由度在每次残差求值内
 * 按当前构形虚功凝聚。
 */

#include "C3D8ILargeDeformation.h"

#include "element/hex8/Hex8Geometry.h"

#include "element/large_deformation/HughesWinget.h"
#include "element/large_deformation/SpatialOperator.h"
#include "element/large_deformation/SpatialTangent.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace c3d8i_lg {
namespace {

using Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat24 = Eigen::Matrix<double, 24, 24>;
using Mat13 = Eigen::Matrix<double, 13, 13>;
using Mat6x13 = Eigen::Matrix<double, 6, 13>;
using Vec13 = Eigen::Matrix<double, 13, 1>;
// 解析切线的 37 自由度布局: u(24) | 增强主模态 q_p(9) | 增强体积模态 q_v(4)
using Mat37 = Eigen::Matrix<double, 37, 37>;
using Mat6x37 = Eigen::Matrix<double, 6, 37>;
using Mat24x13 = Eigen::Matrix<double, 24, 13>;
using Mat13x24 = Eigen::Matrix<double, 13, 24>;
namespace ld = element::large_deformation;

using namespace element::hex8;

// 内部自由度凝聚的不动点迭代上限与收敛准则（相对 max|Δq| 的变化量）。
// 中点梯度 L、增强应变矩阵 C 与旋转 dR 都依赖 Δq，需迭代到自洽；
// 未收敛按 cutback 处理，不产出不一致的残量/切线。
constexpr int kMaxCondenseIter = 60;
constexpr double kCondenseTol = 1.0e-12;

// 凝聚平衡残量 Σ_ip detJ_n·Tqᵀ·σ_trial 的相对容差（相对各 IP 投影项绝对值
// 之和的最大分量）。
constexpr double kCondenseResTol = 1.0e-8;

// 残量判据的舍入噪声地板系数。
constexpr double kCondenseResNoise = 1.0e2;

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
    if (!element::geometry_check::check_jacobian(J).ok) {
        return false;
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

// -------------------------------------------------------------------
// 单元中心 Jacobian t = ∂x/∂ξ|ξ=0（不相容模式梯度用）。
// 准则同小应变 C3D8I 核 center_jacobian: det 非有限/非正或相对 Hadamard
// 上界近奇异时返回 false。
// -------------------------------------------------------------------
bool center_jacobian(const double* x, Matrix3d& t, double& det_t) {
    double dNdxi[8], dNdeta[8], dNdzeta[8];
    shape_derivatives(0.0, 0.0, 0.0, dNdxi, dNdeta, dNdzeta);

    t.setZero();
    for (int A = 0; A < 8; ++A) {
        t(0, 0) += x[3 * A + 0] * dNdxi[A];
        t(0, 1) += x[3 * A + 0] * dNdeta[A];
        t(0, 2) += x[3 * A + 0] * dNdzeta[A];
        t(1, 0) += x[3 * A + 1] * dNdxi[A];
        t(1, 1) += x[3 * A + 1] * dNdeta[A];
        t(1, 2) += x[3 * A + 1] * dNdzeta[A];
        t(2, 0) += x[3 * A + 2] * dNdxi[A];
        t(2, 1) += x[3 * A + 2] * dNdeta[A];
        t(2, 2) += x[3 * A + 2] * dNdzeta[A];
    }
    det_t = t.determinant();
    return element::geometry_check::check_jacobian(t).ok;
}

// -------------------------------------------------------------------
// 不相容模式应变矩阵 B_q = [B_α (6×9), B_β (6×4)]（布局同小应变核）。
//   主模态（列 3·i+m：参数方向 i、位移分量 m）：
//     G̃_mj = ξ_i·(t⁻¹)_ij·[j(0)/j(ξ)]·α_{i,m}
//   体积模态（列 9+l）：ε_11 = ε_22 = ε_33 = ϑ_l·[j(0)/j(ξ)]
// Voigt 行序：0->XX, 1->YY, 2->ZZ, 3->XY, 4->YZ, 5->XZ（工程剪应变）。
// -------------------------------------------------------------------
// B_q 每列恰好 3 个非零元, 行号固定且升序:
//   主模态列 3i+m: 法向行 m 与两个工程剪行 (m=0→{0,3,5}, 1→{1,3,4}, 2→{2,4,5})
//   体积模态列 9+l: 三个法向行 {0,1,2}
// 凝聚方程的投影只用到 Tᵀ·(·), 按该稀疏模式直接累加, 与稠密 6×13 乘积
// 逐项一致 (被省去的项恒为 0, 其余项的累加顺序不变)。
constexpr int kBqRow[13][3] = {
    {0, 3, 5}, {1, 3, 4}, {2, 4, 5},
    {0, 3, 5}, {1, 3, 4}, {2, 4, 5},
    {0, 3, 5}, {1, 3, 4}, {2, 4, 5},
    {0, 1, 2}, {0, 1, 2}, {0, 1, 2}, {0, 1, 2}};

// 紧凑 B_q: val[col][j] 是列 col 在行 kBqRow[col][j] 上的非零元。
void form_enhanced_compact(
    double xi, double eta, double zeta,
    const Matrix3d& t_inv,
    double j0_over_j,
    double (&val)[13][3]
) {
    const double par[3] = {xi, eta, zeta};
    for (int i = 0; i < 3; ++i) {
        // g_j = ξ_i·(t⁻¹)_ij·j(0)/j(ξ)
        const Eigen::Vector3d g = j0_over_j * par[i] * t_inv.row(i).transpose();
        const double g0 = g(0), g1 = g(1), g2 = g(2);
        double* c0 = val[3 * i + 0];
        c0[0] = g0; c0[1] = g1; c0[2] = g2;
        double* c1 = val[3 * i + 1];
        c1[0] = g1; c1[1] = g0; c1[2] = g2;
        double* c2 = val[3 * i + 2];
        c2[0] = g2; c2[1] = g1; c2[2] = g0;
    }
    const double theta[4] = {xi * eta, xi * zeta, eta * zeta, xi * eta * zeta};
    for (int l = 0; l < 4; ++l) {
        const double value = j0_over_j * theta[l];
        val[9 + l][0] = value;
        val[9 + l][1] = value;
        val[9 + l][2] = value;
    }
}

// -------------------------------------------------------------------
// 增强梯度张量的主模态部分 ΔF̃_p = Σ_i Σ_m Δq[3i+m]·(e_m ⊗ g_i)
//   g_i(j) = ξ_i·(t⁻¹)_ij·[j(0)/j(ξ)]
// 与 form_enhanced_matrices 同一来源 (主模态只有第 m 行非零)。t_inv 传入
// t_n⁻¹ 时得到增量起点构形上的增强梯度; 传入 t_n⁻¹·inv_mid 时得到中点
// 运动学使用的 C·Δq (见 c3d8i_lg_core)。
// -------------------------------------------------------------------
Matrix3d enhanced_primary_tensor(
    double xi, double eta, double zeta,
    const Matrix3d& t_inv,
    double j0_over_j,
    const Vec13& dq
) {
    Matrix3d dF = Matrix3d::Zero();
    const double par[3] = {xi, eta, zeta};
    for (int i = 0; i < 3; ++i) {
        const Eigen::Vector3d g = j0_over_j * par[i] * t_inv.row(i).transpose();
        for (int m = 0; m < 3; ++m) {
            dF.row(m) += dq(3 * i + m) * g.transpose();
        }
    }
    return dF;
}

// 增强梯度张量的体积模态部分 ΔF̃_v = vol·I, vol = Σ_l Δq[9+l]·[j(0)/j(ξ)]·ϑ_l
double enhanced_volumetric_scalar(
    double xi, double eta, double zeta,
    double j0_over_j,
    const Vec13& dq
) {
    const double theta[4] = {xi * eta, xi * zeta, eta * zeta, xi * eta * zeta};
    double vol = 0.0;
    for (int l = 0; l < 4; ++l) {
        vol += dq(9 + l) * j0_over_j * theta[l];
    }
    return vol;
}

// 完整增强梯度张量 ΔF̃ = ΔF̃_p + ΔF̃_v (累计总变形梯度 ΔF̄ 用)。
Matrix3d enhanced_gradient_tensor(
    double xi, double eta, double zeta,
    const Matrix3d& t_inv,
    double j0_over_j,
    const Vec13& dq
) {
    return enhanced_primary_tensor(xi, eta, zeta, t_inv, j0_over_j, dq)
         + enhanced_volumetric_scalar(xi, eta, zeta, j0_over_j, dq)
               * Matrix3d::Identity();
}

// 线弹性矩阵（Voigt [11,22,33,12,23,13]，工程剪；同 c3d8_lg / 小应变 D）
Mat6 c3d8i_dmat(double e, double nu) {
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

// HW 核心计算结果（解析切线复用；LE 仅 trial 输出需要，不在核心内计算）。
struct C3D8ILGCore {
    bool ok = false;
    element::ElementFailure evaluation_failure;
    std::array<Matrix3d, 8> sigma{};  // trial Cauchy 应力（逐 IP）
    std::array<Matrix3d, 8> sigma_rot{};  // 旋转后的收敛应力 dR σₙ dRᵀ（逐 IP）
    std::array<Matrix3d, 8> dFbar{}; // 增量变形梯度 ΔF̄ = ΔF + ΔF̃（逐 IP）
    double f_int[24] = {};            // 当前构形内力
    double evol = 0.0;                // 当前构形体积 Σ w·detJ_end
    Vec13 dq = Vec13::Zero();         // 凝聚得到的内部自由度增量（诊断用）
    // --- 解析空间切线所需的终点构形量 ---
    double det_end_ip[8] = {};        // 终点构形积分权重
    double g_end[8][8][3] = {};       // 终点构形节点梯度 g_end[ip][A][i]
    double j0_over_j[8] = {};         // 增强模式体积因子 j(0)/j(ξ)
    std::array<Matrix3d, 8> t_end{};  // 终点增强梯度矩阵 t_n⁻¹·F_p⁻¹
};

// 8 点 HW 中点增量 + 不相容模式凝聚 + 逐 IP Cauchy 应力更新 + 当前构形内力。
// 纯函数: 每次试算均从已提交状态 (u_n, sigma_n^ip) 出发, 全部几何量按
// 试算构形重算 (不做 rank-1 增量更新), 因此 FD 扰动与直接求值代数等价,
// 且内部自由度凝聚随扰动一致变化 -> FD 切线是凝聚残差的一致线性化。
C3D8ILGCore c3d8i_lg_core(const double* coords0,
                          const double* u_n,
                          const std::array<Matrix3d, 8>& s_n,
                          const double* u_trial,
                          double e, double nu) {
    C3D8ILGCore core;

    double x_n[24], x_mid[24], x_end[24];
    for (int i = 0; i < 24; ++i) {
        const double x_n_i = coords0[i] + u_n[i];
        x_n[i] = x_n_i;
        x_mid[i] = x_n_i + 0.5 * (u_trial[i] - u_n[i]);
        x_end[i] = coords0[i] + u_trial[i];
    }

    // --- 增量起点构形中心 Jacobian（不相容模式梯度用）---
    // Abaqus 理论: ΔF̃(ξ) = [j(0)/j(ξ)]|_t · Δg̃(ξ) · t_t⁻¹, 其中
    // t_t = ∂x_t/∂ξ|ξ=0 与 j(ξ)|_t 均取**增量起点**构形。
    Matrix3d t_n = Matrix3d::Zero();
    double det_t_n = 0.0;
    if (!center_jacobian(x_n, t_n, det_t_n)) {
        core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Geometry,
                element::Configuration::AcceptedStart, "C3D8I increment-start center Jacobian is invalid");
        return core;  // 增量起点构形中心 Jacobian 退化 -> cutback
    }
    const Matrix3d t_n_inv = t_n.inverse();

    // --- 起点/中点/终点构形逐 IP 梯度与 detJ（几何护栏）---
    // 起点构形只需 detJ（模式体积因子与凝聚权重），梯度用临时数组接收。
    double g_mid[8][8][3], g_end[8][8][3];
    double det_n_ip[8], det_end_ip[8];
    for (int ip = 0; ip < 8; ++ip) {
        double g_n_tmp[8][3];
        if (!config_gradients(x_n, kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                              g_n_tmp, det_n_ip[ip])) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Geometry,
                element::Configuration::AcceptedStart, "C3D8I accepted-start integration-point Jacobian is invalid");
            return core;  // 增量起点构形翻转或退化 -> cutback
        }
        double det_mid = 0.0;
        if (!config_gradients(x_mid, kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                              g_mid[ip], det_mid)) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Geometry,
                element::Configuration::TrialMidpoint, "C3D8I trial-midpoint integration-point Jacobian is invalid");
            return core;  // 中点构形翻转或退化 -> cutback
        }
        if (!config_gradients(x_end, kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                              g_end[ip], det_end_ip[ip])) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Geometry,
                element::Configuration::TrialEndpoint, "C3D8I trial-endpoint integration-point Jacobian is invalid");
            return core;  // 终点构形翻转或退化 -> cutback
        }
    }

    const Mat6 D = c3d8i_dmat(e, nu);

    // --- 逐 IP 协调增量变形梯度 ΔF 与增强模式体积因子 ---
    // 协调部分 ΔF = ∂x_{n+1}/∂x_n = I + G，G = ∂Δu/∂x_n 取增量起点构形梯度。
    // 中点梯度 H 与 G 的关系由 J_mid = (I + G/2)·J_n 精确给出
    // H = G·(I + G/2)^{-1}，故沿用中点梯度 H 的等价表达式为
    //   ΔF = I + G = (I + H/2)·(I - H/2)^{-1}
    // 纯转动下 H 反对称, 该式退化为 Cayley 正交旋转; 直接取 I + H 会在
    // 转动平面内引入长度放大, 把刚体转动累计成假应变。
    Matrix3d dF_compat[8];
    double j0_over_j[8];
    for (int ip = 0; ip < 8; ++ip) {
        Matrix3d h_inc = Matrix3d::Zero();
        for (int A = 0; A < 8; ++A) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    h_inc(a, b) +=
                        (u_trial[3 * A + a] - u_n[3 * A + a]) * g_mid[ip][A][b];
                }
            }
        }
        const Matrix3d h_half = 0.5 * h_inc;
        const Matrix3d amat = Matrix3d::Identity() - h_half;
        const double det_amat = amat.determinant();
        if (!std::isfinite(det_amat) || det_amat <= 0.0) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialMidpoint, "C3D8I enhanced-mode kinematics (I - H/2) is singular");
            return core;  // I - H/2 = (I + G/2)^{-1} 退化 -> cutback
        }
        dF_compat[ip] = (Matrix3d::Identity() + h_half) * amat.inverse();
        j0_over_j[ip] = det_t_n / det_n_ip[ip];
    }

    // --- 不动点凝聚: 13 个内部自由度的增量 ---
    // 不相容模式同时参与中点运动学与应力旋转 (Abaqus 理论: 增强应变加在
    // 增量变形梯度上, 中点梯度与旋转都作用在含增强梯度的总梯度上):
    //   ΔF̃_p = 主模态增强梯度, ΔF̃_v = 体积模态增强梯度,
    //   F_p   = ΔF + ΔF̃_p                 (含主模态的增量总梯度)
    //   L     = (F_p - I)·((I + F_p)/2)^{-1} + ΔF̃_v   (中点梯度)
    //   dR    = Cayley(skew(L)),  σ_rot = dR σ_n dRᵀ
    //   C     = B_q(t_n⁻¹·((I + F_p)/2)^{-1})          (中点构形增强应变矩阵)
    //   e     = L - C·Δq                              (协调应变增量)
    // 应力增量用中点矩阵 C, 而**内部自由度虚功的投影矩阵**按 Abaqus 理论取
    // 增量末端的增强主变形梯度逆:
    //   T     = B_q(t_n⁻¹·F_p^{-1})                   (体积模态列不变)
    //   Σ_ip detJ_n·Tᵀ·(σ_rot + C_mat:e) = 0
    // 两者用同一个矩阵会把中点构形的虚功投影到增量末端应力上, 使求出的
    // 内部模态增量有偏差 (bend 算例 S12/LE12 超差的主因)。
    // 注: 不动点实际满足的投影方程是 Σ_ip detJ_n·Tqᵀ·σ_trial = 0,
    // σ_trial = σ_rot + C_mat:L (单元内力所用的完整 trial 应力); 它与上面
    // 写成 e 的形式相差 Kqq·Δq, 下面的残量校核按 σ_trial 执行。
    // L、dR、C、T 都依赖 Δq, 故对 Δq 做不动点迭代 (每次重新组装并求解 13x13)。
    // 给定 Δq 组装不动点方程 Kqq·Δq_new = rhs 与凝聚平衡残量
    //   res_eq = Σ_ip detJ_n·Tqᵀ·σ_trial,  σ_trial = dR σ_n dRᵀ + C_mat:L
    // (σ_trial 与节点内力所用 Cauchy 应力同一表达式; 该式为迭代不动点满足的
    // 增强模式平衡方程)。res_scale 为各 IP 投影项绝对值之和的最大分量,
    // res_noise 为舍入噪声地板的参考量 Σ_ip w·|Tq|ᵀ·(|D| + |σ_rot|)。
    // 几何退化返回 false -> cutback。
    // 注意 Kqq = Σ w·Tqᵀ·C_mat·Cq 中 Tq (增量末端 F_p^{-1}) 与 Cq (中点
    // (I+F_p)/2 逆) 不同源, 含剪切增量时一般**非对称**, 分解必须用一般 LU。
    // need_residual=false 时只装配不动点方程 (Kqq, rhs): 残量、尺度与噪声
    // 参考量只在收敛后的最终校核用到, 迭代步内不需要。
    const auto assemble_condensation = [&](const Vec13& dq_in, Mat13& Kqq,
                                           Vec13& rhs, Vec13& res_eq,
                                           double& res_scale,
                                           double& res_noise,
                                           bool need_residual) -> bool {
        Kqq.setZero();
        rhs.setZero();
        res_eq.setZero();
        Vec13 noise = Vec13::Zero();
        double scale = 0.0;
        for (int ip = 0; ip < 8; ++ip) {
            const double j0j = j0_over_j[ip];
            const Matrix3d dFp = enhanced_primary_tensor(
                kGpXi[ip], kGpEta[ip], kGpZeta[ip], t_n_inv, j0j, dq_in);
            const Matrix3d dFv =
                enhanced_volumetric_scalar(kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                                           j0j, dq_in) * Matrix3d::Identity();
            const Matrix3d f_p = dF_compat[ip] + dFp;
            const Matrix3d mid = 0.5 * (Matrix3d::Identity() + f_p);
            const double det_mid = mid.determinant();
            if (!std::isfinite(det_mid) || det_mid <= 0.0) {
                return false;  // (I + F_p)/2 退化 -> cutback
            }
            const double det_fp = f_p.determinant();
            if (!std::isfinite(det_fp) || det_fp <= 0.0) {
                return false;  // 增量末端 F_p 退化 -> cutback
            }
            const Matrix3d inv_mid = mid.inverse();
            const Matrix3d t_eff = t_n_inv * inv_mid;
            const Matrix3d t_end = t_n_inv * f_p.inverse();

            double cq[13][3], tq[13][3];
            form_enhanced_compact(kGpXi[ip], kGpEta[ip], kGpZeta[ip], t_eff,
                                  j0j, cq);
            form_enhanced_compact(kGpXi[ip], kGpEta[ip], kGpZeta[ip], t_end,
                                  j0j, tq);
            const Matrix3d c_dq = enhanced_primary_tensor(
                                      kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                                      t_eff, j0j, dq_in) + dFv;
            const Matrix3d l_inc = (f_p - Matrix3d::Identity()) * inv_mid + dFv;
            const Matrix3d e_inc = l_inc - c_dq;

            // Cayley 旋转（公共算子）: dR = (I - W/2)^-1 (I + W/2), W = skew(L)
            const Matrix3d dr = ld::cayley_rotation(l_inc);
            const Matrix3d sig_rot =
                dr * s_n[static_cast<size_t>(ip)] * dr.transpose();

            const double w = det_n_ip[ip];
            const Vec6 sig_rot_v = ld::stress_to_voigt(sig_rot);
            const Vec6 sig0 = sig_rot_v + D * ld::symmetric_strain_increment(e_inc);

            // Kqq += w·Tqᵀ·D·Cq、rhs -= w·Tqᵀ·sig0: B_q 每列只有 3 个非零元,
            // 按 kBqRow 的行号直接累加, 与稠密 6×13 乘积逐项相同。
            double dc[6][13];
            for (int q = 0; q < 13; ++q) {
                const int r0 = kBqRow[q][0], r1 = kBqRow[q][1], r2 = kBqRow[q][2];
                const double c0 = cq[q][0], c1 = cq[q][1], c2 = cq[q][2];
                for (int r = 0; r < 6; ++r) {
                    dc[r][q] = D(r, r0) * c0 + D(r, r1) * c1 + D(r, r2) * c2;
                }
            }
            for (int p = 0; p < 13; ++p) {
                const int p0 = kBqRow[p][0], p1 = kBqRow[p][1], p2 = kBqRow[p][2];
                const double t0 = tq[p][0], t1 = tq[p][1], t2 = tq[p][2];
                rhs(p) -= w * (t0 * sig0(p0) + t1 * sig0(p1) + t2 * sig0(p2));
                for (int q = 0; q < 13; ++q) {
                    Kqq(p, q) += w * (t0 * dc[p0][q] + t1 * dc[p1][q]
                                      + t2 * dc[p2][q]);
                }
            }

            if (!need_residual) continue;

            // 凝聚平衡残量、各项绝对值量级（相对判据尺度）与舍入噪声参考量
            const Vec6 sig_trial = sig_rot_v + D * ld::symmetric_strain_increment(l_inc);
            const Vec6 mag = D.cwiseAbs() * Vec6::Ones() + sig_rot_v.cwiseAbs();
            for (int p = 0; p < 13; ++p) {
                const int p0 = kBqRow[p][0], p1 = kBqRow[p][1], p2 = kBqRow[p][2];
                const double t0 = tq[p][0], t1 = tq[p][1], t2 = tq[p][2];
                res_eq(p) += w * (t0 * sig_trial(p0) + t1 * sig_trial(p1)
                                  + t2 * sig_trial(p2));
                noise(p) += w * (std::abs(t0) * mag(p0) + std::abs(t1) * mag(p1)
                                 + std::abs(t2) * mag(p2));
                scale = std::max(
                    scale,
                    w * (std::abs(t0) * std::abs(sig_trial(p0))
                         + std::abs(t1) * std::abs(sig_trial(p1))
                         + std::abs(t2) * std::abs(sig_trial(p2))));
            }
        }
        if (need_residual) {
            res_scale = scale;
            res_noise = noise.maxCoeff();
        }
        return true;
    };

    Vec13 dq = Vec13::Zero();
    bool converged = false;
    for (int iter = 0; iter < kMaxCondenseIter; ++iter) {
        Mat13 Kqq = Mat13::Zero();
        Vec13 rhs = Vec13::Zero();
        Vec13 res_eq = Vec13::Zero();
        double res_scale = 0.0;
        double res_noise = 0.0;
        if (!assemble_condensation(dq, Kqq, rhs, res_eq, res_scale,
                                   res_noise, /*need_residual=*/false)) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, "C3D8I enhanced-mode kinematics is degenerate");
            return core;  // 增强模式运动学退化 -> cutback
        }

        // Kqq 一般非对称, 用一般 LU 分解; 对称分解 (LDLT) 只读一个三角, 会
        // 静默求解另一个方程组, 使不动点收敛到并非平衡解的 Δq。
        const Eigen::FullPivLU<Mat13> lu(Kqq);
        if (!lu.isInvertible()) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Condensation,
                element::Configuration::TrialEndpoint, "C3D8I incompatible-mode condensation stiffness is singular");
            return core;  // 不相容模式刚度奇异 -> cutback
        }
        const Vec13 dq_new = lu.solve(rhs);
        if (!dq_new.allFinite()) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Condensation,
                element::Configuration::TrialEndpoint, "C3D8I incompatible-mode condensation produced non-finite increment");
            return core;
        }
        const double change = (dq_new - dq).cwiseAbs().maxCoeff();
        dq = dq_new;
        const double scale = std::max(1.0, dq.cwiseAbs().maxCoeff());
        if (change <= kCondenseTol * scale) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Condensation,
                element::Configuration::TrialEndpoint, "C3D8I incompatible-mode condensation did not converge");
        return core;  // 内部自由度凝聚未收敛 -> cutback
    }

    // 凝聚平衡残量校核: 收敛后的 Δq 必须满足 Σ_ip detJ_n·Tqᵀ·σ_trial = 0。
    // 不动点变化量判据只保证迭代映射自洽, 不保证该平衡方程成立, 故在最终 Δq
    // 处重新装配并校核; 超限按 cutback 处理, 不产出不一致的残量/切线。
    {
        Mat13 Kqq = Mat13::Zero();
        Vec13 rhs = Vec13::Zero();
        Vec13 res_eq = Vec13::Zero();
        double res_scale = 0.0;
        double res_noise = 0.0;
        if (!assemble_condensation(dq, Kqq, rhs, res_eq, res_scale,
                                   res_noise, /*need_residual=*/true)) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, "C3D8I enhanced-mode kinematics is degenerate");
            return core;
        }
        const double res_allow =
            kCondenseResTol * res_scale
            + kCondenseResNoise * std::numeric_limits<double>::epsilon()
                  * res_noise;
        if (!(res_eq.cwiseAbs().maxCoeff() <= res_allow)) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Condensation,
                element::Configuration::TrialEndpoint, "C3D8I incompatible-mode condensation residual exceeds tolerance");
            return core;  // 凝聚平衡残量未满足 -> cutback
        }
    }
    core.dq = dq;

    // --- 解析空间切线所需的终点构形量（与内力同一组梯度与权重）---
    for (int ip = 0; ip < 8; ++ip) {
        core.det_end_ip[ip] = det_end_ip[ip];
        core.j0_over_j[ip] = j0_over_j[ip];
        for (int A = 0; A < 8; ++A) {
            for (int i = 0; i < 3; ++i) {
                core.g_end[ip][A][i] = g_end[ip][A][i];
            }
        }
    }

    // --- 逐 IP Cauchy 应力 + 增量变形梯度 + 当前构形内力 ---
    // 用收敛后的 Δq 重算 L 与 dR (上面循环内的量对应上一轮 Δq)。
    std::fill(core.sigma.begin(), core.sigma.end(), Matrix3d::Zero());
    std::fill(core.sigma_rot.begin(), core.sigma_rot.end(), Matrix3d::Zero());
    std::fill(core.dFbar.begin(), core.dFbar.end(), Matrix3d::Identity());
    for (int ip = 0; ip < 8; ++ip) {
        const double j0j = j0_over_j[ip];
        const Matrix3d dFp = enhanced_primary_tensor(
            kGpXi[ip], kGpEta[ip], kGpZeta[ip], t_n_inv, j0j, dq);
        const Matrix3d dFv =
            enhanced_volumetric_scalar(kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                                       j0j, dq) * Matrix3d::Identity();
        const Matrix3d f_p = dF_compat[ip] + dFp;
        const Matrix3d mid = 0.5 * (Matrix3d::Identity() + f_p);
        const double det_mid = mid.determinant();
        if (!std::isfinite(det_mid) || det_mid <= 0.0) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, "C3D8I enhanced-mode midpoint tensor is degenerate");
            return core;
        }
        const double det_fp = f_p.determinant();
        if (!std::isfinite(det_fp) || det_fp <= 0.0) {
            core.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, "C3D8I enhanced-mode endpoint tensor F_p is degenerate");
            return core;  // 增量末端 F_p 退化 -> cutback
        }
        const Matrix3d inv_mid = mid.inverse();
        const Matrix3d l_inc = (f_p - Matrix3d::Identity()) * inv_mid + dFv;
        // 终点增强梯度矩阵（与凝聚投影矩阵 T 同源；解析切线的增强主模态
        // 梯度取终点增强梯度）。
        core.t_end[static_cast<size_t>(ip)] = t_n_inv * f_p.inverse();

        // σ = dR σ_n dRᵀ + C_mat:sym(L)（公共算子；L 含增强模式贡献）
        const ld::HughesWingetUpdate update = ld::update_stress(
            ld::cayley_rotation(l_inc), ld::symmetric_strain_increment(l_inc),
            s_n[static_cast<size_t>(ip)], D);
        const Matrix3d& sig = update.trial_stress;
        core.sigma[static_cast<size_t>(ip)] = sig;
        // 旋转后的收敛应力（不含弹性增量），供几何切线按来源选用
        core.sigma_rot[static_cast<size_t>(ip)] = update.rotated_stress;

        // 增量变形梯度 ΔF̄ = ΔF + ΔF̃（增强梯度取增量起点构形 Jacobian，
        // 与 Abaqus 理论一致；累计 F̄ 逐增量累乘）。
        core.dFbar[static_cast<size_t>(ip)] = dF_compat[ip] + dFp + dFv;

        // f_Aa = Σ_ip detJ_end · σ_aj · ∂N_A/∂x_j|_end
        // （公共内力 f_A = w·(s·g_A + p·v_A)，外部自由度 g_A = v_A）
        const double w = det_end_ip[ip];
        core.evol += w;
        for (int A = 0; A < 8; ++A) {
            const Eigen::Map<const Eigen::Vector3d> g(g_end[ip][A]);
            const Eigen::Vector3d f = ld::internal_force(sig, g, g, w);
            for (int a = 0; a < 3; ++a) {
                core.f_int[3 * A + a] += f(a);
            }
        }
    }

    core.ok = true;
    return core;
}

// -------------------------------------------------------------------
// 37 自由度解析空间切线 + 13 个内部自由度的 Schur 凝聚。
//
// 自由度布局: u(0..23) | 增强主模态 q_p(24..32) | 增强体积模态 q_v(33..36)。
// 假设 (首版, 待 Abaqus 对照验证):
//   A. 全部块统一采用终点构形积分权重 det_end_ip（对称空间切线）;
//   B. 8 个节点梯度与 3 个增强主模态梯度 (取终点增强梯度 t_n⁻¹·F_p⁻¹) 共用
//      公共材料切线与公共几何切线，共 11 组向量模式;
//   C. 增强体积模态只贡献材料刚度 (几何块取零)。
// 凝聚用的 K_qq 是本函数重新组装的 13×13 块 (Kqq_tangent), 与内部模态不动点
// 迭代的 Kqq (中点 C、末端 T、起点权重) 无关, 不复用。
// 几何项的应力由 GeometryStressSource 在**凝聚之前**选取, 因此 Kᵤᵤ、Kᵤq、Kqq
// 的几何块都使用同一个选中的应力; 压力项与偏应力项同时使用该应力。
// -------------------------------------------------------------------
bool c3d8i_lg_analytic_tangent(const C3D8ILGCore& core, double e, double nu,
                               GeometryStressSource geometry_stress,
                               Mat24& ke) {
    const Mat6 D = c3d8i_dmat(e, nu);
    Mat37 k = Mat37::Zero();
    for (int ip = 0; ip < 8; ++ip) {
        const double w = core.det_end_ip[ip];
        const double j0j = core.j0_over_j[ip];
        const Matrix3d& t_end = core.t_end[static_cast<size_t>(ip)];

        // 11 组向量模式的空间梯度: 8 个节点 + 3 个增强主模态
        Eigen::Vector3d grad[11];
        for (int A = 0; A < 8; ++A) {
            grad[A] = Eigen::Vector3d(core.g_end[ip][A][0],
                                      core.g_end[ip][A][1],
                                      core.g_end[ip][A][2]);
        }
        const double par[3] = {kGpXi[ip], kGpEta[ip], kGpZeta[ip]};
        for (int i = 0; i < 3; ++i) {
            grad[8 + i] = j0j * par[i] * t_end.row(i).transpose();
        }

        // B_all = [B_u | B_p | B_v] (6×37)：外部自由度 g = v；增强列取与内部
        // 平衡投影矩阵 T 同源的紧凑形式 (终点增强梯度)。
        Mat6x37 b = Mat6x37::Zero();
        for (int A = 0; A < 8; ++A) {
            b.block<6, 3>(0, 3 * A) = ld::bbar_columns(grad[A], grad[A]);
        }
        double val[13][3];
        form_enhanced_compact(kGpXi[ip], kGpEta[ip], kGpZeta[ip], t_end, j0j,
                              val);
        for (int col = 0; col < 13; ++col) {
            for (int j = 0; j < 3; ++j) {
                b(kBqRow[col][j], 24 + col) = val[col][j];
            }
        }
        ld::accumulate_material_tangent(b, D, w, k);

        // 几何块: 仅向量模式 (普通-普通 / 普通-增强 / 增强-增强)，全积分单元
        // L_AB = −g_B·g_Aᵀ；增强体积模态按假设 C 不贡献几何刚度。
        // 应力按 geometry_stress 选取, 压力项与偏应力项共用选中的应力。
        const Matrix3d& sigma = ld::select_geometry_stress(
            geometry_stress, core.sigma[static_cast<size_t>(ip)],
            core.sigma_rot[static_cast<size_t>(ip)]);
        const double pressure =
            (sigma(0, 0) + sigma(1, 1) + sigma(2, 2)) / 3.0;
        const Matrix3d deviatoric = sigma - pressure * Matrix3d::Identity();
        for (int A = 0; A < 11; ++A) {
            const int ia = (A < 8) ? 3 * A : 24 + 3 * (A - 8);
            for (int B = 0; B < 11; ++B) {
                const int ib = (B < 8) ? 3 * B : 24 + 3 * (B - 8);
                k.block<3, 3>(ia, ib) +=
                    ld::geometric_tangent_block(grad[A], grad[B], deviatoric, w)
                    + ld::pressure_tangent_block(
                          w * pressure,
                          ld::local_volume_log_hessian(grad[A], grad[B]));
            }
        }
    }
    if (!k.allFinite()) {
        return false;
    }

    // Schur 凝聚: K_eff = K_uu − K_uq·K_qq⁻¹·K_qu
    const Mat24 kuu = k.topLeftCorner<24, 24>();
    const Mat24x13 kuq = k.topRightCorner<24, 13>();
    const Mat13 kqq = k.bottomRightCorner<13, 13>();
    const Mat13x24 kqu = k.bottomLeftCorner<13, 24>();
    const Eigen::FullPivLU<Mat13> lu(kqq);
    if (!lu.isInvertible()) {
        return false;  // 切线凝聚矩阵奇异 -> cutback
    }
    const Mat13x24 kqq_inv_kqu = lu.solve(kqu);
    if (!kqq_inv_kqu.allFinite()) {
        return false;
    }
    ke = kuu - kuq * kqq_inv_kqu;
    return ke.allFinite();
}

// 空间对数应变 LE = 0.5 Q diag(ln λ_i) Q^T（b = FF^T 谱分解），
// 剪分量输出工程剪（约定同 c3d8_lg / tet4_lg）。
void spatial_log_strain(const Matrix3d& F, double (&le6)[6]) {
    for (int c = 0; c < 6; ++c) le6[c] = 0.0;
    Eigen::SelfAdjointEigenSolver<Matrix3d> es(F * F.transpose());
    if (es.info() != Eigen::Success) {
        return;  // 谱分解失败：输出零（同 c3d8_lg 兜底）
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

C3D8ILGElementResult compute_c3d8i_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8ILGState& state_n,
    double E, double nu,
    bool need_tangent,
    GeometryStressSource geometry_stress)
{
    C3D8ILGElementResult result;

    // --- 0) 统一几何采样: reference / accepted start / trial midpoint / endpoint ---
    double x_n[24], x_mid[24], x_end[24];
    for (int i = 0; i < 24; ++i) {
        const double x_n_i = coords0[i] + u_n[i];
        x_n[i] = x_n_i;
        x_mid[i] = x_n_i + 0.5 * (u_trial[i] - u_n[i]);
        x_end[i] = coords0[i] + u_trial[i];
    }
    if (!element::check_geometry_configuration(element::hex8::geometry_spec(), coords0,
        element::Configuration::Reference,
        &result.evaluation_failure) ||
        !element::check_geometry_configuration(element::hex8::geometry_spec(), x_n,
        element::Configuration::AcceptedStart,
        &result.evaluation_failure) ||
        !element::check_geometry_configuration(element::hex8::geometry_spec(), x_mid,
        element::Configuration::TrialMidpoint,
        &result.evaluation_failure) ||
        !element::check_geometry_configuration(element::hex8::geometry_spec(), x_end,
        element::Configuration::TrialEndpoint,
        &result.evaluation_failure)) {
        return result;
    }

    // --- 1) 初始构形几何校验 ---
    // 准则同小应变 C3D8I 核：任一 IP detJ0 非有限/非正或相对奇异
    // -> eval_ok=false（cutback 至步长下限后显式失败，报告单元号）。
    for (int ip = 0; ip < 8; ++ip) {
        double det0 = 0.0;
        double g[8][3];
        if (!config_gradients(coords0, kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                              g, det0)) {
            result.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Geometry,
                element::Configuration::Reference, "C3D8I reference integration-point Jacobian is invalid");
            return result;  // 退化/无效初始单元
        }
    }

    // --- 2) 已提交逐 IP Cauchy 应力与累计总变形梯度（首增量取零/单位）---
    std::array<Matrix3d, 8> s_n;
    std::array<Matrix3d, 8> fbar_n;
    s_n.fill(Matrix3d::Zero());
    fbar_n.fill(Matrix3d::Identity());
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
            Matrix3d& f = fbar_n[static_cast<size_t>(ip)];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    f(r, c) = state_n.fbar[ip][3 * r + c];
                }
            }
        }
    }

    // --- 3) 8 点 HW 中点增量 + 凝聚 + 当前构形内力 ---
    const C3D8ILGCore core =
        c3d8i_lg_core(coords0, u_n, s_n, u_trial, E, nu);
    if (!core.ok) {
        result.evaluation_failure = core.evaluation_failure;
        return result;  // 中点/终点构形翻转或凝聚失败 -> cutback
    }
    for (int i = 0; i < 24; ++i) {
        result.f_int[i] = core.f_int[i];
    }

    // --- 4) 切线: 37 自由度解析空间切线 + 13 个内部自由度的 Schur 凝聚 ---
    // 外部装配仍只接收 24×24 矩阵（见 c3d8i_lg_analytic_tangent 的假设说明）。
    if (need_tangent) {
        Mat24 ke = Mat24::Zero();
        if (!c3d8i_lg_analytic_tangent(core, E, nu, geometry_stress, ke)) {
            result.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Condensation,
                element::Configuration::TrialEndpoint, "C3D8I analytic tangent condensation failed");
            return result;  // 切线退化/奇异 -> cutback, 不产出不一致切线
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

    // --- 5) trial 状态: 逐 IP 当前构形 Cauchy 应力、累计总变形梯度、
    //        对数应变、体积 ---
    for (int ip = 0; ip < 8; ++ip) {
        const Matrix3d& sig = core.sigma[static_cast<size_t>(ip)];
        result.trial.stress[ip][0] = sig(0, 0);
        result.trial.stress[ip][1] = sig(1, 1);
        result.trial.stress[ip][2] = sig(2, 2);
        result.trial.stress[ip][3] = sig(0, 1);
        result.trial.stress[ip][4] = sig(1, 2);
        result.trial.stress[ip][5] = sig(0, 2);

        // 累计总变形梯度 F̄(n+1) = ΔF̄(n+1)·F̄(n)，含不相容模式贡献。
        const Matrix3d fbar =
            core.dFbar[static_cast<size_t>(ip)] * fbar_n[static_cast<size_t>(ip)];
        const double det_fbar = fbar.determinant();
        if (!std::isfinite(det_fbar) || det_fbar <= 0.0) {
            result.evaluation_failure = element::make_formula_failure(element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, "C3D8I accumulated enhanced deformation gradient is degenerate or inverted");
            return result;  // 累计变形梯度翻转或退化 -> cutback
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                result.trial.fbar[ip][3 * r + c] = fbar(r, c);
            }
        }

        // 空间对数应变由累计 F̄ 得到（0.5 log(F̄F̄ᵀ)），因此包含不相容模式
        // 抵消掉的局部体积变化。
        spatial_log_strain(fbar, result.trial.le_strain[ip]);
    }
    result.trial.evol = core.evol;
    result.trial.initialized = true;

    result.eval_ok = true;
    return result;
}

}  // namespace c3d8i_lg
