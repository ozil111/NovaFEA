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
using Mat24 = Eigen::Matrix<double, 24, 24>;
using Mat13 = Eigen::Matrix<double, 13, 13>;
using Vec13 = Eigen::Matrix<double, 13, 1>;
// 解析切线的 37 自由度布局: u(24) | 增强主模态 q_p(9) | 增强体积模态 q_v(4)
using Mat37 = Eigen::Matrix<double, 37, 37, Eigen::RowMajor>;
using Mat24x13 = Eigen::Matrix<double, 24, 13>;
using Mat13x24 = Eigen::Matrix<double, 13, 24>;
namespace ld = element::large_deformation;

using namespace element::hex8;

// Cayley 旋转 dR = (I - W/2)^-1 (I + W/2), W = skew(h), 用闭式展开
// R = I + (W + 0.5 W²)/(1 + |w|²/4) 计算 (与 element::large_deformation::
// cayley_rotation 代数等价, 省去两次矩阵求逆乘积)。
inline Matrix3d cayley_rotation_inline(const Matrix3d& h) {
    const double w01 = 0.5 * (h(0, 1) - h(1, 0));
    const double w02 = 0.5 * (h(0, 2) - h(2, 0));
    const double w12 = 0.5 * (h(1, 2) - h(2, 1));
    const double inv = 1.0 / (1.0 + 0.25 * (w01 * w01 + w02 * w02
                                            + w12 * w12));
    Matrix3d r;
    r(0, 0) = 1.0 - 0.5 * inv * (w01 * w01 + w02 * w02);
    r(0, 1) = inv * (w01 - 0.5 * w02 * w12);
    r(0, 2) = inv * (w02 + 0.5 * w01 * w12);
    r(1, 0) = inv * (-w01 - 0.5 * w02 * w12);
    r(1, 1) = 1.0 - 0.5 * inv * (w01 * w01 + w12 * w12);
    r(1, 2) = inv * (w12 - 0.5 * w01 * w02);
    r(2, 0) = inv * (-w02 + 0.5 * w01 * w12);
    r(2, 1) = inv * (-w12 - 0.5 * w01 * w02);
    r(2, 2) = 1.0 - 0.5 * inv * (w02 * w02 + w12 * w12);
    return r;
}

// 3×3 矩阵显式逆 (使用已知正 det); 避免重复行列式计算。
inline void invert3x3_known_det(const Matrix3d& a, double det, Matrix3d& inv) {
    const double inv_det = 1.0 / det;
    const double c00 = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
    const double c01 = a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2);
    const double c02 = a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0);
    const double c10 = a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2);
    const double c11 = a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0);
    const double c12 = a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1);
    const double c20 = a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1);
    const double c21 = a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2);
    const double c22 = a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0);
    inv(0, 0) = c00 * inv_det;
    inv(0, 1) = c10 * inv_det;
    inv(0, 2) = c20 * inv_det;
    inv(1, 0) = c01 * inv_det;
    inv(1, 1) = c11 * inv_det;
    inv(1, 2) = c21 * inv_det;
    inv(2, 0) = c02 * inv_det;
    inv(2, 1) = c12 * inv_det;
    inv(2, 2) = c22 * inv_det;
}

// 3×3 矩阵显式逆与行列式 (一次余子式展开同时得到 det 与 adjugate/det),
// 要求 det 有限且为正; 不满足时返回 false 且不写 inv。
inline bool invert3x3_positive(const Matrix3d& a, Matrix3d& inv, double& det) {
    const double c00 = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
    const double c01 = a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2);
    const double c02 = a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0);
    det = a(0, 0) * c00 + a(0, 1) * c01 + a(0, 2) * c02;
    if (!std::isfinite(det) || det <= 0.0) {
        return false;
    }
    const double c10 = a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2);
    const double c11 = a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0);
    const double c12 = a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1);
    const double c20 = a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1);
    const double c21 = a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2);
    const double c22 = a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0);
    const double inv_det = 1.0 / det;
    inv(0, 0) = c00 * inv_det;
    inv(0, 1) = c10 * inv_det;
    inv(0, 2) = c20 * inv_det;
    inv(1, 0) = c01 * inv_det;
    inv(1, 1) = c11 * inv_det;
    inv(1, 2) = c21 * inv_det;
    inv(2, 0) = c02 * inv_det;
    inv(2, 1) = c12 * inv_det;
    inv(2, 2) = c22 * inv_det;
    return true;
}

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
// 任一构形 x (node-major 24 double) 的几何采样。
// 17 个采样点 (中心 + 8 高斯点 + 8 角点) 的形函数导数预计算一次, 顺序与
// element::hex8::geometry_spec() 一致; 一次遍历同时完成几何检查并缓存
// 高斯点梯度/detJ 与中心 Jacobian (不相容模式梯度用), 避免重复计算。
// 归一化、判据与公共 check_element 相同; 检查失败时回退到公共
// check_geometry_configuration, 保留原有失败诊断语义。
// -------------------------------------------------------------------
struct HexShapeDerivs {
    double dNdxi[17][8];
    double dNdeta[17][8];
    double dNdzeta[17][8];
};

const HexShapeDerivs& hex_shape_derivs() {
    static const HexShapeDerivs table = [] {
        const auto& spec = element::hex8::geometry_spec();
        HexShapeDerivs t{};
        for (int s = 0; s < spec.sample_count && s < 17; ++s) {
            const element::geometry_check::SamplePoint& sample = spec.samples[s];
            spec.shape_derivatives(sample.xi, sample.eta, sample.zeta,
                                   t.dNdxi[s], t.dNdeta[s], t.dNdzeta[s]);
        }
        return t;
    }();
    return table;
}

struct ConfigGeometry {
    double grad[8][8][3] = {};   // [ip][node][physical component]
    double det_ip[8] = {};       // raw detJ at each Gauss point
    Matrix3d center = Matrix3d::Zero();
    double det_center = 0.0;
};

bool check_hex_configuration(const double* x,
                             element::Configuration configuration,
                             bool need_grads,
                             bool need_center,
                             ConfigGeometry& out,
                             element::ElementFailure* failure) {
    const auto& spec = element::hex8::geometry_spec();
    const auto fallback = [&]() {
        return element::check_geometry_configuration(spec, x, configuration,
                                                      failure);
    };

    const double ox = x[0], oy = x[1], oz = x[2];
    if (!std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz)) {
        return fallback();
    }
    double centered[8][3];
    double scale = 0.0;
    for (int A = 0; A < 8; ++A) {
        const double px = x[3 * A + 0];
        const double py = x[3 * A + 1];
        const double pz = x[3 * A + 2];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
            return fallback();
        }
        const double dx = px - ox;
        const double dy = py - oy;
        const double dz = pz - oz;
        if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz)) {
            return fallback();
        }
        centered[A][0] = dx;
        centered[A][1] = dy;
        centered[A][2] = dz;
        const double norm = std::sqrt(dx * dx + dy * dy + dz * dz);
        scale = std::max(scale, norm);
    }
    if (!std::isfinite(scale) || !(scale > 0.0)) {
        return fallback();
    }
    const double inv_scale = 1.0 / scale;
    for (int A = 0; A < 8; ++A) {
        centered[A][0] *= inv_scale;
        centered[A][1] *= inv_scale;
        centered[A][2] *= inv_scale;
    }
    const double scale3 = scale * scale * scale;
    const HexShapeDerivs& table = hex_shape_derivs();
    for (int s = 0; s < 17; ++s) {
        const double* dNdxi = table.dNdxi[s];
        const double* dNdeta = table.dNdeta[s];
        const double* dNdzeta = table.dNdzeta[s];
        Matrix3d J = Matrix3d::Zero();
        for (int A = 0; A < 8; ++A) {
            const double px = centered[A][0];
            const double py = centered[A][1];
            const double pz = centered[A][2];
            J(0, 0) += px * dNdxi[A];
            J(0, 1) += px * dNdeta[A];
            J(0, 2) += px * dNdzeta[A];
            J(1, 0) += py * dNdxi[A];
            J(1, 1) += py * dNdeta[A];
            J(1, 2) += py * dNdzeta[A];
            J(2, 0) += pz * dNdxi[A];
            J(2, 1) += pz * dNdeta[A];
            J(2, 2) += pz * dNdzeta[A];
        }
        const auto pc = element::geometry_check::check_jacobian(J);
        if (!pc.ok) {
            return fallback();
        }
        if (s == 0) {
            if (need_center) {
                out.center = J * scale;
                out.det_center = pc.det * scale3;
            }
        } else if (s <= 8) {
            const int ip = s - 1;
            out.det_ip[ip] = pc.det * scale3;
            if (need_grads) {
                Matrix3d Jinv;
                invert3x3_known_det(J, pc.det, Jinv);
                for (int A = 0; A < 8; ++A) {
                    for (int i = 0; i < 3; ++i) {
                        out.grad[ip][A][i] =
                            inv_scale * (dNdxi[A] * Jinv(0, i)
                                       + dNdeta[A] * Jinv(1, i)
                                       + dNdzeta[A] * Jinv(2, i));
                    }
                }
            }
        }
    }
    return true;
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
struct C3D8ICoreGeometry {
    double g_mid[8][8][3];   // 中点构形逐 IP 节点梯度
    double g_end[8][8][3];   // 终点构形逐 IP 节点梯度
    double det_n_ip[8];      // 起点构形逐 IP detJ (凝聚权重)
    double det_end_ip[8];    // 终点构形逐 IP detJ (内力/切线权重)
    Matrix3d t_n;            // 起点构形中心 Jacobian
    double det_t_n = 0.0;
};

C3D8ILGCore c3d8i_lg_core(const C3D8ICoreGeometry& geom,
                          const double* u_n,
                          const std::array<Matrix3d, 8>& s_n,
                          const double* u_trial,
                          double e, double nu) {
    C3D8ILGCore core;

    // --- 增量起点构形中心 Jacobian（不相容模式梯度用）---
    // Abaqus 理论: ΔF̃(ξ) = [j(0)/j(ξ)]|_t · Δg̃(ξ) · t_t⁻¹, 其中
    // t_t = ∂x_t/∂ξ|ξ=0 与 j(ξ)|_t 均取**增量起点**构形。
    // 几何检查与梯度/行列式已在 compute_c3d8i_lg_element 中统一完成。
    const Matrix3d& t_n = geom.t_n;
    const double det_t_n = geom.det_t_n;
    Matrix3d t_n_inv;
    invert3x3_known_det(t_n, det_t_n, t_n_inv);

    double g_mid[8][8][3], g_end[8][8][3];
    double det_n_ip[8], det_end_ip[8];
    for (int ip = 0; ip < 8; ++ip) {
        det_n_ip[ip] = geom.det_n_ip[ip];
        det_end_ip[ip] = geom.det_end_ip[ip];
        for (int A = 0; A < 8; ++A) {
            for (int i = 0; i < 3; ++i) {
                g_mid[ip][A][i] = geom.g_mid[ip][A][i];
                g_end[ip][A][i] = geom.g_end[ip][A][i];
            }
        }
    }

    const double c1 = e / (1.0 + nu) / (1.0 - 2.0 * nu);
    const double lambda = c1 * nu;
    const double mu = e / (2.0 * (1.0 + nu));
    const double bulk_normal = 3.0 * lambda + 2.0 * mu;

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
    // 起点构形增强基: 主模态基梯度 base_g[ip][i] = j0j·ξ_i·t_n⁻¹(i,:),
    // 体积模态基函数 base_theta[ip][l] = j0j·ϑ_l; 迭代内仅与 Δq 线性组合。
    double base_g[8][3][3];
    double base_theta[8][4];
    for (int ip = 0; ip < 8; ++ip) {
        const double j0j = j0_over_j[ip];
        const double par[3] = {kGpXi[ip], kGpEta[ip], kGpZeta[ip]};
        for (int i = 0; i < 3; ++i) {
            const double scale = j0j * par[i];
            for (int j = 0; j < 3; ++j) {
                base_g[ip][i][j] = scale * t_n_inv(i, j);
            }
        }
        const double theta[4] = {kGpXi[ip] * kGpEta[ip],
                                 kGpXi[ip] * kGpZeta[ip],
                                 kGpEta[ip] * kGpZeta[ip],
                                 kGpXi[ip] * kGpEta[ip] * kGpZeta[ip]};
        for (int l = 0; l < 4; ++l) {
            base_theta[ip][l] = j0j * theta[l];
        }
    }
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
            Matrix3d dFp = Matrix3d::Zero();
            for (int i = 0; i < 3; ++i) {
                for (int m = 0; m < 3; ++m) {
                    const double q = dq_in(3 * i + m);
                    dFp(m, 0) += q * base_g[ip][i][0];
                    dFp(m, 1) += q * base_g[ip][i][1];
                    dFp(m, 2) += q * base_g[ip][i][2];
                }
            }
            double dFv_scalar = 0.0;
            for (int l = 0; l < 4; ++l) {
                dFv_scalar += dq_in(9 + l) * base_theta[ip][l];
            }
            const Matrix3d f_p = dF_compat[ip] + dFp;
            const Matrix3d mid = 0.5 * (Matrix3d::Identity() + f_p);
            Matrix3d inv_mid, f_p_inv;
            double det_mid = 0.0;
            double det_fp = 0.0;
            if (!invert3x3_positive(mid, inv_mid, det_mid)) {
                return false;  // (I + F_p)/2 退化 -> cutback
            }
            if (!invert3x3_positive(f_p, f_p_inv, det_fp)) {
                return false;  // 增量末端 F_p 退化 -> cutback
            }
            double geff[3][3], gend[3][3];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    double ve = 0.0;
                    double vg = 0.0;
                    for (int k = 0; k < 3; ++k) {
                        ve += base_g[ip][i][k] * inv_mid(k, j);
                        vg += base_g[ip][i][k] * f_p_inv(k, j);
                    }
                    geff[i][j] = ve;
                    gend[i][j] = vg;
                }
            }
            double tq[13][3];
            for (int i = 0; i < 3; ++i) {
                const double* gt = gend[i];
                double* t0 = tq[3 * i + 0];
                t0[0] = gt[0]; t0[1] = gt[1]; t0[2] = gt[2];
                double* t1 = tq[3 * i + 1];
                t1[0] = gt[1]; t1[1] = gt[0]; t1[2] = gt[2];
                double* t2 = tq[3 * i + 2];
                t2[0] = gt[2]; t2[1] = gt[1]; t2[2] = gt[0];
            }
            for (int l = 0; l < 4; ++l) {
                const double value = base_theta[ip][l];
                for (int j = 0; j < 3; ++j) {
                    tq[9 + l][j] = value;
                }
            }
            Matrix3d c_dq = Matrix3d::Zero();
            for (int i = 0; i < 3; ++i) {
                for (int m = 0; m < 3; ++m) {
                    const double q = dq_in(3 * i + m);
                    c_dq(m, 0) += q * geff[i][0];
                    c_dq(m, 1) += q * geff[i][1];
                    c_dq(m, 2) += q * geff[i][2];
                }
            }
            for (int d = 0; d < 3; ++d) {
                c_dq(d, d) += dFv_scalar;
            }
            const Matrix3d l_inc =
                (f_p - Matrix3d::Identity()) * inv_mid
                + dFv_scalar * Matrix3d::Identity();
            const Matrix3d e_inc = l_inc - c_dq;

            // Cayley 旋转（公共算子）: dR = (I - W/2)^-1 (I + W/2), W = skew(L)
            const Matrix3d dr = cayley_rotation_inline(l_inc);
            const Matrix3d sig_rot =
                dr * s_n[static_cast<size_t>(ip)] * dr.transpose();

            const double w = det_n_ip[ip];
            const Vec6 sig_rot_v = ld::stress_to_voigt(sig_rot);
            const Vec6 e_inc_v = ld::symmetric_strain_increment(e_inc);
            const double e_tr = e_inc_v(0) + e_inc_v(1) + e_inc_v(2);
            Vec6 sig0;
            sig0(0) = sig_rot_v(0) + lambda * e_tr + 2.0 * mu * e_inc_v(0);
            sig0(1) = sig_rot_v(1) + lambda * e_tr + 2.0 * mu * e_inc_v(1);
            sig0(2) = sig_rot_v(2) + lambda * e_tr + 2.0 * mu * e_inc_v(2);
            sig0(3) = sig_rot_v(3) + mu * e_inc_v(3);
            sig0(4) = sig_rot_v(4) + mu * e_inc_v(4);
            sig0(5) = sig_rot_v(5) + mu * e_inc_v(5);

            // Kqq += w·Tqᵀ·D·Cq 按 3×3 向量模态块 + 体积模态块展开:
            // Tq 主模态梯度 a_i=gend[i] 与 Cq 主模态梯度 b_j=geff[j] 采用
            // 与解析切线相同的各向同性材料块公式 (避免 13×13 稠密内积)。
            for (int i = 0; i < 3; ++i) {
                const double* a = gend[i];
                const double a0 = a[0], a1 = a[1], a2 = a[2];
                for (int j = 0; j < 3; ++j) {
                    const double* b = geff[j];
                    const double b0 = b[0], b1 = b[1], b2 = b[2];
                    const double p00 = a0 * b0, p01 = a0 * b1,
                                 p02 = a0 * b2;
                    const double p10 = a1 * b0, p11 = a1 * b1,
                                 p12 = a1 * b2;
                    const double p20 = a2 * b0, p21 = a2 * b1,
                                 p22 = a2 * b2;
                    const double gh = p00 + p11 + p22;
                    Kqq(3 * i + 0, 3 * j + 0) +=
                        w * ((lambda + mu) * p00 + mu * gh);
                    Kqq(3 * i + 0, 3 * j + 1) +=
                        w * (lambda * p01 + mu * p10);
                    Kqq(3 * i + 0, 3 * j + 2) +=
                        w * (lambda * p02 + mu * p20);
                    Kqq(3 * i + 1, 3 * j + 0) +=
                        w * (lambda * p10 + mu * p01);
                    Kqq(3 * i + 1, 3 * j + 1) +=
                        w * ((lambda + mu) * p11 + mu * gh);
                    Kqq(3 * i + 1, 3 * j + 2) +=
                        w * (lambda * p12 + mu * p21);
                    Kqq(3 * i + 2, 3 * j + 0) +=
                        w * (lambda * p20 + mu * p02);
                    Kqq(3 * i + 2, 3 * j + 1) +=
                        w * (lambda * p21 + mu * p12);
                    Kqq(3 * i + 2, 3 * j + 2) +=
                        w * ((lambda + mu) * p22 + mu * gh);
                }
            }
            const double wb = w * bulk_normal;
            const double* bth = base_theta[ip];
            for (int i = 0; i < 3; ++i) {
                for (int m = 0; m < 3; ++m) {
                    const double v = wb * gend[i][m];
                    for (int l = 0; l < 4; ++l) {
                        Kqq(3 * i + m, 9 + l) += v * bth[l];
                    }
                }
                for (int n = 0; n < 3; ++n) {
                    const double v = wb * geff[i][n];
                    for (int l = 0; l < 4; ++l) {
                        Kqq(9 + l, 3 * i + n) += v * bth[l];
                    }
                }
            }
            for (int l = 0; l < 4; ++l) {
                for (int m = 0; m < 4; ++m) {
                    Kqq(9 + l, 9 + m) +=
                        wb * 3.0 * bth[l] * bth[m];
                }
            }
            for (int p = 0; p < 13; ++p) {
                const int p0 = kBqRow[p][0], p1 = kBqRow[p][1], p2 = kBqRow[p][2];
                const double t0 = tq[p][0], t1 = tq[p][1], t2 = tq[p][2];
                rhs(p) -= w * (t0 * sig0(p0) + t1 * sig0(p1) + t2 * sig0(p2));
            }

            if (!need_residual) continue;

            // 凝聚平衡残量、各项绝对值量级（相对判据尺度）与舍入噪声参考量
            const Vec6 l_inc_v = ld::symmetric_strain_increment(l_inc);
            const double l_tr = l_inc_v(0) + l_inc_v(1) + l_inc_v(2);
            Vec6 sig_trial;
            sig_trial(0) = sig_rot_v(0) + lambda * l_tr + 2.0 * mu * l_inc_v(0);
            sig_trial(1) = sig_rot_v(1) + lambda * l_tr + 2.0 * mu * l_inc_v(1);
            sig_trial(2) = sig_rot_v(2) + lambda * l_tr + 2.0 * mu * l_inc_v(2);
            sig_trial(3) = sig_rot_v(3) + mu * l_inc_v(3);
            sig_trial(4) = sig_rot_v(4) + mu * l_inc_v(4);
            sig_trial(5) = sig_rot_v(5) + mu * l_inc_v(5);
            Vec6 mag;
            mag(0) = bulk_normal + std::abs(sig_rot_v(0));
            mag(1) = bulk_normal + std::abs(sig_rot_v(1));
            mag(2) = bulk_normal + std::abs(sig_rot_v(2));
            mag(3) = mu + std::abs(sig_rot_v(3));
            mag(4) = mu + std::abs(sig_rot_v(4));
            mag(5) = mu + std::abs(sig_rot_v(5));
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

            // 收敛后的最终装配 (need_residual=true 仅在最终 dq 处调用) 直接写出
            // trial 状态、内力与切线终点量, 避免收敛后再重复求逆/旋转/应力更新。
            Matrix3d sig_mat;
            sig_mat(0, 0) = sig_trial(0);
            sig_mat(1, 1) = sig_trial(1);
            sig_mat(2, 2) = sig_trial(2);
            sig_mat(0, 1) = sig_trial(3);
            sig_mat(1, 0) = sig_trial(3);
            sig_mat(1, 2) = sig_trial(4);
            sig_mat(2, 1) = sig_trial(4);
            sig_mat(0, 2) = sig_trial(5);
            sig_mat(2, 0) = sig_trial(5);
            core.sigma[static_cast<size_t>(ip)] = sig_mat;
            core.sigma_rot[static_cast<size_t>(ip)] = sig_rot;
            core.dFbar[static_cast<size_t>(ip)] =
                dF_compat[ip] + dFp + dFv_scalar * Matrix3d::Identity();
            core.t_end[static_cast<size_t>(ip)] = t_n_inv * f_p_inv;
            const double w_end = det_end_ip[ip];
            core.evol += w_end;
            for (int A = 0; A < 8; ++A) {
                const Eigen::Map<const Eigen::Vector3d> g(g_end[ip][A]);
                const Eigen::Vector3d f =
                    ld::internal_force(sig_mat, g, g, w_end);
                for (int a = 0; a < 3; ++a) {
                    core.f_int[3 * A + a] += f(a);
                }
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
        const Eigen::PartialPivLU<Mat13> lu(Kqq);
        const auto pivots = lu.matrixLU().diagonal().cwiseAbs();
        const double max_pivot = pivots.maxCoeff();
        const double min_pivot = pivots.minCoeff();
        if (!(max_pivot > 0.0) ||
            !(min_pivot > Eigen::NumTraits<double>::epsilon() * 13.0
                               * max_pivot)) {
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
    // 各向同性 D = λ·m mᵀ + μ·diag(2,2,2,1,1,1)；按 B 的块稀疏结构直接
    // 累加材料与几何切线，避免每 IP 组装 6×37 稠密 B 后做通用 GEMM。
    const double c1 = e / (1.0 + nu) / (1.0 - 2.0 * nu);
    const double lambda = c1 * nu;
    const double mu = e / (2.0 * (1.0 + nu));
    const double bulk_term = 3.0 * lambda + 2.0 * mu;  // 3K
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

        // 几何应力按 GeometryStressSource 在凝聚之前选取; 全积分单元局部
        // 体积对数 Hessian 与偏应力几何项合并后即 w·G(g_A, g_B, σ)。
        const Matrix3d& sigma = ld::select_geometry_stress(
            geometry_stress, core.sigma[static_cast<size_t>(ip)],
            core.sigma_rot[static_cast<size_t>(ip)]);
        Eigen::Vector3d sig_grad[11];
        for (int A = 0; A < 11; ++A) {
            sig_grad[A] = sigma * grad[A];
        }

        // 向量模式材料 + 几何块 (对称, 只累加上三角, 各 IP 结束后统一镜像)
        const double s00 = sigma(0, 0), s01 = sigma(0, 1), s02 = sigma(0, 2);
        const double s10 = sigma(1, 0), s11 = sigma(1, 1), s12 = sigma(1, 2);
        const double s20 = sigma(2, 0), s21 = sigma(2, 1), s22 = sigma(2, 2);
        const double lm = lambda + mu;
        const double hw = 0.5 * w;
        for (int A = 0; A < 11; ++A) {
            const int ia = (A < 8) ? 3 * A : 24 + 3 * (A - 8);
            const double g0 = grad[A](0), g1 = grad[A](1), g2 = grad[A](2);
            const double sg0 = sig_grad[A](0), sg1 = sig_grad[A](1),
                         sg2 = sig_grad[A](2);
            for (int B = A; B < 11; ++B) {
                const int ib = (B < 8) ? 3 * B : 24 + 3 * (B - 8);
                const double h0 = grad[B](0), h1 = grad[B](1), h2 = grad[B](2);
                const double sh0 = sig_grad[B](0), sh1 = sig_grad[B](1),
                             sh2 = sig_grad[B](2);
                const double p00 = g0 * h0, p01 = g0 * h1, p02 = g0 * h2;
                const double p10 = g1 * h0, p11 = g1 * h1, p12 = g1 * h2;
                const double p20 = g2 * h0, p21 = g2 * h1, p22 = g2 * h2;
                const double gh = p00 + p11 + p22;
                const double gsh = g0 * sh0 + g1 * sh1 + g2 * sh2;
                const double b00 =
                    w * (lm * p00 + mu * gh)
                    + hw * (gsh - gh * s00 - h0 * sg0 - sh0 * g0);
                const double b01 =
                    w * (lambda * p01 + mu * p10)
                    + hw * (-gh * s01 - h0 * sg1 - sh0 * g1);
                const double b02 =
                    w * (lambda * p02 + mu * p20)
                    + hw * (-gh * s02 - h0 * sg2 - sh0 * g2);
                const double b10 =
                    w * (lambda * p10 + mu * p01)
                    + hw * (-gh * s10 - h1 * sg0 - sh1 * g0);
                const double b11 =
                    w * (lm * p11 + mu * gh)
                    + hw * (gsh - gh * s11 - h1 * sg1 - sh1 * g1);
                const double b12 =
                    w * (lambda * p12 + mu * p21)
                    + hw * (-gh * s12 - h1 * sg2 - sh1 * g2);
                const double b20 =
                    w * (lambda * p20 + mu * p02)
                    + hw * (-gh * s20 - h2 * sg0 - sh2 * g0);
                const double b21 =
                    w * (lambda * p21 + mu * p12)
                    + hw * (-gh * s21 - h2 * sg1 - sh2 * g1);
                const double b22 =
                    w * (lm * p22 + mu * gh)
                    + hw * (gsh - gh * s22 - h2 * sg2 - sh2 * g2);
                k(ia,     ib)     += b00;
                k(ia,     ib + 1) += b01;
                k(ia,     ib + 2) += b02;
                k(ia + 1, ib)     += b10;
                k(ia + 1, ib + 1) += b11;
                k(ia + 1, ib + 2) += b12;
                k(ia + 2, ib)     += b20;
                k(ia + 2, ib + 1) += b21;
                k(ia + 2, ib + 2) += b22;
            }
        }

        // 体积模态列: 4 个标量模式, B_vl = c_l·m, c_l = j0j·ϑ_l。
        const double theta[4] = {kGpXi[ip] * kGpEta[ip],
                                 kGpXi[ip] * kGpZeta[ip],
                                 kGpEta[ip] * kGpZeta[ip],
                                 kGpXi[ip] * kGpEta[ip] * kGpZeta[ip]};
        double cvol[4];
        for (int l = 0; l < 4; ++l) {
            cvol[l] = j0j * theta[l];
        }
        for (int A = 0; A < 11; ++A) {
            const int ia = (A < 8) ? 3 * A : 24 + 3 * (A - 8);
            const double gv[3] = {grad[A](0), grad[A](1), grad[A](2)};
            for (int l = 0; l < 4; ++l) {
                const double coeff = w * cvol[l] * bulk_term;
                k(ia,     33 + l) += coeff * gv[0];
                k(ia + 1, 33 + l) += coeff * gv[1];
                k(ia + 2, 33 + l) += coeff * gv[2];
            }
        }
        for (int l = 0; l < 4; ++l) {
            for (int m = l; m < 4; ++m) {
                k(33 + l, 33 + m) +=
                    w * cvol[l] * cvol[m] * (3.0 * bulk_term);
            }
        }
    }
    for (int r = 0; r < 37; ++r) {
        for (int c = r + 1; c < 37; ++c) {
            k(c, r) = k(r, c);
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
    const Eigen::PartialPivLU<Mat13> lu(kqq);
    const auto pivots = lu.matrixLU().diagonal().cwiseAbs();
    const double max_pivot = pivots.maxCoeff();
    const double min_pivot = pivots.minCoeff();
    if (!(max_pivot > 0.0) ||
        !(min_pivot > Eigen::NumTraits<double>::epsilon() * 13.0
                           * max_pivot)) {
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
    const Matrix3d b = F * F.transpose();
    Eigen::SelfAdjointEigenSolver<Matrix3d> es;
    es.computeDirect(b);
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
    // 每个构形一次遍历 17 个采样点完成公共几何检查, 同时缓存高斯点梯度/detJ
    // 与起点中心 Jacobian; 失败时回退公共检查以保留原始诊断。
    double x_n[24], x_mid[24], x_end[24];
    for (int i = 0; i < 24; ++i) {
        const double x_n_i = coords0[i] + u_n[i];
        x_n[i] = x_n_i;
        x_mid[i] = x_n_i + 0.5 * (u_trial[i] - u_n[i]);
        x_end[i] = coords0[i] + u_trial[i];
    }
    ConfigGeometry ref_geom, n_geom, mid_geom, end_geom;
    if (!check_hex_configuration(coords0, element::Configuration::Reference,
                                 false, false, ref_geom,
                                 &result.evaluation_failure) ||
        !check_hex_configuration(x_n, element::Configuration::AcceptedStart,
                                 false, true, n_geom,
                                 &result.evaluation_failure) ||
        !check_hex_configuration(x_mid, element::Configuration::TrialMidpoint,
                                 true, false, mid_geom,
                                 &result.evaluation_failure) ||
        !check_hex_configuration(x_end, element::Configuration::TrialEndpoint,
                                 true, false, end_geom,
                                 &result.evaluation_failure)) {
        return result;
    }
    C3D8ICoreGeometry core_geom{};
    core_geom.t_n = n_geom.center;
    core_geom.det_t_n = n_geom.det_center;
    for (int ip = 0; ip < 8; ++ip) {
        core_geom.det_n_ip[ip] = n_geom.det_ip[ip];
        core_geom.det_end_ip[ip] = end_geom.det_ip[ip];
        for (int A = 0; A < 8; ++A) {
            for (int i = 0; i < 3; ++i) {
                core_geom.g_mid[ip][A][i] = mid_geom.grad[ip][A][i];
                core_geom.g_end[ip][A][i] = end_geom.grad[ip][A][i];
            }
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
        c3d8i_lg_core(core_geom, u_n, s_n, u_trial, E, nu);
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
