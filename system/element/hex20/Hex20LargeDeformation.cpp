// Hex20LargeDeformation.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 *
 * C3D20 (二阶六面体) 大变形 (NLGEOM) 单元内核 — 27 高斯点 Hughes-Winget 中点增量格式。
 * 算法约定复用 tet10_lg / c3d8_lg 的 HW 增量运动学 / Cauchy 应力增量更新 /
 * 当前构形内力，几何计算（高斯表、形函数导数、相对 Hadamard
 * detJ 准则）复用小应变 Hex20 核 (Hex20StiffnessMatrix.cpp) 的约定，逐积分点
 * 独立计算：
 *   - 27 个高斯点（3×3×3，ζ 外层、η 中层、ξ 内层），每点独立
 *     初始/中点/终点构形梯度与 HW 应力历史；
 *   - 任一构形任一 IP detJ 非有限/非正或相对 Hadamard 上界近奇异
 *     -> geom_ok=false -> 调用方 cutback；
 *   - sigma_trial^ip = dR^ip sigma_n^ip dR^ipᵀ + C : de^ip；
 *   - f_Aa = Σ_ip w·detJ_end^ip·sigma_aj^ip·∂N_A/∂x_j|_end；
 *   - 切线：终点构形材料刚度与几何刚度；几何项的应力由
 *     GeometryStressSource 选择（试算应力或旋转后的收敛应力）；
 *   - 逐 IP LE = 0.5 log(FFᵀ)（工程剪输出），EVOL = Σ w·detJ_end。
 */

#include "Hex20LargeDeformation.h"

#include "element/large_deformation/HughesWinget.h"
#include "element/large_deformation/SpatialOperator.h"
#include "element/large_deformation/SpatialTangent.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <array>
#include <cmath>

namespace hex20_lg {
namespace {

using Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
namespace ld = element::large_deformation;

constexpr int kNumIp = 27;
constexpr int kNumNode = 20;

// 节点参数坐标（0 基，Abaqus 1..20 顺序；与 Hex20StiffnessMatrix.cpp 同一张表）。
constexpr double kNodeXi[20] = {
    -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0,   // 角点 1..8
     0.0,  1.0,  0.0, -1.0,  0.0,  1.0,  0.0, -1.0,   // 边中点 9..16
    -1.0,  1.0,  1.0, -1.0,                           // 边中点 17..20
};
constexpr double kNodeEta[20] = {
    -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0,   // 角点 1..8
    -1.0,  0.0,  1.0,  0.0, -1.0,  0.0,  1.0,  0.0,   // 边中点 9..16
    -1.0, -1.0,  1.0,  1.0,                           // 边中点 17..20
};
constexpr double kNodeZeta[20] = {
    -1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0,   // 角点 1..8
    -1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0,   // 边中点 9..16
     0.0,  0.0,  0.0,  0.0,                           // 边中点 17..20
};

// 3 点高斯（每方向）：点 ±√(3/5)、0，权重 5/9、8/9、5/9
// （与 Hex20StiffnessMatrix.cpp 同一张表）。
constexpr double kGaussP = 0.77459666924148337704;  // √(3/5)
constexpr double kGaussPt[3] = {-kGaussP, 0.0, kGaussP};
constexpr double kGaussWt[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

// detJ 相对奇异性准则（与小应变 Hex20 核同一几何相对准则）。
constexpr double kMinRelDetJ = 1.0e-12;

// 形函数导数 ∂N/∂ξ, ∂N/∂η, ∂N/∂ζ（20 个节点；同小应变核）。
void shape_derivatives(
    double xi, double eta, double zeta,
    double (&dNdxi)[kNumNode], double (&dNdeta)[kNumNode], double (&dNdzeta)[kNumNode]
) {
    for (int A = 0; A < kNumNode; ++A) {
        const double a = kNodeXi[A];
        const double b = kNodeEta[A];
        const double c = kNodeZeta[A];
        if (a != 0.0 && b != 0.0 && c != 0.0) {
            const double u1 = 1.0 + xi * a;
            const double u2 = 1.0 + eta * b;
            const double u3 = 1.0 + zeta * c;
            const double L = xi * a + eta * b + zeta * c - 2.0;
            dNdxi[A]   = 0.125 * a * u2 * u3 * (L + u1);
            dNdeta[A]  = 0.125 * b * u1 * u3 * (L + u2);
            dNdzeta[A] = 0.125 * c * u1 * u2 * (L + u3);
        } else if (a == 0.0) {
            dNdxi[A]   = 0.25 * (-2.0 * xi) * (1.0 + eta * b) * (1.0 + zeta * c);
            dNdeta[A]  = 0.25 * (1.0 - xi * xi) * b * (1.0 + zeta * c);
            dNdzeta[A] = 0.25 * (1.0 - xi * xi) * (1.0 + eta * b) * c;
        } else if (b == 0.0) {
            dNdxi[A]   = 0.25 * a * (1.0 - eta * eta) * (1.0 + zeta * c);
            dNdeta[A]  = 0.25 * (1.0 + xi * a) * (-2.0 * eta) * (1.0 + zeta * c);
            dNdzeta[A] = 0.25 * (1.0 + xi * a) * (1.0 - eta * eta) * c;
        } else {
            dNdxi[A]   = 0.25 * a * (1.0 + eta * b) * (1.0 - zeta * zeta);
            dNdeta[A]  = 0.25 * (1.0 + xi * a) * b * (1.0 - zeta * zeta);
            dNdzeta[A] = 0.25 * (1.0 + xi * a) * (1.0 + eta * b) * (-2.0 * zeta);
        }
    }
}

// 任一构形 x (node-major 60 double) 在参数坐标处的物理梯度与 detJ。
// detJ 非有限/非正或相对 Hadamard 上界近奇异时返回 false。
bool config_gradients(const double* x, double xi, double eta, double zeta,
                      double (&grad)[kNumNode][3], double& detJ) {
    double dNdxi[kNumNode], dNdeta[kNumNode], dNdzeta[kNumNode];
    shape_derivatives(xi, eta, zeta, dNdxi, dNdeta, dNdzeta);

    Matrix3d J = Matrix3d::Zero();
    for (int A = 0; A < kNumNode; ++A) {
        for (int i = 0; i < 3; ++i) {
            J(i, 0) += x[3 * A + i] * dNdxi[A];
            J(i, 1) += x[3 * A + i] * dNdeta[A];
            J(i, 2) += x[3 * A + i] * dNdzeta[A];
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
    for (int A = 0; A < kNumNode; ++A) {
        const Eigen::Vector3d q(dNdxi[A], dNdeta[A], dNdzeta[A]);
        const Eigen::Vector3d g = JinvT * q;
        grad[A][0] = g(0);
        grad[A][1] = g(1);
        grad[A][2] = g(2);
    }
    return true;
}

// 单一构形在 27 个高斯点的几何。
struct ConfigGeom {
    double det[kNumIp] = {};                          // detJ
    double grad[kNumIp][kNumNode][3] = {};            // g[ip][A][i] = ∂N_A/∂x_i
    double weight[kNumIp] = {};                       // 高斯权重乘积 w
};

bool build_config_geom(const double* x, ConfigGeom& g) {
    for (int iz = 0; iz < 3; ++iz) {
        for (int iy = 0; iy < 3; ++iy) {
            for (int ix = 0; ix < 3; ++ix) {
                const int ip = iz * 9 + iy * 3 + ix;
                double gr[kNumNode][3];
                double det = 0.0;
                if (!config_gradients(x, kGaussPt[ix], kGaussPt[iy], kGaussPt[iz],
                                      gr, det)) {
                    return false;
                }
                g.det[ip] = det;
                g.weight[ip] = kGaussWt[iz] * kGaussWt[iy] * kGaussWt[ix];
                for (int A = 0; A < kNumNode; ++A) {
                    for (int i = 0; i < 3; ++i) {
                        g.grad[ip][A][i] = gr[A][i];
                    }
                }
            }
        }
    }
    return true;
}

// 线弹性矩阵 (Voigt [11,22,33,12,23,13]，工程剪；同小应变 D 矩阵)。
Mat6 hex20_dmat(double e, double nu) {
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

// HW 核心计算结果（LE 仅 trial 输出需要，不在核心内计算）。
struct Hex20LGCore {
    bool ok = false;
    std::array<Matrix3d, kNumIp> sigma{};      // trial Cauchy 应力（逐 IP）
    std::array<Matrix3d, kNumIp> sigma_rot{};  // 旋转后的收敛应力 dR σₙ dRᵀ（逐 IP）
    double f_int[3 * kNumNode] = {};           // 当前构形内力
    double evol = 0.0;                         // 当前构形体积 Σ w·detJ_end
};

// 27 点 HW 中点增量 + 逐 IP Cauchy 应力更新 + 当前构形内力（纯函数）。
// 每次试算均从已提交状态 (u_n, sigma_n^ip) 出发。
Hex20LGCore hex20_lg_core(const double* u_n,
                          const std::array<Matrix3d, kNumIp>& s_n,
                          const double* u_trial, double e, double nu,
                          const ConfigGeom& geom_mid,
                          const ConfigGeom& geom_end) {
    Hex20LGCore core;
    const Mat6 D = hex20_dmat(e, nu);

    for (int ip = 0; ip < kNumIp; ++ip) {
        const double (&g_mid)[kNumNode][3] = geom_mid.grad[ip];
        const double det_end = geom_end.det[ip];

        // --- HW 中点增量运动学 + Cauchy 应力增量更新（公共算子）---
        // H = grad_mid(u_trial - u_n)；de = sym(H)（Voigt 工程剪）；
        // dR = (I - W/2)^-1 (I + W/2)（Cayley 旋转）；
        // sigma = dR sigma_n dR^T + C : de。
        Matrix3d h_inc = Matrix3d::Zero();
        for (int A = 0; A < kNumNode; ++A) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    h_inc(a, b) +=
                        (u_trial[3 * A + a] - u_n[3 * A + a]) * g_mid[A][b];
                }
            }
        }
        const ld::HughesWingetUpdate update =
            ld::update_stress(h_inc, s_n[static_cast<size_t>(ip)], D);
        const Matrix3d& sig = update.trial_stress;
        core.sigma[static_cast<size_t>(ip)] = sig;
        // 旋转后的收敛应力（不含弹性增量），供几何切线按来源选用
        core.sigma_rot[static_cast<size_t>(ip)] = update.rotated_stress;

        // --- 当前构形内力: f_Aa += w·detJ_end·sigma_aj·∂N_A/∂x_j|_end ---
        // 公共内力 f_A = w·(s·g_A + p·v_A)，全积分单元 g_A = v_A。
        const double weight = geom_end.weight[ip] * det_end;
        core.evol += weight;
        for (int A = 0; A < kNumNode; ++A) {
            const Eigen::Map<const Eigen::Vector3d> g(geom_end.grad[ip][A]);
            const Eigen::Vector3d f = ld::internal_force(sig, g, g, weight);
            for (int a = 0; a < 3; ++a) {
                core.f_int[3 * A + a] += f(a);
            }
        }
    }

    core.ok = true;
    return core;
}

// 空间对数应变 LE = 0.5 Q diag(ln λ_i) Q^T（b = FF^T 谱分解），
// 剪分量输出工程剪（约定同 tet10_lg / c3d8_lg）。
void spatial_log_strain(const Matrix3d& F, double (&le6)[6]) {
    for (int c = 0; c < 6; ++c) le6[c] = 0.0;
    Eigen::SelfAdjointEigenSolver<Matrix3d> es(F * F.transpose());
    if (es.info() != Eigen::Success) {
        return;  // 谱分解失败：输出零（同 tet10_lg 兜底）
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

Hex20LGElementResult compute_hex20_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D20LGState& state_n,
    double E, double nu,
    bool need_tangent,
    GeometryStressSource geometry_stress)
{
    Hex20LGElementResult result;

    // --- 1) 初始构形几何校验 + 参考物理梯度（LE 输出用）---
    // 准则同小应变 Hex20 核：任一 IP detJ0 非有限/非正或相对奇异
    // -> geom_ok=false（cutback 至步长下限后显式失败，报告单元号）。
    double g0[kNumIp][kNumNode][3];  // g0[ip][A][i] = ∂N_A/∂X_i at Gauss point ip
    for (int ip = 0; ip < kNumIp; ++ip) {
        const int ix = ip % 3;
        const int iy = (ip / 3) % 3;
        const int iz = ip / 9;
        double det0 = 0.0;
        double g[kNumNode][3];
        if (!config_gradients(coords0, kGaussPt[ix], kGaussPt[iy], kGaussPt[iz],
                              g, det0)) {
            return result;  // 退化/无效初始单元
        }
        for (int A = 0; A < kNumNode; ++A) {
            for (int i = 0; i < 3; ++i) {
                g0[ip][A][i] = g[A][i];
            }
        }
    }

    // --- 2) 已提交逐 IP Cauchy 应力（首增量取零）---
    std::array<Matrix3d, kNumIp> s_n;
    s_n.fill(Matrix3d::Zero());
    if (state_n.initialized) {
        for (int ip = 0; ip < kNumIp; ++ip) {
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

    // --- 3) 27 点 HW 中点增量 + 当前构形内力 ---
    double x_mid[3 * kNumNode], x_end[3 * kNumNode];
    for (int i = 0; i < 3 * kNumNode; ++i) {
        const double x_n_i = coords0[i] + u_n[i];
        x_mid[i] = x_n_i + 0.5 * (u_trial[i] - u_n[i]);
        x_end[i] = coords0[i] + u_trial[i];
    }
    ConfigGeom geom_mid, geom_end;
    if (!build_config_geom(x_mid, geom_mid) ||
        !build_config_geom(x_end, geom_end)) {
        return result;  // 中点/终点构形翻转或退化 -> cutback
    }
    const Hex20LGCore core =
        hex20_lg_core(u_n, s_n, u_trial, E, nu, geom_mid, geom_end);
    if (!core.ok) {
        return result;
    }
    for (int i = 0; i < 3 * kNumNode; ++i) {
        result.f_int[i] = core.f_int[i];
    }

    // --- 4) 当前构形的对称空间切线，逐点全积分，无 B-bar 修正 ---
    // 公共算子: 材料块 w·B̄_AᵀDB̄_B (g_A = v_A 退化为 BᵀDB) 与几何块
    // w·[G(g_A,g_B,s) + p·L_AB]，全积分单元 L_AB = −g_B·g_Aᵀ。
    // 几何块的应力按 geometry_stress 选取，压力项与偏应力项同时使用选中
    // 的应力；材料块与内力始终用完整试算应力。
    if (need_tangent) {
        const Mat6 d = hex20_dmat(E, nu);
        Eigen::Map<Eigen::Matrix<double, 60, 60, Eigen::RowMajor>> ke(result.ke);
        for (int ip = 0; ip < kNumIp; ++ip) {
            const double w = geom_end.weight[ip] * geom_end.det[ip];
            const Matrix3d& sigma = ld::select_geometry_stress(
                geometry_stress, core.sigma[static_cast<size_t>(ip)],
                core.sigma_rot[static_cast<size_t>(ip)]);
            const double pressure =
                (sigma(0, 0) + sigma(1, 1) + sigma(2, 2)) / 3.0;
            const Matrix3d deviatoric = sigma - pressure * Matrix3d::Identity();
            for (int A = 0; A < kNumNode; ++A) {
                const Eigen::Map<const Eigen::Vector3d> a(geom_end.grad[ip][A]);
                for (int B = 0; B <= A; ++B) {
                    const Eigen::Map<const Eigen::Vector3d> b(geom_end.grad[ip][B]);
                    const Matrix3d material =
                        ld::material_tangent_block(a, a, b, b, d, w);
                    // 客观应力率对应的几何项，使用选定的 Cauchy 应力。
                    const Matrix3d geometric =
                        ld::geometric_tangent_block(a, b, deviatoric, w)
                        + ld::pressure_tangent_block(
                              w * pressure, ld::local_volume_log_hessian(a, b));
                    ke.block<3, 3>(3 * A, 3 * B) += material + geometric;
                }
            }
        }
        ke.triangularView<Eigen::StrictlyUpper>() = ke.transpose();
        if (!ke.allFinite()) return result;
        result.tangent_valid = true;
    }

    // --- 5) trial 状态: 逐 IP 当前构形 Cauchy 应力、对数应变、体积 ---
    for (int ip = 0; ip < kNumIp; ++ip) {
        const Matrix3d& sig = core.sigma[static_cast<size_t>(ip)];
        result.trial.stress[ip][0] = sig(0, 0);
        result.trial.stress[ip][1] = sig(1, 1);
        result.trial.stress[ip][2] = sig(2, 2);
        result.trial.stress[ip][3] = sig(0, 1);
        result.trial.stress[ip][4] = sig(1, 2);
        result.trial.stress[ip][5] = sig(0, 2);

        // 空间对数应变（相对初始构形）: F_ip = I + grad_0(u_trial)
        Matrix3d F = Matrix3d::Identity();
        for (int A = 0; A < kNumNode; ++A) {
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

}  // namespace hex20_lg
