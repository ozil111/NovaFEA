// system/element/c3d8/C3D8Hyperelastic.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */

#include "C3D8Hyperelastic.h"

#include "element/hex8/Hex8Geometry.h"
#include "element/large_deformation/SpatialOperator.h"
#include "element/large_deformation/SpatialTangent.h"
#include "material/hyperfoam/HyperfoamKernel.h"
#include "material/mat102/ReducedPolynomialKernel.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <array>
#include <cmath>

namespace c3d8_hyper {
namespace {

using Eigen::Matrix3d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat24 = Eigen::Matrix<double, 24, 24>;
namespace ld = element::large_deformation;
using namespace element::hex8;

// -------------------------------------------------------------------
// 任一构形 x (node-major 24 double) 在参数坐标处的 Jacobian 与物理梯度
// (同 C3D8LargeDeformation.cpp)。detJ 非有限/非正或近奇异返回 false。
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

struct ConfigGeom {
    double det[8];         // detJ
    double grad[8][8][3];  // g[ip][A][i] = ∂N_A/∂x_i
};

bool build_config_geom(const double* x, ConfigGeom& g) {
    for (int ip = 0; ip < 8; ++ip) {
        double gr[8][3];
        double det = 0.0;
        if (!config_gradients(x, kGpXi[ip], kGpEta[ip], kGpZeta[ip], gr, det)) {
            return false;
        }
        g.det[ip] = det;
        for (int A = 0; A < 8; ++A) {
            for (int i = 0; i < 3; ++i) {
                g.grad[ip][A][i] = gr[A][i];
            }
        }
    }
    return true;
}

// 积分点号进入失败原因 (ElementFailure::reason 只持有静态字面量指针)。
const char* ip_reason(const char* const (&reasons)[8], int ip) {
    return reasons[ip & 7];
}

// 空间对数应变 LE = 0.5 log(F F^T) (工程剪存储)。谱分解或特征值非法返回 false。
bool spatial_log_strain(const Matrix3d& F, double (&le6)[6]) {
    for (int c = 0; c < 6; ++c) le6[c] = 0.0;
    Eigen::SelfAdjointEigenSolver<Matrix3d> es(F * F.transpose());
    if (es.info() != Eigen::Success) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!(std::isfinite(es.eigenvalues()(i)) && es.eigenvalues()(i) > 0.0)) {
            return false;
        }
    }
    Matrix3d le_diag = Matrix3d::Zero();
    for (int i = 0; i < 3; ++i) {
        le_diag(i, i) = 0.5 * std::log(es.eigenvalues()(i));
    }
    const Matrix3d le = es.eigenvectors() * le_diag * es.eigenvectors().transpose();
    le6[0] = le(0, 0);
    le6[1] = le(1, 1);
    le6[2] = le(2, 2);
    le6[3] = 2.0 * le(0, 1);
    le6[4] = 2.0 * le(1, 2);
    le6[5] = 2.0 * le(0, 2);
    return true;
}

// -------------------------------------------------------------------
// 材料适配器: 只负责返回 Cauchy 应力与按需的空间材料矩阵
// -------------------------------------------------------------------
struct RpolyAdapter {
    mat102_rpoly::Scalars scalars;

    // 非均匀体积变形的弯曲稳定化系数 (Abaqus std_bendstab_bric 实参 11/17):
    // 本例实测为 (5/6)·(2·C10)·1，其他材料的取法尚未确认。
    double stabilization_coefficient() const {
        return (5.0 / 6.0) * 2.0 * scalars.c10;
    }

    bool evaluate(const Matrix3d& f_bar, double j_bar, bool need_tangent,
                  Matrix3d& sigma, Mat6& dmat, const char*& reason) const {
        const mat102_rpoly::SpatialState state =
            mat102_rpoly::spatial_state(f_bar, j_bar, j_bar, j_bar - 1.0, scalars);
        sigma = state.sigma;
        if (need_tangent) {
            dmat = mat102_rpoly::spatial_tangent(state);
        }
        reason = nullptr;
        return true;
    }
};

struct HyperfoamAdapter {
    const Component::HyperfoamParams& params;

    // 非均匀体积变形的弯曲稳定化系数: 沿用 RP 的 (5/6)·G0，取 G0 = Σμk。
    // 目前仅在单项 N=1 参数下与 Abaqus 对照验证。
    double stabilization_coefficient() const {
        double g0 = 0.0;
        for (const auto& term : params.terms) g0 += term.mu;
        return (5.0 / 6.0) * g0;
    }

    bool evaluate(const Matrix3d& f_bar, double /*j_bar*/, bool need_tangent,
                  Matrix3d& sigma, Mat6& dmat, const char*& reason) const {
        const hyperfoam_mat::Result state =
            hyperfoam_mat::evaluate(f_bar, params.terms);
        if (!state.ok) {
            reason = state.reason != nullptr
                         ? state.reason
                         : "hyperfoam material evaluation failed";
            return false;
        }
        sigma = state.sigma;
        if (need_tangent) {
            hyperfoam_mat::Result failure;
            if (!hyperfoam_mat::spatial_tangent(f_bar, params.terms, &dmat,
                                                &failure)) {
                reason = failure.reason != nullptr
                             ? failure.reason
                             : "hyperfoam tangent evaluation failed";
                return false;
            }
        }
        reason = nullptr;
        return true;
    }
};

// -------------------------------------------------------------------
// 公共八点内核: F_i = ∂x/∂X, J_i = det F_i, J_bar = V/V_0,
// F_bar_i = (J_bar/J_i)^(1/3) F_i。几何平均权重 q_i = detJ_end,
// 虚功装配权重 w_i = q_i^0 * J_bar。
// -------------------------------------------------------------------
template <typename MaterialAdapter>
C3D8HyperElementResult compute_element(const double* coords0,
                                       const double* u_trial,
                                       const MaterialAdapter& material,
                                       bool need_tangent) {
    C3D8HyperElementResult result;

    // 1) 构形检查: 参考与试算终点
    if (!element::check_geometry_configuration(
            element::hex8::geometry_spec(), coords0, element::Configuration::Reference,
            &result.evaluation_failure)) {
        return result;
    }
    double x_end[24];
    for (int i = 0; i < 24; ++i) x_end[i] = coords0[i] + u_trial[i];
    if (!element::check_geometry_configuration(
            element::hex8::geometry_spec(), x_end, element::Configuration::TrialEndpoint,
            &result.evaluation_failure)) {
        return result;
    }

    // 2) 参考构形几何: g0, q0 = detJ0, V0
    double g0[8][8][3];
    double det0[8];
    double vol0 = 0.0;
    for (int ip = 0; ip < 8; ++ip) {
        double g[8][3];
        double det = 0.0;
        if (!config_gradients(coords0, kGpXi[ip], kGpEta[ip], kGpZeta[ip],
                              g, det)) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Geometry,
                element::Configuration::Reference,
                "C3D8 hyperelastic reference integration-point Jacobian is invalid");
            return result;
        }
        det0[ip] = det;
        vol0 += det;
        for (int A = 0; A < 8; ++A) {
            for (int i = 0; i < 3; ++i) g0[ip][A][i] = g[A][i];
        }
    }
    if (!(std::isfinite(vol0) && vol0 > 0.0)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Geometry,
            element::Configuration::Reference,
            "C3D8 hyperelastic reference volume is not finite and positive");
        return result;
    }

    // 3) 终点构形几何: q_i = detJ_end, V, 体积平均梯度 v_A
    ConfigGeom geom_end;
    if (!build_config_geom(x_end, geom_end)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Geometry,
            element::Configuration::TrialEndpoint,
            "C3D8 hyperelastic trial endpoint integration-point Jacobian is invalid");
        return result;
    }
    double vol_end = 0.0;
    double v[8][3] = {};
    for (int ip = 0; ip < 8; ++ip) {
        vol_end += geom_end.det[ip];
        for (int A = 0; A < 8; ++A) {
            for (int i = 0; i < 3; ++i) {
                v[A][i] += geom_end.det[ip] * geom_end.grad[ip][A][i];
            }
        }
    }
    if (!(std::isfinite(vol_end) && vol_end > 0.0)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "C3D8 hyperelastic trial endpoint volume is not finite and positive");
        return result;
    }
    for (int A = 0; A < 8; ++A) {
        for (int i = 0; i < 3; ++i) v[A][i] /= vol_end;
    }
    const double j_bar = vol_end / vol0;
    if (!(std::isfinite(j_bar) && j_bar > 0.0)) {
        result.evaluation_failure = element::make_formula_failure(
            element::ElementFailureKind::Kinematics,
            element::Configuration::TrialEndpoint,
            "C3D8 hyperelastic volume ratio is not finite and positive");
        return result;
    }

    // 4) 逐积分点 F_i / J_i / F_bar_i、材料响应与内力
    static const char* const kBadIpJ[8] = {
        "C3D8 hyperelastic integration point 1 has non-positive det F",
        "C3D8 hyperelastic integration point 2 has non-positive det F",
        "C3D8 hyperelastic integration point 3 has non-positive det F",
        "C3D8 hyperelastic integration point 4 has non-positive det F",
        "C3D8 hyperelastic integration point 5 has non-positive det F",
        "C3D8 hyperelastic integration point 6 has non-positive det F",
        "C3D8 hyperelastic integration point 7 has non-positive det F",
        "C3D8 hyperelastic integration point 8 has non-positive det F",
    };
    static const char* const kMaterialIp[8] = {
        "C3D8 hyperelastic material evaluation failed at integration point 1",
        "C3D8 hyperelastic material evaluation failed at integration point 2",
        "C3D8 hyperelastic material evaluation failed at integration point 3",
        "C3D8 hyperelastic material evaluation failed at integration point 4",
        "C3D8 hyperelastic material evaluation failed at integration point 5",
        "C3D8 hyperelastic material evaluation failed at integration point 6",
        "C3D8 hyperelastic material evaluation failed at integration point 7",
        "C3D8 hyperelastic material evaluation failed at integration point 8",
    };
    static const char* const kLogStrainIp[8] = {
        "C3D8 hyperelastic log-strain eigen decomposition failed at integration point 1",
        "C3D8 hyperelastic log-strain eigen decomposition failed at integration point 2",
        "C3D8 hyperelastic log-strain eigen decomposition failed at integration point 3",
        "C3D8 hyperelastic log-strain eigen decomposition failed at integration point 4",
        "C3D8 hyperelastic log-strain eigen decomposition failed at integration point 5",
        "C3D8 hyperelastic log-strain eigen decomposition failed at integration point 6",
        "C3D8 hyperelastic log-strain eigen decomposition failed at integration point 7",
        "C3D8 hyperelastic log-strain eigen decomposition failed at integration point 8",
    };

    std::array<Matrix3d, 8> sigma{};
    std::array<Matrix3d, 8> f_bar{};
    std::array<Mat6, 8> dmat{};
    double f_int[24] = {};
    const double stab_alpha = material.stabilization_coefficient();

    for (int ip = 0; ip < 8; ++ip) {
        Matrix3d F = Matrix3d::Identity();
        for (int A = 0; A < 8; ++A) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    F(a, b) += u_trial[3 * A + a] * g0[ip][A][b];
                }
            }
        }
        const double j_i = F.determinant();
        if (!(std::isfinite(j_i) && j_i > 0.0)) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, ip_reason(kBadIpJ, ip));
            return result;
        }
        const Matrix3d Fbar = std::cbrt(j_bar / j_i) * F;

        Matrix3d cur_sigma;
        Mat6 cur_dmat = Mat6::Zero();
        const char* reason = nullptr;
        if (!material.evaluate(Fbar, j_bar, need_tangent, cur_sigma, cur_dmat,
                               reason)) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Material,
                element::Configuration::TrialEndpoint,
                reason != nullptr ? reason : ip_reason(kMaterialIp, ip));
            return result;
        }
        if (!cur_sigma.allFinite() ||
            (need_tangent && !cur_dmat.allFinite())) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Material,
                element::Configuration::TrialEndpoint, ip_reason(kMaterialIp, ip));
            return result;
        }
        sigma[static_cast<size_t>(ip)] = cur_sigma;
        f_bar[static_cast<size_t>(ip)] = Fbar;
        if (need_tangent) dmat[static_cast<size_t>(ip)] = cur_dmat;

        const double w = det0[ip] * j_bar;  // q_i^0 * J_bar
        const double rho = geom_end.det[ip] / w;  // J_i / J_bar
        const double stab_r = rho * rho - 1.0;
        for (int A = 0; A < 8; ++A) {
            const Eigen::Map<const Eigen::Vector3d> g(geom_end.grad[ip][A]);
            const Eigen::Map<const Eigen::Vector3d> va(v[A]);
            const Eigen::Vector3d f =
                ld::internal_force(cur_sigma, g, va, w);
            const Eigen::Vector3d f_stab =
                (stab_alpha * det0[ip] * stab_r) * (g - va);
            for (int a = 0; a < 3; ++a) {
                f_int[3 * A + a] += f(a) + f_stab(a);
            }
        }
    }

    for (int i = 0; i < 24; ++i) result.f_int[i] = f_int[i];

    // 5) 一致切线: 逐点材料项 + 偏应力几何项, 压力项汇总后一次装配
    if (need_tangent) {
        Mat24 ke = Mat24::Zero();
        double pressure_sum = 0.0;
        double stab_r_sum = 0.0;
        for (int ip = 0; ip < 8; ++ip) {
            const double w = det0[ip] * j_bar;
            const Matrix3d& sig = sigma[static_cast<size_t>(ip)];
            const double p = (sig(0, 0) + sig(1, 1) + sig(2, 2)) / 3.0;
            const Matrix3d s = sig - p * Matrix3d::Identity();
            pressure_sum += w * p;
            const double rho = geom_end.det[ip] / w;  // J_i / J_bar
            const double stab_r = rho * rho - 1.0;
            stab_r_sum += det0[ip] * stab_r;
            const Mat6& d = dmat[static_cast<size_t>(ip)];
            for (int A = 0; A < 8; ++A) {
                const Eigen::Map<const Eigen::Vector3d> ga(geom_end.grad[ip][A]);
                const Eigen::Map<const Eigen::Vector3d> va(v[A]);
                for (int B = 0; B < 8; ++B) {
                    const Eigen::Map<const Eigen::Vector3d> gb(geom_end.grad[ip][B]);
                    const Eigen::Map<const Eigen::Vector3d> vb(v[B]);
                    ke.block<3, 3>(3 * A, 3 * B) +=
                        ld::material_tangent_block(ga, va, gb, vb, d, w)
                        + ld::geometric_tangent_block(ga, gb, s, w);
                    if (stab_alpha != 0.0) {
                        // dΔf_{iA} = α q0_i [2ρ_i² (g_iA−v_A)(g_iB−v_B)ᵀ
                        //                   − r_i g_iB g_iAᵀ] δu_B
                        const double q0 = det0[ip];
                        ke.block<3, 3>(3 * A, 3 * B) +=
                            stab_alpha * q0
                            * (2.0 * rho * rho * (ga - va) * (gb - vb).transpose()
                               - stab_r * gb * ga.transpose());
                    }
                }
            }
        }
        // 压力项: (Σ w p) · L_AB, L_AB = H_V/V − v_A v_Bᵀ,
        // H_V = ∂²V/∂x_A∂x_B 使用真实终点积分权重 detJ_end。
        for (int A = 0; A < 8; ++A) {
            for (int B = 0; B < 8; ++B) {
                Matrix3d l_ab;
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        double hess = 0.0;
                        for (int ip = 0; ip < 8; ++ip) {
                            hess += geom_end.det[ip]
                                * (geom_end.grad[ip][A][i] * geom_end.grad[ip][B][j]
                                   - geom_end.grad[ip][A][j] * geom_end.grad[ip][B][i]);
                        }
                        l_ab(i, j) = hess / vol_end - v[A][i] * v[B][j];
                    }
                }
                ke.block<3, 3>(3 * A, 3 * B) +=
                    ld::pressure_tangent_block(pressure_sum, l_ab)
                    - (stab_alpha * stab_r_sum) * l_ab;
            }
        }
        for (int r = 0; r < 24; ++r) {
            for (int c = 0; c < 24; ++c) {
                result.ke[r * 24 + c] = ke(r, c);
            }
        }
        result.tangent_valid = true;
    }

    // 6) trial 状态: 全部成功后写入 (逐 IP Cauchy 应力 / LE, 单元 EVOL = V)
    for (int ip = 0; ip < 8; ++ip) {
        const Matrix3d& sig = sigma[static_cast<size_t>(ip)];
        result.trial.stress[ip][0] = sig(0, 0);
        result.trial.stress[ip][1] = sig(1, 1);
        result.trial.stress[ip][2] = sig(2, 2);
        result.trial.stress[ip][3] = sig(0, 1);
        result.trial.stress[ip][4] = sig(1, 2);
        result.trial.stress[ip][5] = sig(0, 2);

        if (!spatial_log_strain(f_bar[static_cast<size_t>(ip)],
                                result.trial.le_strain[ip])) {
            result.evaluation_failure = element::make_formula_failure(
                element::ElementFailureKind::Kinematics,
                element::Configuration::TrialEndpoint, ip_reason(kLogStrainIp, ip));
            return result;
        }
    }
    result.trial.evol = vol_end;
    result.trial.initialized = true;
    result.eval_ok = true;
    return result;
}

}  // namespace

C3D8HyperElementResult compute_c3d8_hyperelastic_element(
    const double* coords0, const double* u_trial,
    const Component::ReducedPolynomialParams& params, bool need_tangent) {
    RpolyAdapter material{mat102_rpoly::make_scalars(params)};
    return compute_element(coords0, u_trial, material, need_tangent);
}

C3D8HyperElementResult compute_c3d8_hyperfoam_element(
    const double* coords0, const double* u_trial,
    const Component::HyperfoamParams& params, bool need_tangent) {
    HyperfoamAdapter material{params};
    return compute_element(coords0, u_trial, material, need_tangent);
}

}  // namespace c3d8_hyper
