// tests/element/c3d8_hyperelastic_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
//
// C3D8 全积分超弹单元一致性单元测试（首期红灯注册）。
// 覆盖 Obsidian novafea2026122901_c3d8单元对超弹材料支持.md 第 4 节:
//   - 规则单元均匀拉伸；
//   - V201 非均匀等体积剪切（8 积分点独立响应）；
//   - V202 非均匀体积变化（Fbar 修正与 LE 迹）；
//   - V205 Warp 复合变形（非等权体积平均）；
//   - 较大体积模量下的复合变形；
//   - 切线对称性、刚体平移零模态、内力与应变能一阶导数一致。
// 每种材料均覆盖 Reduced Polynomial N=1 与 Hyperfoam N=1。
// 当前内核入口为未实现桩，测试按 TDD 预期失败（红灯）。

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "components/material_components.h"
#include "element/c3d8/C3D8Hyperelastic.h"
#include "element/hex8/Hex8Geometry.h"
#include "material/hyperfoam/HyperfoamKernel.h"
#include "material/mat102/ReducedPolynomialKernel.h"

namespace {

using Eigen::Matrix3d;
using Mat24 = Eigen::Matrix<double, 24, 24>;
using Vec24 = Eigen::Matrix<double, 24, 1>;
using Dofs = std::array<double, 24>;
namespace hex8 = element::hex8;

// Abaqus 六面体节点顺序，单位立方体 [0,1]^3。
constexpr double kCube[24] = {
    0.0, 0.0, 0.0,  1.0, 0.0, 0.0,  1.0, 1.0, 0.0,  0.0, 1.0, 0.0,
    0.0, 0.0, 1.0,  1.0, 0.0, 1.0,  1.0, 1.0, 1.0,  0.0, 1.0, 1.0,
};

// Warp 参考构形：节点 7 移至 (1.15,1,1)。
constexpr double kWarpCube[24] = {
    0.0, 0.0, 0.0,  1.0, 0.0, 0.0,  1.0, 1.0, 0.0,  0.0, 1.0, 0.0,
    0.0, 0.0, 1.0,  1.0, 0.0, 1.0,  1.15, 1.0, 1.0,  0.0, 1.0, 1.0,
};

Component::ReducedPolynomialParams rp_params() {
    Component::ReducedPolynomialParams p;
    p.c_i0 = {0.457};
    p.d_i = {0.022};
    return p;
}

Component::ReducedPolynomialParams rp_high_bulk_params() {
    Component::ReducedPolynomialParams p;
    p.c_i0 = {0.457};
    p.d_i = {1.0e-6};
    return p;
}

Component::HyperfoamParams hf_params() {
    Component::HyperfoamParams p;
    p.terms.push_back(Component::HyperfoamTerm{1.0, 2.0, 0.2});
    return p;
}

Component::HyperfoamParams hf_high_bulk_params() {
    Component::HyperfoamParams p;
    p.terms.push_back(Component::HyperfoamTerm{1.0, 2.0, 0.45});
    return p;
}

template <typename Field>
Dofs nodal_displacement(const double* coords, Field field) {
    Dofs u{};
    for (int a = 0; a < 8; ++a) {
        const Eigen::Vector3d X(coords[3 * a], coords[3 * a + 1], coords[3 * a + 2]);
        const Eigen::Vector3d ua = field(X);
        u[3 * a] = ua.x();
        u[3 * a + 1] = ua.y();
        u[3 * a + 2] = ua.z();
    }
    return u;
}

Dofs uniform_stretch_u(const double* coords) {
    // 规则单元均匀拉伸 F = diag(1.5, 0.8, 0.8)。
    return nodal_displacement(coords, [](const Eigen::Vector3d& X) {
        return Eigen::Vector3d(0.5 * X.x(), -0.2 * X.y(), -0.2 * X.z());
    });
}

Dofs nonuniform_isochoric_u(const double* coords) {
    // V201: u_x = 0.5 Y Z, u_y = u_z = 0 -> J_i = Jbar = 1.
    return nodal_displacement(coords, [](const Eigen::Vector3d& X) {
        return Eigen::Vector3d(0.5 * X.y() * X.z(), 0.0, 0.0);
    });
}

Dofs nonuniform_volumetric_u(const double* coords) {
    // V202: u_x = 0.4 X Z, u_y = u_z = 0 -> J_i = 1 + 0.4 Z_i, Jbar = 1.2.
    return nodal_displacement(coords, [](const Eigen::Vector3d& X) {
        return Eigen::Vector3d(0.4 * X.x() * X.z(), 0.0, 0.0);
    });
}

Dofs warp_combined_u(const double* coords) {
    // V205: nonuniform composite field on the warped reference cube.
    return nodal_displacement(coords, [](const Eigen::Vector3d& X) {
        return Eigen::Vector3d(
            0.4 * X.x() * X.z() + 0.5 * X.y() * X.z(),
            -0.1 * X.x() * X.z(),
            0.0);
    });
}

struct ElementKinematics {
    double v0 = 0.0;
    double v = 0.0;
    double j_bar = 0.0;
    double weight[8] = {};
    Matrix3d f[8];
    double j[8] = {};
    Matrix3d f_bar[8];
};

ElementKinematics element_kinematics(const double* coords, const Dofs& u) {
    ElementKinematics out;
    for (int ip = 0; ip < 8; ++ip) {
        double dxi[8], deta[8], dzeta[8];
        hex8::shape_derivatives(hex8::kGpXi[ip], hex8::kGpEta[ip], hex8::kGpZeta[ip],
                                dxi, deta, dzeta);
        Matrix3d j0 = Matrix3d::Zero();
        Eigen::Matrix<double, 8, 3> dN;
        for (int a = 0; a < 8; ++a) {
            const Eigen::Vector3d X(coords[3 * a], coords[3 * a + 1], coords[3 * a + 2]);
            j0.col(0) += dxi[a] * X;
            j0.col(1) += deta[a] * X;
            j0.col(2) += dzeta[a] * X;
            dN(a, 0) = dxi[a];
            dN(a, 1) = deta[a];
            dN(a, 2) = dzeta[a];
        }
        const double det_j0 = j0.determinant();
        const Eigen::Matrix<double, 8, 3> grad = dN * j0.inverse();  // row a = dN_a / dX
        Matrix3d f = Matrix3d::Identity();
        for (int a = 0; a < 8; ++a) {
            const Eigen::Vector3d ua(u[3 * a], u[3 * a + 1], u[3 * a + 2]);
            f += ua * grad.row(a);
        }
        out.weight[ip] = det_j0;
        out.v0 += det_j0;
        out.f[ip] = f;
        out.j[ip] = f.determinant();
        out.v += det_j0 * out.j[ip];
    }
    out.j_bar = out.v / out.v0;
    for (int ip = 0; ip < 8; ++ip) {
        const double scale = std::cbrt(out.j_bar / out.j[ip]);
        out.f_bar[ip] = scale * out.f[ip];
    }
    return out;
}

double rp_energy(const ElementKinematics& k,
                 const Component::ReducedPolynomialParams& p) {
    double total = 0.0;
    const double stab_alpha =
        (5.0 / 6.0) * 2.0 * (p.c_i0.empty() ? 0.0 : p.c_i0[0]);
    for (int ip = 0; ip < 8; ++ip) {
        const Matrix3d b = k.f_bar[ip] * k.f_bar[ip].transpose();
        const double i1_bar = std::pow(k.j_bar, -2.0 / 3.0) * b.trace();
        const double x = i1_bar - 3.0;
        double w = 0.0;
        double pow_x = 1.0;
        for (double c : p.c_i0) {
            pow_x *= x;
            w += c * pow_x;
        }
        const double jm1 = k.j_bar - 1.0;
        double pow_j = 1.0;
        for (double d : p.d_i) {
            pow_j *= jm1 * jm1;
            if (d > 0.0) w += pow_j / d;
        }
        // 非均匀体积稳定化势: Ψ = α q0 (½ρ² − ln ρ), ρ = J_i/J_bar。
        const double rho = k.j[ip] / k.j_bar;
        w += stab_alpha * (0.5 * rho * rho - std::log(rho));
        total += k.weight[ip] * w;
    }
    return total;
}

double hf_energy(const ElementKinematics& k,
                 const Component::HyperfoamParams& p) {
    double total = 0.0;
    double g0 = 0.0;
    for (const auto& term : p.terms) g0 += term.mu;
    const double stab_alpha = (5.0 / 6.0) * g0;
    for (int ip = 0; ip < 8; ++ip) {
        const auto result = hyperfoam_mat::evaluate(k.f_bar[ip], p.terms);
        if (!result.ok) return std::numeric_limits<double>::quiet_NaN();
        const double rho = k.j[ip] / k.j_bar;
        const double w =
            result.W + stab_alpha * (0.5 * rho * rho - std::log(rho));
        total += k.weight[ip] * w;
    }
    return total;
}

Matrix3d rp_stress(const Matrix3d& f_bar, double j_bar,
                   const Component::ReducedPolynomialParams& p) {
    const auto scalars = mat102_rpoly::make_scalars(p);
    return mat102_rpoly::spatial_state(f_bar, j_bar, j_bar, j_bar - 1.0, scalars).sigma;
}

Matrix3d hf_stress(const Matrix3d& f_bar,
                   const Component::HyperfoamParams& p) {
    return hyperfoam_mat::evaluate(f_bar, p.terms).sigma;
}

struct MaterialModel {
    std::string name;
    std::function<c3d8_hyper::C3D8HyperElementResult(const double*, const Dofs&, bool)> evaluate;
    std::function<Matrix3d(const Matrix3d&, double)> stress;
    std::function<double(const ElementKinematics&)> energy;
    double tangent_rtol = 1e-6;
};

std::vector<MaterialModel> material_models() {
    const auto rp = rp_params();
    const auto hf = hf_params();
    return {
        {
            "ReducedPolynomial",
            [rp](const double* coords, const Dofs& u, bool tangent) {
                return c3d8_hyper::compute_c3d8_hyperelastic_element(
                    coords, u.data(), rp, tangent);
            },
            [rp](const Matrix3d& f_bar, double j_bar) { return rp_stress(f_bar, j_bar, rp); },
            [rp](const ElementKinematics& k) { return rp_energy(k, rp); },
            1e-6,
        },
        {
            "Hyperfoam",
            [hf](const double* coords, const Dofs& u, bool tangent) {
                return c3d8_hyper::compute_c3d8_hyperfoam_element(
                    coords, u.data(), hf, tangent);
            },
            [hf](const Matrix3d& f_bar, double) { return hf_stress(f_bar, hf); },
            [hf](const ElementKinematics& k) { return hf_energy(k, hf); },
            1e-4,
        },
    };
}

std::vector<MaterialModel> high_bulk_models() {
    const auto rp = rp_high_bulk_params();
    const auto hf = hf_high_bulk_params();
    return {
        {
            "ReducedPolynomialHighBulk",
            [rp](const double* coords, const Dofs& u, bool tangent) {
                return c3d8_hyper::compute_c3d8_hyperelastic_element(
                    coords, u.data(), rp, tangent);
            },
            [rp](const Matrix3d& f_bar, double j_bar) { return rp_stress(f_bar, j_bar, rp); },
            [rp](const ElementKinematics& k) { return rp_energy(k, rp); },
            1e-4,
        },
        {
            "HyperfoamHighBulk",
            [hf](const double* coords, const Dofs& u, bool tangent) {
                return c3d8_hyper::compute_c3d8_hyperfoam_element(
                    coords, u.data(), hf, tangent);
            },
            [hf](const Matrix3d& f_bar, double) { return hf_stress(f_bar, hf); },
            [hf](const ElementKinematics& k) { return hf_energy(k, hf); },
            1e-4,
        },
    };
}

Mat24 tangent_matrix(const double ke[24 * 24]) {
    Mat24 k;
    for (int i = 0; i < 24; ++i) {
        for (int j = 0; j < 24; ++j) k(i, j) = ke[24 * i + j];
    }
    return k;
}

void expect_symmetric(const Mat24& k, double rtol) {
    const double scale = std::max(1.0, k.norm());
    const double asymmetry = (k - k.transpose()).norm();
    EXPECT_LT(asymmetry, rtol * scale) << "relative asymmetry = " << asymmetry / scale;
}

void expect_translation_zero_mode(const Mat24& k, double rtol) {
    Vec24 t;
    for (int a = 0; a < 8; ++a) {
        t(3 * a) = 0.3;
        t(3 * a + 1) = -0.5;
        t(3 * a + 2) = 0.7;
    }
    const double scale = std::max(1.0, k.cwiseAbs().maxCoeff());
    EXPECT_LT((k * t).cwiseAbs().maxCoeff(), rtol * scale)
        << "translation zero mode residual";
}

void expect_stress_near(const double actual[6], const Matrix3d& expected,
                        double rel_tol, const char* case_label, int ip) {
    const double expected_v[6] = {
        expected(0, 0), expected(1, 1), expected(2, 2),
        expected(0, 1), expected(1, 2), expected(0, 2),
    };
    const double scale = std::max(1.0, expected.cwiseAbs().maxCoeff());
    constexpr const char* kComponents[6] = {"11", "22", "33", "12", "23", "13"};
    for (int c = 0; c < 6; ++c) {
        EXPECT_NEAR(actual[c], expected_v[c], rel_tol * scale)
            << case_label << " IP " << ip + 1 << " S" << kComponents[c];
    }
}

double tangent_relative_error(const MaterialModel& model, const double* coords,
                              const Dofs& u, double step) {
    const auto base = model.evaluate(coords, u, true);
    if (!base.eval_ok) {
        ADD_FAILURE() << model.name << ": element evaluation failed";
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (!base.tangent_valid) {
        ADD_FAILURE() << model.name << ": tangent not valid";
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Mat24 k = tangent_matrix(base.ke);
    Mat24 k_fd;
    for (int col = 0; col < 24; ++col) {
        Dofs up = u;
        Dofs um = u;
        up[col] += step;
        um[col] -= step;
        const auto rp = model.evaluate(coords, up, false);
        const auto rm = model.evaluate(coords, um, false);
        if (!rp.eval_ok || !rm.eval_ok) {
            ADD_FAILURE() << model.name << ": perturbed evaluation failed, column " << col;
            return std::numeric_limits<double>::quiet_NaN();
        }
        for (int row = 0; row < 24; ++row) {
            k_fd(row, col) = (rp.f_int[row] - rm.f_int[row]) / (2.0 * step);
        }
    }
    const double denom = k_fd.norm();
    if (!(denom > 0.0)) {
        ADD_FAILURE() << model.name << ": zero finite-difference tangent";
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (k - k_fd).norm() / denom;
}

}  // namespace

TEST(C3D8Hyperelastic, UniformStretchTangentMatchesCentralDifference) {
    for (const auto& model : material_models()) {
        SCOPED_TRACE(model.name);
        const Dofs u = uniform_stretch_u(kCube);
        const auto base = model.evaluate(kCube, u, true);
        ASSERT_TRUE(base.eval_ok);
        ASSERT_TRUE(base.tangent_valid);
        const Mat24 k = tangent_matrix(base.ke);
        expect_symmetric(k, 1e-5);
        expect_translation_zero_mode(k, 1e-8);
        const double error = tangent_relative_error(model, kCube, u, 1e-6);
        ASSERT_TRUE(std::isfinite(error));
        EXPECT_LT(error, model.tangent_rtol) << "relative tangent error " << error;
    }
}

TEST(C3D8Hyperelastic, NonuniformIsochoricKeepsIndependentIntegrationPoints) {
    const Dofs u = nonuniform_isochoric_u(kCube);
    const ElementKinematics k = element_kinematics(kCube, u);
    for (int ip = 0; ip < 8; ++ip) {
        ASSERT_NEAR(k.j[ip], 1.0, 1e-12);
    }
    ASSERT_NEAR(k.j_bar, 1.0, 1e-12);

    for (const auto& model : material_models()) {
        SCOPED_TRACE(model.name);
        const auto result = model.evaluate(kCube, u, true);
        ASSERT_TRUE(result.eval_ok);
        ASSERT_TRUE(result.tangent_valid);
        double min_shear = std::numeric_limits<double>::infinity();
        double max_shear = -std::numeric_limits<double>::infinity();
        for (int ip = 0; ip < 8; ++ip) {
            const Matrix3d expected = model.stress(k.f_bar[ip], k.j_bar);
            expect_stress_near(result.trial.stress[ip], expected, 1e-8, "V201", ip);
            const double trace_le = result.trial.le_strain[ip][0]
                                  + result.trial.le_strain[ip][1]
                                  + result.trial.le_strain[ip][2];
            EXPECT_NEAR(trace_le, 0.0, 1e-10) << "V201 IP " << ip + 1;
            min_shear = std::min(min_shear, result.trial.stress[ip][3]);
            max_shear = std::max(max_shear, result.trial.stress[ip][3]);
        }
        EXPECT_GT(max_shear - min_shear, 1e-4 * std::max(1.0, std::abs(max_shear)))
            << "V201 IP shear stresses must vary independently";
        EXPECT_NEAR(result.trial.evol, 1.0, 1e-12);

        const double error = tangent_relative_error(model, kCube, u, 1e-6);
        ASSERT_TRUE(std::isfinite(error));
        EXPECT_LT(error, model.tangent_rtol) << "relative tangent error " << error;
    }
}

TEST(C3D8Hyperelastic, NonuniformVolumetricUsesVolumeAverageCorrection) {
    const Dofs u = nonuniform_volumetric_u(kCube);
    const ElementKinematics k = element_kinematics(kCube, u);
    const double j_low = 1.0 + 0.2 * (1.0 - hex8::kGauss);
    const double j_high = 1.0 + 0.2 * (1.0 + hex8::kGauss);
    for (int ip = 0; ip < 8; ++ip) {
        const double expected_j = ip < 4 ? j_low : j_high;
        ASSERT_NEAR(k.j[ip], expected_j, 1e-12) << "V202 raw IP J " << ip + 1;
    }
    ASSERT_NEAR(k.j_bar, 1.2, 1e-12);
    const double trace_le_expected = std::log(1.2);

    for (const auto& model : material_models()) {
        SCOPED_TRACE(model.name);
        const auto result = model.evaluate(kCube, u, true);
        ASSERT_TRUE(result.eval_ok);
        ASSERT_TRUE(result.tangent_valid);
        for (int ip = 0; ip < 8; ++ip) {
            const Matrix3d expected = model.stress(k.f_bar[ip], k.j_bar);
            expect_stress_near(result.trial.stress[ip], expected, 1e-8, "V202", ip);
            const double trace_le = result.trial.le_strain[ip][0]
                                  + result.trial.le_strain[ip][1]
                                  + result.trial.le_strain[ip][2];
            EXPECT_NEAR(trace_le, trace_le_expected, 1e-8)
                << "V202 IP " << ip + 1 << " LE trace should use Fbar";
        }
        EXPECT_NEAR(result.trial.evol, 1.2, 1e-12);

        const double error = tangent_relative_error(model, kCube, u, 1e-6);
        ASSERT_TRUE(std::isfinite(error));
        EXPECT_LT(error, model.tangent_rtol) << "relative tangent error " << error;
    }
}

TEST(C3D8Hyperelastic, WarpCombinedTangentMatchesCentralDifference) {
    const Dofs u = warp_combined_u(kWarpCube);
    const ElementKinematics k = element_kinematics(kWarpCube, u);
    ASSERT_NEAR(k.v0, 1.0375, 1e-12);

    for (const auto& model : material_models()) {
        SCOPED_TRACE(model.name);
        const auto result = model.evaluate(kWarpCube, u, true);
        ASSERT_TRUE(result.eval_ok);
        ASSERT_TRUE(result.tangent_valid);
        const Mat24 tangent = tangent_matrix(result.ke);
        expect_symmetric(tangent, 1e-5);
        expect_translation_zero_mode(tangent, 1e-8);
        for (int ip = 0; ip < 8; ++ip) {
            const Matrix3d expected = model.stress(k.f_bar[ip], k.j_bar);
            expect_stress_near(result.trial.stress[ip], expected, 1e-8, "V205", ip);
        }
        EXPECT_NEAR(result.trial.evol, k.v, 1e-12);

        const double error = tangent_relative_error(model, kWarpCube, u, 1e-6);
        ASSERT_TRUE(std::isfinite(error));
        EXPECT_LT(error, model.tangent_rtol) << "relative tangent error " << error;
    }
}

TEST(C3D8Hyperelastic, LargeBulkModulusCombinedTangentMatchesCentralDifference) {
    const Dofs u = warp_combined_u(kWarpCube);
    for (const auto& model : high_bulk_models()) {
        SCOPED_TRACE(model.name);
        const auto result = model.evaluate(kWarpCube, u, true);
        ASSERT_TRUE(result.eval_ok);
        ASSERT_TRUE(result.tangent_valid);
        expect_symmetric(tangent_matrix(result.ke), 1e-4);
        const double error = tangent_relative_error(model, kWarpCube, u, 1e-6);
        ASSERT_TRUE(std::isfinite(error));
        EXPECT_LT(error, model.tangent_rtol) << "relative tangent error " << error;
    }
}

TEST(C3D8Hyperelastic, InternalForceMatchesStrainEnergyDerivative) {
    const Dofs u = nonuniform_volumetric_u(kCube);
    const Dofs du = {
        0.03, -0.02, 0.01, -0.04, 0.02, 0.05,
        0.01, 0.03, -0.02, 0.02, -0.01, 0.04,
        -0.02, 0.01, 0.03, 0.04, -0.03, 0.02,
        0.01, -0.04, 0.02, -0.03, 0.02, 0.01,
    };
    const double h = 1e-6;
    for (const auto& model : material_models()) {
        SCOPED_TRACE(model.name);
        const auto result = model.evaluate(kCube, u, false);
        ASSERT_TRUE(result.eval_ok);
        double f_dot_du = 0.0;
        for (int i = 0; i < 24; ++i) f_dot_du += result.f_int[i] * du[i];

        Dofs up = u;
        Dofs um = u;
        for (int i = 0; i < 24; ++i) {
            up[i] += h * du[i];
            um[i] -= h * du[i];
        }
        const double e_plus = model.energy(element_kinematics(kCube, up));
        const double e_minus = model.energy(element_kinematics(kCube, um));
        ASSERT_TRUE(std::isfinite(e_plus) && std::isfinite(e_minus));
        const double fd = (e_plus - e_minus) / (2.0 * h);
        EXPECT_NEAR(fd, f_dot_du, 1e-5 * std::max(1.0, std::abs(f_dot_du)))
            << "energy derivative " << fd << " vs f_int . du " << f_dot_du;
    }
}

TEST(C3D8Hyperelastic, V302FixedTrialForceMatchesAbaqusReference) {
    // V302 RP Warp 压缩：增量 1 首次修正后的固定试位移（Abaqus 2019x）。
    // 参考正内力取自 abaqus-research evidence/2026-12-30-v302-rp 的 elncrw RHS 反号。
    Component::ReducedPolynomialParams p;
    p.c_i0 = {4038461.5384615385};
    p.d_i = {1.1428571428571431e-7};
    const Dofs u = {
        0.0, 0.0, 0.0,
        -0.05, 0.0, 0.0,
        -0.05, 0.014331766706708342, 0.0,
        0.0, 0.0149532001558782, 0.0,
        0.0, 0.0, 0.0149532001558782,
        -0.05, 0.0, 0.01433176670670836,
        -0.05, 0.013142308004549696, 0.013142308004549672,
        0.0, 0.015295513750063494, 0.015295513750063485,
    };
    const double ref[24] = {
        274637.7632541414, 1210.8287263348675, 1210.8287263348486,
        -279929.2635792555, 9301.42449552337, 9301.424495523364,
        -273609.1135419907, -3354.202752534253, 8380.477855042276,
        269597.7515279856, -4092.2448144768614, -3922.876977446218,
        269597.7515279856, -3922.8769774462326, -4092.2448144768646,
        -273609.11354199075, 8380.477855042265, -3354.2027525342282,
        -250847.55229320866, -3140.573482218811, -3140.5734822188338,
        264161.7766463329, -4382.833050224332, -4382.833050224325,
    };
    const auto result = c3d8_hyper::compute_c3d8_hyperelastic_element(
        kWarpCube, u.data(), p, true);
    ASSERT_TRUE(result.eval_ok);
    ASSERT_TRUE(result.tangent_valid);
    double ref_max = 0.0;
    for (double v : ref) ref_max = std::max(ref_max, std::abs(v));
    const double tol = 1e-8 * ref_max;
    for (int i = 0; i < 24; ++i) {
        EXPECT_NEAR(result.f_int[i], ref[i], tol)
            << "V302 trial force component " << i;
    }
    EXPECT_NEAR(result.f_int[7], -3354.202752534253, 1e-6)
        << "node 3 U2 positive internal force";

    MaterialModel model{
        "ReducedPolynomialV302",
        [p](const double* coords, const Dofs& du, bool tangent) {
            return c3d8_hyper::compute_c3d8_hyperelastic_element(
                coords, du.data(), p, tangent);
        },
        [p](const Matrix3d& f_bar, double j_bar) { return rp_stress(f_bar, j_bar, p); },
        [p](const ElementKinematics& k) { return rp_energy(k, p); },
        1e-4,
    };
    const Mat24 tangent = tangent_matrix(result.ke);
    expect_symmetric(tangent, 1e-5);
    const double error = tangent_relative_error(model, kWarpCube, u, 1e-6);
    ASSERT_TRUE(std::isfinite(error));
    EXPECT_LT(error, model.tangent_rtol) << "V302 relative tangent error " << error;
}
