// SPDX-License-Identifier: MPL-2.0
#include <gtest/gtest.h>
#include "element/hex20/Hex20LargeDeformation.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace {

// 单位立方体，Abaqus C3D20 节点编号（与核内 kNodeXi/Eta/Zeta 表一致）。
constexpr double kCube[60] = {
    0, 0, 0,   1, 0, 0,   1, 1, 0,   0, 1, 0,
    0, 0, 1,   1, 0, 1,   1, 1, 1,   0, 1, 1,
    .5, 0, 0,  1, .5, 0,  .5, 1, 0,  0, .5, 0,
    .5, 0, 1,  1, .5, 1,  .5, 1, 1,  0, .5, 1,
    0, 0, .5,  1, 0, .5,  1, 1, .5,  0, 1, .5};

constexpr double kZero[60] = {};

constexpr double kE = 21e6;
constexpr double kNu = 0.3;

double lambda_of(double e, double nu) { return e * nu / (1.0 + nu) / (1.0 - 2.0 * nu); }
double mu_of(double e, double nu) { return e / (2.0 * (1.0 + nu)); }

// 非零已提交状态: 27 个 IP 的 Cauchy 应力。
Component::C3D20LGState committed_state(double scale) {
    Component::C3D20LGState s;
    s.initialized = true;
    for (int ip = 0; ip < 27; ++ip) {
        s.stress[ip][0] = scale * 1000.0;
        s.stress[ip][1] = scale * -500.0;
        s.stress[ip][2] = scale * 250.0;
        s.stress[ip][3] = scale * 300.0;
        s.stress[ip][4] = scale * -120.0;
        s.stress[ip][5] = scale * 80.0;
    }
    return s;
}

// x 方向拉伸 + 轻微剪切的非零位移场 (节点坐标的线性函数, 保持等参一致)。
std::array<double, 60> linear_field(double ax, double ay, double az, double shear) {
    std::array<double, 60> u{};
    for (int A = 0; A < 20; ++A) {
        const double x = kCube[3 * A + 0];
        const double y = kCube[3 * A + 1];
        const double z = kCube[3 * A + 2];
        u[static_cast<std::size_t>(3 * A + 0)] = ax * x + shear * y;
        u[static_cast<std::size_t>(3 * A + 1)] = ay * y;
        u[static_cast<std::size_t>(3 * A + 2)] = az * z;
    }
    return u;
}

TEST(Hex20LG, StressFreeTangentIsSymmetric) {
    const auto r = hex20_lg::compute_hex20_lg_element(kCube, kZero, kZero, {}, kE, kNu, true);
    ASSERT_TRUE(r.geom_ok && r.tangent_valid);
    for (int i = 0; i < 60; ++i) {
        for (int j = 0; j < i; ++j) {
            EXPECT_DOUBLE_EQ(r.ke[60 * i + j], r.ke[60 * j + i]) << i << "," << j;
        }
    }
    // 零位移零应力时几何项为零, 切线退化为参考构形的 BᵀDB, 体积为 1。
    EXPECT_NEAR(r.trial.evol, 1.0, 1.0e-12);
}

// 均匀单轴应变: 逐 IP 运动学与应力更新给出与解析解一致的常量场。
// HW 中点增量在**中点构形**上取增量梯度: Δu = a·X 时
// H = ∂Δu/∂x_mid = a·F_mid⁻¹ = a/(1 + a/2)，因此应变增量是 a/(1+a/2)。
TEST(Hex20LG, UniformUniaxialStrainGivesUniformStress) {
    const double a = 1.0e-3;
    const auto u = linear_field(a, 0.0, 0.0, 0.0);
    const auto r = hex20_lg::compute_hex20_lg_element(kCube, u.data(), kZero, {}, kE, kNu, true);
    ASSERT_TRUE(r.geom_ok && r.tangent_valid);

    const double de = a / (1.0 + 0.5 * a);
    const double lam = lambda_of(kE, kNu);
    const double mu = mu_of(kE, kNu);
    const double s11 = (lam + 2.0 * mu) * de;
    const double s22 = lam * de;
    for (int ip = 0; ip < 27; ++ip) {
        EXPECT_NEAR(r.trial.stress[ip][0], s11, 1.0e-9 * std::abs(s11)) << ip;
        EXPECT_NEAR(r.trial.stress[ip][1], s22, 1.0e-9 * std::abs(s11)) << ip;
        EXPECT_NEAR(r.trial.stress[ip][2], s22, 1.0e-9 * std::abs(s11)) << ip;
        EXPECT_NEAR(r.trial.stress[ip][3], 0.0, 1.0e-9 * std::abs(s11)) << ip;
        EXPECT_NEAR(r.trial.stress[ip][4], 0.0, 1.0e-9 * std::abs(s11)) << ip;
        EXPECT_NEAR(r.trial.stress[ip][5], 0.0, 1.0e-9 * std::abs(s11)) << ip;
        // LE = 0.5 log(FFᵀ), F = I + grad_0(u_trial) = diag(1+a, 1, 1)
        EXPECT_NEAR(r.trial.le_strain[ip][0], std::log(1.0 + a), 1.0e-12) << ip;
        EXPECT_NEAR(r.trial.le_strain[ip][1], 0.0, 1.0e-12) << ip;
        EXPECT_NEAR(r.trial.le_strain[ip][2], 0.0, 1.0e-12) << ip;
    }
    EXPECT_NEAR(r.trial.evol, 1.0 + a, 1.0e-12);
}

// 几何应力来源切换的判别测试 (element::GeometryStressSource)。
// 单增量首次求解时 σ_rot = σ_trial = 0, 无法区分两种来源; 这里用非零已提交
// 应力 + 非零增量位移构造第二增量首次求解的等价状态。
TEST(Hex20LG, GeometryStressSourceSwitchesOnlyGeometricTangent) {
    const auto u_n = linear_field(1.0e-3, -3.0e-4, 2.0e-4, 1.0e-4);
    std::array<double, 60> u_trial{};
    for (std::size_t i = 0; i < u_trial.size(); ++i) u_trial[i] = 1.5 * u_n[i];

    const auto trial = hex20_lg::compute_hex20_lg_element(
        kCube, u_trial.data(), u_n.data(), committed_state(1.0), kE, kNu, true,
        hex20_lg::GeometryStressSource::TrialStress);
    const auto rotated = hex20_lg::compute_hex20_lg_element(
        kCube, u_trial.data(), u_n.data(), committed_state(1.0), kE, kNu, true,
        hex20_lg::GeometryStressSource::RotatedCommittedStress);
    ASSERT_TRUE(trial.geom_ok && trial.tangent_valid);
    ASSERT_TRUE(rotated.geom_ok && rotated.tangent_valid);

    // 内力与 trial 状态始终取完整试算应力, 与几何切线的应力来源无关。
    for (int i = 0; i < 60; ++i) {
        EXPECT_DOUBLE_EQ(trial.f_int[i], rotated.f_int[i]) << i;
    }
    for (int ip = 0; ip < 27; ++ip) {
        for (int c = 0; c < 6; ++c) {
            EXPECT_DOUBLE_EQ(trial.trial.stress[ip][c], rotated.trial.stress[ip][c]);
        }
    }

    // 几何切线随来源变化 (压力项与偏应力项同时使用选中的应力)。
    double max_abs = 0.0;
    double max_diff = 0.0;
    for (int i = 0; i < 60 * 60; ++i) {
        max_abs = std::max(max_abs, std::abs(trial.ke[i]));
        max_diff = std::max(max_diff, std::abs(trial.ke[i] - rotated.ke[i]));
    }
    EXPECT_GT(max_diff, 1.0e-6 * max_abs);

    // 两种来源之差 = 几何项对 (C:de) 的贡献, 与已提交应力 σₙ 无关。
    const auto trial2 = hex20_lg::compute_hex20_lg_element(
        kCube, u_trial.data(), u_n.data(), committed_state(2.0), kE, kNu, true,
        hex20_lg::GeometryStressSource::TrialStress);
    const auto rotated2 = hex20_lg::compute_hex20_lg_element(
        kCube, u_trial.data(), u_n.data(), committed_state(2.0), kE, kNu, true,
        hex20_lg::GeometryStressSource::RotatedCommittedStress);
    ASSERT_TRUE(trial2.geom_ok && trial2.tangent_valid);
    ASSERT_TRUE(rotated2.geom_ok && rotated2.tangent_valid);
    for (int i = 0; i < 60 * 60; ++i) {
        EXPECT_NEAR(trial.ke[i] - rotated.ke[i],
                    trial2.ke[i] - rotated2.ke[i], 1.0e-9 * max_abs) << i;
    }
}

TEST(Hex20LG, GeometryStressSourcesCoincideWithoutElasticIncrement) {
    // de = 0 (u_trial = u_n) 时 σ_trial = σ_rot = σₙ, 两种来源必须给出同一
    // 切线; 默认参数保持 TrialStress。
    const auto u_n = linear_field(1.0e-3, -3.0e-4, 2.0e-4, 1.0e-4);
    const auto trial = hex20_lg::compute_hex20_lg_element(
        kCube, u_n.data(), u_n.data(), committed_state(1.0), kE, kNu, true,
        hex20_lg::GeometryStressSource::TrialStress);
    const auto rotated = hex20_lg::compute_hex20_lg_element(
        kCube, u_n.data(), u_n.data(), committed_state(1.0), kE, kNu, true,
        hex20_lg::GeometryStressSource::RotatedCommittedStress);
    const auto defaulted = hex20_lg::compute_hex20_lg_element(
        kCube, u_n.data(), u_n.data(), committed_state(1.0), kE, kNu, true);
    ASSERT_TRUE(trial.geom_ok && trial.tangent_valid);
    ASSERT_TRUE(rotated.geom_ok && rotated.tangent_valid);
    ASSERT_TRUE(defaulted.geom_ok && defaulted.tangent_valid);
    for (int i = 0; i < 60 * 60; ++i) {
        EXPECT_NEAR(trial.ke[i], rotated.ke[i], 1.0e-9 * std::abs(trial.ke[i])) << i;
        EXPECT_DOUBLE_EQ(trial.ke[i], defaulted.ke[i]) << i;
    }
}

// 几何护栏: 参考构形 Jacobian 非正时不得产出残差或切线 (调用方 cutback)。
TEST(Hex20LG, MirroredReferenceConfigurationIsRejected) {
    std::array<double, 60> mirrored{};
    for (int A = 0; A < 20; ++A) {
        mirrored[static_cast<std::size_t>(3 * A + 0)] = -kCube[3 * A + 0];
        mirrored[static_cast<std::size_t>(3 * A + 1)] = kCube[3 * A + 1];
        mirrored[static_cast<std::size_t>(3 * A + 2)] = kCube[3 * A + 2];
    }
    const auto r = hex20_lg::compute_hex20_lg_element(
        mirrored.data(), kZero, kZero, {}, kE, kNu, true);
    EXPECT_FALSE(r.geom_ok);
    EXPECT_FALSE(r.tangent_valid);
}

}  // namespace
