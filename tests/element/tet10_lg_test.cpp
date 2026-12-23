// SPDX-License-Identifier: MPL-2.0
#include <gtest/gtest.h>
#include "element/tet10/Tet10LargeDeformation.h"

#include <algorithm>
#include <cmath>

namespace {
constexpr double x[30] = {0,0,0, 1,0,0, 0,1,0, 0,0,1,
                          .5,0,0, .5,.5,0, 0,.5,0, 0,0,.5, .5,0,.5, 0,.5,.5};
constexpr double zero[30] = {};

TEST(Tet10LG, StressFreeTangent) {
    const auto r = tet10_lg::compute_tet10_lg_element(x, zero, zero, {}, 21e6, .3, true);
    ASSERT_TRUE(r.eval_ok && r.tangent_valid);
    // N8 = 4(1-x-y-z)z. Integral of grad(N8)^2 by axis = (4,4,4)/15.
    const double mu = 21e6 / 2.6;
    const double lambda = 1.5 * mu;
    for (int i : {21, 22}) {
        EXPECT_NEAR(r.ke[30*i+i], (4*lambda + 16*mu)/15, 5e-8);
    }
}

TEST(Tet10LG, FirstUpdatedTangent) {
    // abaqus-research base 375a1ea6, evidence/2026-12-21-tet10-fx-solve/events.jsonl
    // First solve output in node order, then second solve input restricted to free DOFs.
    constexpr double u[30] = {0,0,0, 0,0,0, 0,0,0,
        0.0045896654827122605, 0.000722091786567134, 0.0011316597435434355,
        0,0,0, 0,0,0, 0,0,0,
        0.0012667389079525624, 1.0956595027391245e-05, 0.0008135271807838181,
        0.0011224770734252411, 0.0004575682780486829, -0.00024769730901210053,
        0.0006816045592278211, 7.304396684927627e-05, 0.0002829149358858591};
    const auto r = tet10_lg::compute_tet10_lg_element(x, u, zero, {}, 21e6, .3, true);
    ASSERT_TRUE(r.eval_ok && r.tangent_valid);
    EXPECT_NEAR(r.ke[30*23+23], 11790355.323290981, 5e-8);
    EXPECT_NEAR(r.ke[30*23+21], 2659916.1352100414, 5e-8);
    for (int i=0; i<30; ++i)
        for (int j=0; j<i; ++j)
            EXPECT_DOUBLE_EQ(r.ke[30*i+j], r.ke[30*j+i]);
}

// 几何应力来源切换的判别测试 (element::GeometryStressSource)。
// 单增量首次求解时 σ_rot = σ_trial = 0, 无法区分两种来源; 这里用非零已提交
// 应力 + 非零增量位移构造第二增量首次求解的等价状态。
Component::C3D10LGState committed_state(double scale) {
    Component::C3D10LGState s;
    s.initialized = true;
    for (int ip = 0; ip < 4; ++ip) {
        s.stress[ip][0] = scale * 1000.0;
        s.stress[ip][1] = scale * -500.0;
        s.stress[ip][2] = scale * 250.0;
        s.stress[ip][3] = scale * 300.0;
        s.stress[ip][4] = scale * -120.0;
        s.stress[ip][5] = scale * 80.0;
    }
    return s;
}

TEST(Tet10LG, GeometryStressSourceSwitchesOnlyGeometricTangent) {
    // 已提交构形与本增量位移均非零: σ_rot = dR σₙ dRᵀ ≠ σ_trial。
    constexpr double u_n[30] = {0,0,0, 0,0,0, 0,0,0,
        0.0045896654827122605, 0.000722091786567134, 0.0011316597435434355,
        0,0,0, 0,0,0, 0,0,0,
        0.0012667389079525624, 1.0956595027391245e-05, 0.0008135271807838181,
        0.0011224770734252411, 0.0004575682780486829, -0.00024769730901210053,
        0.0006816045592278211, 7.304396684927627e-05, 0.0002829149358858591};
    double u_trial[30];
    for (int i = 0; i < 30; ++i) u_trial[i] = 1.5 * u_n[i];

    const auto trial = tet10_lg::compute_tet10_lg_element(
        x, u_trial, u_n, committed_state(1.0), 21e6, .3, true,
        tet10_lg::GeometryStressSource::TrialStress);
    const auto rotated = tet10_lg::compute_tet10_lg_element(
        x, u_trial, u_n, committed_state(1.0), 21e6, .3, true,
        tet10_lg::GeometryStressSource::RotatedCommittedStress);
    ASSERT_TRUE(trial.eval_ok && trial.tangent_valid);
    ASSERT_TRUE(rotated.eval_ok && rotated.tangent_valid);

    // 内力与 trial 状态始终取完整试算应力, 与几何切线的应力来源无关。
    for (int i = 0; i < 30; ++i) {
        EXPECT_DOUBLE_EQ(trial.f_int[i], rotated.f_int[i]);
    }
    for (int ip = 0; ip < 4; ++ip) {
        for (int c = 0; c < 6; ++c) {
            EXPECT_DOUBLE_EQ(trial.trial.stress[ip][c], rotated.trial.stress[ip][c]);
        }
    }

    // 几何切线随来源变化 (压力项与偏应力项同时使用选中的应力)。
    double max_abs = 0.0;
    double max_diff = 0.0;
    for (int i = 0; i < 30 * 30; ++i) {
        max_abs = std::max(max_abs, std::abs(trial.ke[i]));
        max_diff = std::max(max_diff, std::abs(trial.ke[i] - rotated.ke[i]));
    }
    EXPECT_GT(max_diff, 1.0e-6 * max_abs);

    // 两种来源之差 = 几何项对 (C:de) 的贡献, 与已提交应力 σₙ 无关:
    // 几何块对选中应力线性, σ_trial − σ_rot = C:de 不含 σₙ。
    const auto trial2 = tet10_lg::compute_tet10_lg_element(
        x, u_trial, u_n, committed_state(2.0), 21e6, .3, true,
        tet10_lg::GeometryStressSource::TrialStress);
    const auto rotated2 = tet10_lg::compute_tet10_lg_element(
        x, u_trial, u_n, committed_state(2.0), 21e6, .3, true,
        tet10_lg::GeometryStressSource::RotatedCommittedStress);
    ASSERT_TRUE(trial2.eval_ok && trial2.tangent_valid);
    ASSERT_TRUE(rotated2.eval_ok && rotated2.tangent_valid);
    for (int i = 0; i < 30 * 30; ++i) {
        EXPECT_NEAR(trial.ke[i] - rotated.ke[i],
                    trial2.ke[i] - rotated2.ke[i], 1.0e-9 * max_abs) << i;
    }
}

TEST(Tet10LG, GeometryStressSourcesCoincideWithoutElasticIncrement) {
    // de = 0 (u_trial = u_n) 时 σ_trial = σ_rot = σₙ, 两种来源必须给出同一
    // 切线; 默认参数保持 TrialStress。
    constexpr double u_n[30] = {0,0,0, 0,0,0, 0,0,0,
        0.0045896654827122605, 0.000722091786567134, 0.0011316597435434355,
        0,0,0, 0,0,0, 0,0,0,
        0.0012667389079525624, 1.0956595027391245e-05, 0.0008135271807838181,
        0.0011224770734252411, 0.0004575682780486829, -0.00024769730901210053,
        0.0006816045592278211, 7.304396684927627e-05, 0.0002829149358858591};
    const auto trial = tet10_lg::compute_tet10_lg_element(
        x, u_n, u_n, committed_state(1.0), 21e6, .3, true,
        tet10_lg::GeometryStressSource::TrialStress);
    const auto rotated = tet10_lg::compute_tet10_lg_element(
        x, u_n, u_n, committed_state(1.0), 21e6, .3, true,
        tet10_lg::GeometryStressSource::RotatedCommittedStress);
    const auto defaulted = tet10_lg::compute_tet10_lg_element(
        x, u_n, u_n, committed_state(1.0), 21e6, .3, true);
    ASSERT_TRUE(trial.eval_ok && trial.tangent_valid);
    ASSERT_TRUE(rotated.eval_ok && rotated.tangent_valid);
    ASSERT_TRUE(defaulted.eval_ok && defaulted.tangent_valid);
    for (int i = 0; i < 30 * 30; ++i) {
        EXPECT_NEAR(trial.ke[i], rotated.ke[i], 1.0e-9 * std::abs(trial.ke[i])) << i;
        EXPECT_DOUBLE_EQ(trial.ke[i], defaulted.ke[i]) << i;
    }
}
}  // namespace
