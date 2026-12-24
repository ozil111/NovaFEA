// SPDX-License-Identifier: MPL-2.0
#include <gtest/gtest.h>
#include "element/c3d8i/C3D8ILargeDeformation.h"

#include <algorithm>
#include <cmath>

namespace {
// 单位立方体，Abaqus 六面体节点编号 (与核内 kXiNode/kEtaNode/kZetaNode 一致)
constexpr double x[24] = {0,0,0, 1,0,0, 1,1,0, 0,1,0,
                          0,0,1, 1,0,1, 1,1,1, 0,1,1};
constexpr double zero[24] = {};

// 非零已提交状态: 逐 IP Cauchy 应力 + 累计变形梯度取单位阵。
Component::C3D8ILGState committed_state(double scale) {
    Component::C3D8ILGState s;
    s.initialized = true;
    for (int ip = 0; ip < 8; ++ip) {
        s.stress[ip][0] = scale * 1000.0;
        s.stress[ip][1] = scale * -500.0;
        s.stress[ip][2] = scale * 250.0;
        s.stress[ip][3] = scale * 300.0;
        s.stress[ip][4] = scale * -120.0;
        s.stress[ip][5] = scale * 80.0;
        for (int r = 0; r < 3; ++r) {
            s.fbar[ip][3 * r + r] = 1.0;
        }
    }
    return s;
}

// 非零已提交位移 (x 方向拉伸 + 轻微剪切)
constexpr double u_n[24] = {
    0.0, 0.0, 0.0,   1.0e-3, 1.0e-4, 0.0,
    1.0e-3, 1.0e-4, 0.0,   0.0, 0.0, 0.0,
    0.0, 0.0, 2.0e-4,   1.0e-3, 1.0e-4, 2.0e-4,
    1.0e-3, 1.0e-4, 2.0e-4,   0.0, 0.0, 2.0e-4};

TEST(C3D8ILG, StressFreeTangentIsSymmetric) {
    const auto r = c3d8i_lg::compute_c3d8i_lg_element(x, zero, zero, {}, 21e6, .3, true);
    ASSERT_TRUE(r.eval_ok && r.tangent_valid);
    for (int i = 0; i < 24; ++i) {
        for (int j = 0; j < i; ++j) {
            EXPECT_DOUBLE_EQ(r.ke[24 * i + j], r.ke[24 * j + i]);
        }
    }
}

// 几何应力来源切换的判别测试 (element::GeometryStressSource)。
// 单增量首次求解时 σ_rot = σ_trial = 0, 无法区分两种来源; 这里用非零已提交
// 应力 + 非零增量位移构造第二增量首次求解的等价状态。
TEST(C3D8ILG, GeometryStressSourceSwitchesOnlyGeometricTangent) {
    double u_trial[24];
    for (int i = 0; i < 24; ++i) u_trial[i] = 1.5 * u_n[i];

    const auto trial = c3d8i_lg::compute_c3d8i_lg_element(
        x, u_trial, u_n, committed_state(1.0), 21e6, .3, true,
        c3d8i_lg::GeometryStressSource::TrialStress);
    const auto rotated = c3d8i_lg::compute_c3d8i_lg_element(
        x, u_trial, u_n, committed_state(1.0), 21e6, .3, true,
        c3d8i_lg::GeometryStressSource::RotatedCommittedStress);
    ASSERT_TRUE(trial.eval_ok && trial.tangent_valid);
    ASSERT_TRUE(rotated.eval_ok && rotated.tangent_valid);

    // 内力与 trial 状态始终取完整试算应力, 与几何切线的应力来源无关。
    for (int i = 0; i < 24; ++i) {
        EXPECT_DOUBLE_EQ(trial.f_int[i], rotated.f_int[i]);
    }
    for (int ip = 0; ip < 8; ++ip) {
        for (int c = 0; c < 6; ++c) {
            EXPECT_DOUBLE_EQ(trial.trial.stress[ip][c], rotated.trial.stress[ip][c]);
        }
    }

    // 几何切线随来源变化 (压力项与偏应力项同时使用选中的应力, 且在 Schur
    // 凝聚之前选取)。
    double max_abs = 0.0;
    double max_diff = 0.0;
    for (int i = 0; i < 24 * 24; ++i) {
        max_abs = std::max(max_abs, std::abs(trial.ke[i]));
        max_diff = std::max(max_diff, std::abs(trial.ke[i] - rotated.ke[i]));
    }
    EXPECT_GT(max_diff, 1.0e-6 * max_abs);
}

TEST(C3D8ILG, DefaultGeometryStressSourceIsTrialStress) {
    double u_trial[24];
    for (int i = 0; i < 24; ++i) u_trial[i] = 1.5 * u_n[i];

    const auto trial = c3d8i_lg::compute_c3d8i_lg_element(
        x, u_trial, u_n, committed_state(1.0), 21e6, .3, true,
        c3d8i_lg::GeometryStressSource::TrialStress);
    const auto defaulted = c3d8i_lg::compute_c3d8i_lg_element(
        x, u_trial, u_n, committed_state(1.0), 21e6, .3, true);
    ASSERT_TRUE(trial.eval_ok && trial.tangent_valid);
    ASSERT_TRUE(defaulted.eval_ok && defaulted.tangent_valid);
    for (int i = 0; i < 24 * 24; ++i) {
        EXPECT_DOUBLE_EQ(trial.ke[i], defaulted.ke[i]) << i;
    }
}
}  // namespace
