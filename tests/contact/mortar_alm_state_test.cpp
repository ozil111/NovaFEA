// tests/contact/mortar_alm_state_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFea. All rights reserved.
 */
//
// ALM augmentation state tests for the entt-backed mortar contact layer.
//
// The regression this pins down: alm_augment_mortar must base both the
// multiplier update and the correction measure on the EFFECTIVE multiplier
// (staged trial, else committed) — the same one residual/assembly use. When
// an outer-loop re-solve has converged with a nonzero staged multiplier and
// a (near-)zero gap, a second augmentation must keep that multiplier and
// report a zero correction, instead of silently falling back to the stale
// committed multiplier (which zeroes the contact support and kills the
// next increment's Newton solve).

#include <gtest/gtest.h>

#include <entt/entt.hpp>
#include <Eigen/Dense>

#include "contact/ImplicitMortarContact.h"
#include "contact/ImplicitContact.h"
#include "ContactSurfaceData.h"
#include "contact/ContactPreprocessor.h"
#include "components/mesh_components.h"
#include "DofMap.h"
#include "state/StateManager.h"

namespace {

constexpr double kEref = 200.0;  // e_ref = 200, h = 1  =>  kappa = 200
constexpr double kLambda = 400.0;

// One ALM slave quad over an identical master quad. Faces are CCW viewed
// from +z; the slave sits BELOW the master (penetrating for slave_z < 0).
// The parent tet gives h = 1, so kappa = e_ref = 200.
struct Case {
    entt::registry registry;
    MortarStateCollection states;  // 状态层拥有的历史 (此处由测试直接持有)
    entt::entity slave[4];
    entt::entity master[4];
};

Case make_case(double slave_z) {
    Case c;
    for (int i = 0; i < 4; ++i) {
        c.slave[i] = c.registry.create();
        c.master[i] = c.registry.create();
    }
    const double xy[4][2] = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    for (int i = 0; i < 4; ++i) {
        c.registry.emplace<Component::Position>(c.slave[i], xy[i][0], xy[i][1],
                                                slave_z);
        c.registry.emplace<Component::Position>(c.master[i], xy[i][0],
                                                xy[i][1], 0.0);
    }

    // Parent element (tet, unit volume -> h = 1) for the penalty modulus.
    entt::entity extra = c.registry.create();
    c.registry.emplace<Component::Position>(extra, 0.0, 0.0, 6.0);
    entt::entity elem = c.registry.create();
    c.registry.emplace<Component::Connectivity>(
        elem,
        std::vector<entt::entity>{c.master[0], c.master[1], c.master[2], extra});

    auto& col = c.registry.ctx().emplace<MortarSurfaceCollection>();
    MortarSurfaceData& msd = col.contacts.emplace_back();
    msd.ctid = 0;
    msd.augmented_lagrange = true;
    msd.stiffness_scale = 1.0;
    msd.e_ref = kEref;
    for (int i = 0; i < 4; ++i) {
        msd.slave_nodes.push_back(c.slave[i]);
        msd.slave_node_corners[c.slave[i]] = {{0, i}};
    }
    {
        ContactSurfaceData::Face sf{};
        sf.nodes = {c.slave[0], c.slave[1], c.slave[2], c.slave[3]};
        sf.nnodes = 4;
        sf.parent_element = elem;
        msd.slave_faces.push_back(sf);
        ContactSurfaceData::Face mf{};
        mf.nodes = {c.master[0], c.master[1], c.master[2], c.master[3]};
        mf.nnodes = 4;
        mf.parent_element = elem;
        msd.master_faces.push_back(mf);
    }

    auto& dof_map = c.registry.ctx().emplace<DofMap>();
    dof_map.node_to_dof_index.assign(16, -1);
    for (int i = 0; i < 4; ++i) {
        dof_map.node_to_dof_index[entt::to_integral(c.slave[i])] = 3 * i;
        dof_map.node_to_dof_index[entt::to_integral(c.master[i])] = 12 + 3 * i;
    }
    dof_map.num_total_dofs = 24;

    auto& states = c.states;
    states.resize_for(1);
    return c;
}

void stage_converged_trial(Case& c) {
    MortarNodeState s;
    s.lambda = 0.0;              // committed: the FIRST solve had no history
    s.lambda_trial = kLambda;    // staged by the previous outer augmentation
    s.trial_valid = true;
    for (int i = 0; i < 4; ++i) {
        c.states.per_contact[0][c.slave[i]] = s;
    }
}

// Re-augmenting a converged state (staged multiplier nonzero, gap zero)
// must keep the staged multiplier and report a zero correction.
TEST(MortarAlmState, ZeroGapPreservesStagedTrialMultiplier) {
    Case c = make_case(0.0);  // coplanar: gap = 0
    stage_converged_trial(c);

    const Eigen::VectorXd u = Eigen::VectorXd::Zero(24);
    const double corr = ImplicitMortarContact::alm_augment_mortar(c.registry, c.states, u).value();

    EXPECT_NEAR(corr, 0.0, 1.0e-9);
    const auto& per_node = c.states.per_contact[0];
    for (int i = 0; i < 4; ++i) {
        const MortarNodeState& s = per_node.at(c.slave[i]);
        EXPECT_TRUE(s.trial_valid);
        // Must NOT fall back to the stale committed s.lambda = 0.
        EXPECT_NEAR(s.lambda_trial, kLambda, 1.0e-9);
    }
}

// With residual penetration the update adds kappa * |g_n| ON TOP of the
// effective multiplier; the correction is measured against it too.
// Orientation: the averaged normal of the CCW-from-+z slave face points -z
// (away from the master above), so a slave surface ABOVE the master plane
// is penetrating (g_n < 0). Corner rows of the identical-square mortar
// pair carry tributary weight 0.25, which scales g_n.
TEST(MortarAlmState, CorrectionMeasuredFromEffectiveMultiplier) {
    constexpr double kPen = 1.0e-3;   // geometric penetration
    constexpr double kGap = -0.25 * kPen;  // g_n at a corner node
    Case c = make_case(kPen);
    stage_converged_trial(c);

    const Eigen::VectorXd u = Eigen::VectorXd::Zero(24);
    const double corr = ImplicitMortarContact::alm_augment_mortar(c.registry, c.states, u).value();

    constexpr double kExpected = -kEref * kGap;  // kappa * |g_n| = 0.05
    EXPECT_NEAR(corr, kExpected, 1.0e-9);
    const auto& per_node = c.states.per_contact[0];
    for (int i = 0; i < 4; ++i) {
        const MortarNodeState& s = per_node.at(c.slave[i]);
        EXPECT_TRUE(s.trial_valid);
        EXPECT_NEAR(s.lambda_trial, kLambda + kExpected, 1.0e-9);
    }
}

// A rejected trial (outer augmentation re-run without accepting the increment)
// must not write the accepted multiplier; only commit_mortar_state promotes it.
TEST(MortarAlmState, TrialAugmentationDoesNotTouchAcceptedState) {
    constexpr double kPen = 1.0e-3;
    Case c = make_case(kPen);

    const Eigen::VectorXd u = Eigen::VectorXd::Zero(24);
    const double first = ImplicitMortarContact::alm_augment_mortar(c.registry, c.states, u).value();
    EXPECT_GT(first, 0.0);

    const auto& per_node = c.states.per_contact[0];
    for (int i = 0; i < 4; ++i) {
        const MortarNodeState& s = per_node.at(c.slave[i]);
        EXPECT_NEAR(s.lambda, 0.0, 1.0e-12) << "trial wrote the accepted multiplier";
        EXPECT_TRUE(s.trial_valid);
        EXPECT_GT(s.lambda_trial, 0.0);
    }

    // Second trial evaluation (increment still not accepted).
    ImplicitMortarContact::alm_augment_mortar(c.registry, c.states, u).value();
    for (int i = 0; i < 4; ++i) {
        const MortarNodeState& s = per_node.at(c.slave[i]);
        EXPECT_NEAR(s.lambda, 0.0, 1.0e-12) << "rejected trial polluted accepted state";
    }

    // Accepting the increment promotes the staged multiplier exactly once.
    ASSERT_TRUE(ImplicitMortarContact::commit_mortar_state(c.registry, c.states, u));
    for (int i = 0; i < 4; ++i) {
        const MortarNodeState& s = per_node.at(c.slave[i]);
        EXPECT_GT(s.lambda, 0.0);
        EXPECT_FALSE(s.trial_valid);
        EXPECT_NEAR(s.lambda_trial, 0.0, 1.0e-12);
    }
}

// 增量被拒绝 (cutback) 时, 整个试算对象被丢弃: 为已被放弃的目标暂存的乘子
// 不进入下一次尝试。这是「ALM 增广 -> Newton 失败 -> cutback -> 新目标」
// 的检查点 (docs/state.md 生命周期)。
TEST(MortarAlmState, CutbackDiscardsStagedMultiplier) {
    constexpr double kPen = 1.0e-3;
    Case c = make_case(kPen);

    state::StateManager& manager = state::StateManager::register_in(c.registry);
    manager.bind(24, 0, 1);

    const Eigen::VectorXd u = Eigen::VectorXd::Zero(24);
    state::AcceptedState& trial = manager.begin_trial();
    const double corr =
        ImplicitMortarContact::alm_augment_mortar(c.registry, trial.mortar, u).value();
    EXPECT_GT(corr, 0.0);
    ASSERT_FALSE(trial.mortar.per_contact[0].empty());
    EXPECT_TRUE(trial.mortar.per_contact[0].at(c.slave[0]).trial_valid);

    // Newton 失败 -> cutback: 丢弃试算, 从同一已接受状态重新开始。
    manager.discard_trial();
    EXPECT_TRUE(manager.accepted().mortar.per_contact[0].empty())
        << "cutback wrote into the accepted state";

    state::AcceptedState& retry = manager.begin_trial();
    for (int i = 0; i < 4; ++i) {
        EXPECT_TRUE(retry.mortar.per_contact[0].empty())
            << "staged multiplier leaked into the retry of a new target";
    }

    // 同一目标内的再次增广保留暂存乘子 (不丢弃试算)。
    const double again =
        ImplicitMortarContact::alm_augment_mortar(c.registry, retry.mortar, u).value();
    EXPECT_GT(again, 0.0);
    EXPECT_TRUE(retry.mortar.per_contact[0].at(c.slave[0]).trial_valid);

    // 接受: 暂存乘子随试算整体提升。
    ASSERT_TRUE(ImplicitMortarContact::commit_mortar_state(c.registry, retry.mortar, u));
    retry.time = 0.5;
    retry.increment = 1;
    const state::CommitResult committed = manager.accept_trial();
    ASSERT_TRUE(committed.ok) << committed.error;
    EXPECT_FALSE(manager.trial_active());
    EXPECT_DOUBLE_EQ(manager.accepted().time, 0.5);
    EXPECT_EQ(manager.accepted().increment, 1);
    for (int i = 0; i < 4; ++i) {
        const MortarNodeState& s = manager.accepted().mortar.per_contact[0].at(c.slave[i]);
        EXPECT_GT(s.lambda, 0.0);
        EXPECT_FALSE(s.trial_valid);
    }
}

TEST(AlmEvaluation, MissingDofMapIsNotZeroCorrection) {
    entt::registry registry;
    auto& contacts = registry.ctx().emplace<ContactSurfaceCollection>().contacts;
    contacts.emplace_back().augmented_lagrange = true;
    ContactStateCollection states;
    const Eigen::VectorXd u = Eigen::VectorXd::Zero(24);
    EXPECT_FALSE(ImplicitContact::alm_augment_if_needed(registry, states, u).has_value());

    Case c = make_case(0.0);
    c.registry.ctx().erase<DofMap>();
    EXPECT_FALSE(ImplicitMortarContact::alm_augment_mortar(c.registry, c.states, u).has_value());
}

TEST(MortarAlmState, LaterContactFailureRejectsCandidateHistory) {
    Case c = make_case(0.0);
    stage_converged_trial(c);
    auto& contacts = c.registry.ctx().get<MortarSurfaceCollection>().contacts;
    auto broken = contacts.front();
    broken.ctid = 2;
    broken.slave_faces.front().parent_element = entt::null;
    contacts.push_back(std::move(broken));

    auto& manager = state::StateManager::register_in(c.registry);
    manager.bind(24, 0, 2);
    auto candidate = c.states;
    EXPECT_FALSE(ImplicitMortarContact::alm_augment_mortar(
        c.registry, candidate, Eigen::VectorXd::Zero(24)).has_value());
    auto& trial = manager.begin_trial();
    trial.mortar.per_contact[0] = c.states.per_contact[0];
    trial.time = 0.5;
    trial.increment = 1;

    ASSERT_FALSE(ImplicitMortarContact::commit_mortar_state(c.registry, trial.mortar, trial.u));
    // The first definition was finalized before the second failed.
    EXPECT_NEAR(trial.mortar.per_contact[0].at(c.slave[0]).lambda, kLambda, 1.0e-9);
    manager.discard_trial();

    EXPECT_DOUBLE_EQ(manager.accepted().time, 0.0);
    EXPECT_EQ(manager.accepted().increment, 0);
    EXPECT_TRUE(manager.accepted().mortar.per_contact[0].empty());
    EXPECT_FALSE(manager.trial_active());
}

}  // namespace
