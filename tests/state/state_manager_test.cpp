// tests/state/state_manager_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFea. All rights reserved.
 */
//
// State layer contract (docs/state.md): one accepted state, a trial that is a
// full copy of it, and a single all-or-nothing commit boundary. These tests pin
// down the lifecycle independently of any solver runner.

#include <gtest/gtest.h>

#include <entt/entt.hpp>
#include <Eigen/Dense>

#include "components/element_state_components.h"
#include "components/mesh_components.h"
#include "DofMap.h"
#include "DataContext.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

namespace {

entt::entity add_element(entt::registry& registry, int uid) {
    const entt::entity element = registry.create();
    registry.emplace<Component::ElementUid>(element, uid);
    return element;
}

TEST(StateManager, TrialIsCopyAndDiscardLeavesAcceptedUntouched) {
    entt::registry registry;
    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(6, 0, 0);

    Component::C3D8LGState history;
    history.stress[0] = 12.0;
    history.initialized = true;
    state::AcceptedState initial;
    initial.set_element(7, history);
    initial.u = Eigen::VectorXd::Constant(6, 0.25);
    initial.time = 0.5;
    initial.increment = 3;
    manager.seed(std::move(initial));

    state::AcceptedState& trial = manager.begin_trial();
    ASSERT_TRUE(manager.trial_active());
    // The candidate starts as an exact copy of the accepted state.
    EXPECT_DOUBLE_EQ(trial.time, 0.5);
    EXPECT_EQ(trial.increment, 3);
    EXPECT_TRUE(trial.u.isApprox(manager.accepted().u));
    ASSERT_NE(trial.reduced_history(7), nullptr);
    EXPECT_DOUBLE_EQ(trial.reduced_history(7)->stress[0], 12.0);

    // Mutating the candidate must not touch the accepted state.
    trial.time = 0.9;
    trial.u.setConstant(1.0);
    trial.reduced_history(7)->stress[0] = -1.0;
    EXPECT_DOUBLE_EQ(manager.accepted().time, 0.5);
    EXPECT_DOUBLE_EQ(manager.accepted().u[0], 0.25);
    EXPECT_DOUBLE_EQ(manager.accepted().reduced_history(7)->stress[0], 12.0);

    manager.discard_trial();
    EXPECT_FALSE(manager.trial_active());
    EXPECT_DOUBLE_EQ(manager.accepted().time, 0.5);
    EXPECT_DOUBLE_EQ(manager.accepted().reduced_history(7)->stress[0], 12.0);
}

TEST(StateManager, AcceptCommitsEverythingAtOnce) {
    entt::registry registry;
    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(3, 0, 0);

    state::AcceptedState& trial = manager.begin_trial();
    trial.u = Eigen::VectorXd::Constant(3, 0.75);
    trial.time = 1.0;
    trial.increment = 4;
    Component::C3D8FullLGState full;
    full.stress[0][2] = 3.5;
    trial.set_element(11, full);

    const state::CommitResult committed = manager.accept_trial();
    ASSERT_TRUE(committed.ok) << committed.error;
    EXPECT_FALSE(manager.trial_active());
    EXPECT_DOUBLE_EQ(manager.accepted().time, 1.0);
    EXPECT_EQ(manager.accepted().increment, 4);
    EXPECT_DOUBLE_EQ(manager.accepted().u[2], 0.75);
    ASSERT_NE(manager.accepted().full_history(11), nullptr);
    EXPECT_DOUBLE_EQ(manager.accepted().full_history(11)->stress[0][2], 3.5);
}

TEST(StateManager, AcceptWithoutTrialLeavesStateUntouched) {
    entt::registry registry;
    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(3, 0, 0);
    state::AcceptedState initial;
    initial.u = Eigen::VectorXd::Zero(3);
    initial.time = 0.2;
    manager.seed(std::move(initial));

    const state::CommitResult committed = manager.accept_trial();
    EXPECT_FALSE(committed.ok);
    EXPECT_FALSE(committed.error.empty());
    EXPECT_DOUBLE_EQ(manager.accepted().time, 0.2);
}

TEST(StateManager, ElementHistoryUsesStableModelIdentity) {
    entt::registry registry;
    const entt::entity element = add_element(registry, 42);
    EXPECT_EQ(state::StateManager::element_key(registry, element), 42);

    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(0, 0, 0);
    Component::C3D8LGState history;
    history.evol = 1.25;
    state::AcceptedState initial;
    initial.set_element(state::StateManager::element_key(registry, element), history);
    manager.seed(std::move(initial));
    ASSERT_NE(manager.accepted().reduced_history(42), nullptr);
    EXPECT_DOUBLE_EQ(manager.accepted().reduced_history(42)->evol, 1.25);
    // A different alternative is "no usable history", not a silent mismatch.
    EXPECT_EQ(manager.accepted().full_history(42), nullptr);
}

TEST(StateManager, ResetForgetsStateAndAdvancesEpoch) {
    entt::registry registry;
    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(3, 0, 0);
    manager.begin_trial();
    manager.trial().time = 0.4;
    const std::uint64_t epoch = manager.epoch();

    manager.reset();
    EXPECT_GT(manager.epoch(), epoch);
    EXPECT_FALSE(manager.trial_active());
    EXPECT_DOUBLE_EQ(manager.accepted().time, 0.0);
    EXPECT_EQ(manager.accepted().u.size(), 0);
    EXPECT_TRUE(manager.accepted().elements.empty());
}

// 同一进程替换模型: 上一模型的计划、自由度映射与求解状态都必须失效
// (docs/state.md 第 6 节)。
TEST(ModelScope, ReplacingTheModelDropsDerivedState) {
    DataContext context;
    auto& registry = context.registry;
    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(3, 0, 0);
    manager.begin_trial();
    manager.trial().time = 0.5;
    registry.ctx().emplace<DofMap>();
    registry.ctx().emplace<prepare::SolvePlan>();

    context.clear();

    EXPECT_EQ(state::StateManager::find(registry), nullptr);
    EXPECT_FALSE(registry.ctx().contains<DofMap>());
    EXPECT_EQ(prepare::plan(registry), nullptr);
}

}  // namespace
