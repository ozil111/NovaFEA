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

// 增量控制器历史属于已接受状态 (docs/state.md): 它与位移、时间在同一次
// accept_trial() 中生效, 被拒绝的试算不得留下任何一项。
TEST(StateManager, IncrementControlHistoryCommitsWithTheAcceptedState) {
    entt::registry registry;
    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(3, 0, 0);

    state::AcceptedState initial;
    initial.u = Eigen::VectorXd::Zero(3);
    initial.nonlinear.next_dt = 0.05;
    manager.seed(std::move(initial));

    state::AcceptedState& trial = manager.begin_trial();
    trial.time = 0.05;
    trial.increment = 1;
    trial.u = Eigen::VectorXd::Constant(3, 0.1);
    trial.nonlinear.next_dt = 0.075;
    trial.nonlinear.consecutive_fast_increments = 2;
    trial.nonlinear.previous_dt = 0.05;
    trial.nonlinear.previous_u = Eigen::VectorXd::Zero(3);
    trial.nonlinear.has_previous_increment = true;
    trial.nonlinear.flux_sum = 12.5;
    trial.nonlinear.flux_count = 1;

    const state::CommitResult committed = manager.accept_trial();
    ASSERT_TRUE(committed.ok) << committed.error;
    EXPECT_DOUBLE_EQ(manager.accepted().nonlinear.next_dt, 0.075);
    EXPECT_EQ(manager.accepted().nonlinear.consecutive_fast_increments, 2);
    EXPECT_DOUBLE_EQ(manager.accepted().nonlinear.previous_dt, 0.05);
    EXPECT_TRUE(manager.accepted().nonlinear.has_previous_increment);
    ASSERT_EQ(manager.accepted().nonlinear.previous_u.size(), 3);
    EXPECT_DOUBLE_EQ(manager.accepted().nonlinear.flux_sum, 12.5);
    EXPECT_EQ(manager.accepted().nonlinear.flux_count, 1);
}

// 被拒绝的试算 (cutback / 迭代失败) 不得推进任何控制器历史: 下一次尝试从
// 同一已接受状态重建 (docs/state.md 第 2、3 节)。
TEST(StateManager, RejectedTrialLeavesIncrementControlHistoryUntouched) {
    entt::registry registry;
    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(3, 0, 0);

    state::AcceptedState initial;
    initial.u = Eigen::VectorXd::Zero(3);
    initial.nonlinear.next_dt = 0.05;
    initial.nonlinear.consecutive_fast_increments = 1;
    initial.nonlinear.previous_dt = 0.05;
    initial.nonlinear.previous_u = Eigen::VectorXd::Zero(3);
    initial.nonlinear.has_previous_increment = true;
    initial.nonlinear.flux_sum = 4.0;
    initial.nonlinear.flux_count = 1;
    manager.seed(std::move(initial));

    state::AcceptedState& trial = manager.begin_trial();
    trial.time = 0.075;
    trial.increment = 1;
    trial.u = Eigen::VectorXd::Constant(3, 0.9);
    trial.nonlinear.next_dt = 0.0125;
    trial.nonlinear.consecutive_fast_increments = 0;
    trial.nonlinear.previous_dt = 0.075;
    trial.nonlinear.previous_u = Eigen::VectorXd::Constant(3, 0.9);
    trial.nonlinear.flux_sum = 99.0;
    trial.nonlinear.flux_count = 7;

    manager.discard_trial();

    const state::AcceptedState& accepted = manager.accepted();
    EXPECT_DOUBLE_EQ(accepted.time, 0.0);
    EXPECT_EQ(accepted.increment, 0);
    EXPECT_DOUBLE_EQ(accepted.nonlinear.next_dt, 0.05);
    EXPECT_EQ(accepted.nonlinear.consecutive_fast_increments, 1);
    EXPECT_DOUBLE_EQ(accepted.nonlinear.previous_dt, 0.05);
    EXPECT_DOUBLE_EQ(accepted.nonlinear.previous_u[0], 0.0);
    EXPECT_DOUBLE_EQ(accepted.nonlinear.flux_sum, 4.0);
    EXPECT_EQ(accepted.nonlinear.flux_count, 1);

    // 丢弃后重建的候选仍然是已接受状态的完整副本。
    state::AcceptedState& next = manager.begin_trial();
    EXPECT_DOUBLE_EQ(next.nonlinear.next_dt, 0.05);
    EXPECT_EQ(next.nonlinear.flux_count, 1);
}

// 重新准备回到初始条件: 控制器历史与位移、时间一起被清空 (docs/state.md 第 6 节)。
TEST(StateManager, ResetForgetsIncrementControlHistory) {
    entt::registry registry;
    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(3, 0, 0);

    state::AcceptedState initial;
    initial.u = Eigen::VectorXd::Zero(3);
    initial.nonlinear.next_dt = 0.2;
    initial.nonlinear.consecutive_fast_increments = 3;
    initial.nonlinear.previous_dt = 0.2;
    initial.nonlinear.previous_u = Eigen::VectorXd::Constant(3, 0.5);
    initial.nonlinear.has_previous_increment = true;
    initial.nonlinear.flux_sum = 8.0;
    initial.nonlinear.flux_count = 2;
    manager.seed(std::move(initial));

    manager.reset();

    const state::AcceptedState& accepted = manager.accepted();
    EXPECT_DOUBLE_EQ(accepted.nonlinear.next_dt, 0.0);
    EXPECT_EQ(accepted.nonlinear.consecutive_fast_increments, 0);
    EXPECT_DOUBLE_EQ(accepted.nonlinear.previous_dt, 0.0);
    EXPECT_EQ(accepted.nonlinear.previous_u.size(), 0);
    EXPECT_FALSE(accepted.nonlinear.has_previous_increment);
    EXPECT_DOUBLE_EQ(accepted.nonlinear.flux_sum, 0.0);
    EXPECT_EQ(accepted.nonlinear.flux_count, 0);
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

TEST(StateManager, RebindWithSameCountsDropsAllHistory) {
    entt::registry registry;
    auto& manager = state::StateManager::register_in(registry);
    manager.bind(3, 1, 1);
    const auto node = registry.create();
    auto& trial = manager.begin_trial();
    trial.contact.per_contact[0][node].normal_lambda = 4;
    trial.mortar.per_contact[0][node].lambda = 5;
    trial.set_element(7, Component::C3D8LGState{});
    trial.nonlinear.previous_dt = 0.5;
    trial.time = 0.5;
    trial.increment = 1;
    ASSERT_TRUE(manager.accept_trial().ok);
    manager.begin_trial();
    manager.bind(3, 1, 1);
    const auto& fresh = manager.accepted();
    EXPECT_FALSE(manager.trial_active());
    EXPECT_TRUE(fresh.contact.per_contact.at(0).empty());
    EXPECT_TRUE(fresh.mortar.per_contact.at(0).empty());
    EXPECT_TRUE(fresh.elements.empty());
    EXPECT_EQ(fresh.increment, 0);
    EXPECT_EQ(fresh.time, 0.);
    EXPECT_EQ(fresh.nonlinear.previous_dt, 0.);
}
