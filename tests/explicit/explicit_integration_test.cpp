// tests/explicit/explicit_integration_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// Explicit integration contract: the integrator advances the candidate state of
// the state layer (u / v / a) and consumes the prepared single-point constraint
// binding. Position is the reference configuration and must stay untouched; the
// current configuration is Position + Displacement (docs/design.md P1/P2,
// docs/state.md).

#include <gtest/gtest.h>

#include <entt/entt.hpp>

#include <vector>

#include "components/mesh_components.h"
#include "dof/DofNumberingSystem.h"
#include "explicit/ExplicitSolver.h"
#include "state/StateManager.h"

namespace {

entt::entity add_node(entt::registry& registry, double x, double y, double z,
                      double mass = 1.0) {
    const entt::entity node = registry.create();
    registry.emplace<Component::Position>(node, x, y, z);
    registry.emplace<Component::Mass>(node, mass);
    registry.emplace<Component::ExternalForce>(node, 0.0, 0.0, 0.0);
    return node;
}

}  // namespace

// Constant force on a unit mass: a = f/m is constant, so after N steps
// v = N*dt and u = dt^2 * N*(N+1)/2 (half-step velocity update).
TEST(ExplicitIntegration, AdvancesStateAndLeavesReferenceUntouched) {
    entt::registry registry;
    const entt::entity node = add_node(registry, 0.25, -0.5, 2.0);
    registry.get<Component::ExternalForce>(node).fx = 3.0;

    DofNumberingSystem::build_dof_map(registry);
    const auto& dof_map = registry.ctx().get<DofMap>();

    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.reset();
    manager.bind(dof_map.num_total_dofs, 0, 0);

    const double dt = 1.0e-3;
    const int steps = 50;
    const std::vector<char> is_constrained(static_cast<std::size_t>(dof_map.num_total_dofs), 0);
    for (int i = 0; i < steps; ++i) {
        state::AcceptedState& trial = manager.begin_trial();
        ExplicitSolver::integrate(registry, dof_map, is_constrained, trial, dt);
        trial.time = (i + 1) * dt;
        trial.increment = i + 1;
        ASSERT_TRUE(manager.accept_trial().ok);
    }

    const state::AcceptedState& accepted = manager.accepted();
    const double expected_v = 3.0 * dt * steps;
    const double expected_u = 3.0 * dt * dt * steps * (steps + 1) / 2.0;
    EXPECT_NEAR(accepted.v[0], expected_v, 1.0e-12);
    EXPECT_NEAR(accepted.u[0], expected_u, 1.0e-12);
    EXPECT_DOUBLE_EQ(accepted.u[1], 0.0);
    EXPECT_DOUBLE_EQ(accepted.u[2], 0.0);
    EXPECT_EQ(accepted.increment, steps);

    // The reference configuration must not be written by the integrator.
    const auto& position = registry.get<Component::Position>(node);
    EXPECT_DOUBLE_EQ(position.x, 0.25);
    EXPECT_DOUBLE_EQ(position.y, -0.5);
    EXPECT_DOUBLE_EQ(position.z, 2.0);
}

// The prepared SPC binding decides which dofs stay fixed; the integrator must
// not read the model's boundary components itself.
TEST(ExplicitIntegration, ConstrainedDofStaysFixed) {
    entt::registry registry;
    const entt::entity node = add_node(registry, 0.0, 0.0, 0.0);
    registry.get<Component::ExternalForce>(node).fx = 3.0;
    registry.get<Component::ExternalForce>(node).fy = 3.0;

    DofNumberingSystem::build_dof_map(registry);
    const auto& dof_map = registry.ctx().get<DofMap>();

    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.reset();
    manager.bind(dof_map.num_total_dofs, 0, 0);

    // Constrain the first dof only (as the prepared binding would).
    std::vector<char> is_constrained(static_cast<std::size_t>(dof_map.num_total_dofs), 0);
    is_constrained[0] = 1;

    for (int i = 0; i < 10; ++i) {
        state::AcceptedState& trial = manager.begin_trial();
        ExplicitSolver::integrate(registry, dof_map, is_constrained, trial, 1.0e-3);
        ASSERT_TRUE(manager.accept_trial().ok);
    }

    const state::AcceptedState& accepted = manager.accepted();
    EXPECT_DOUBLE_EQ(accepted.u[0], 0.0);
    EXPECT_DOUBLE_EQ(accepted.v[0], 0.0);
    EXPECT_GT(accepted.u[1], 0.0);
}

// A node without any load keeps a zero displacement and an unchanged reference.
TEST(ExplicitIntegration, UnloadedNodeKeepsZeroDisplacement) {
    entt::registry registry;
    add_node(registry, 1.0, 2.0, 3.0);

    DofNumberingSystem::build_dof_map(registry);
    const auto& dof_map = registry.ctx().get<DofMap>();

    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.reset();
    manager.bind(dof_map.num_total_dofs, 0, 0);

    const std::vector<char> is_constrained(static_cast<std::size_t>(dof_map.num_total_dofs), 0);
    for (int i = 0; i < 10; ++i) {
        state::AcceptedState& trial = manager.begin_trial();
        ExplicitSolver::integrate(registry, dof_map, is_constrained, trial, 1.0e-3);
        ASSERT_TRUE(manager.accept_trial().ok);
    }

    const state::AcceptedState& accepted = manager.accepted();
    EXPECT_DOUBLE_EQ(accepted.u[0], 0.0);
    EXPECT_DOUBLE_EQ(accepted.u[1], 0.0);
    EXPECT_DOUBLE_EQ(accepted.u[2], 0.0);
}

TEST(ExplicitIntegration, RejectsUnboundCandidateBeforeWriting) {
    entt::registry registry;
    add_node(registry, 0, 0, 0);
    DofNumberingSystem::build_dof_map(registry);
    const auto& map = registry.ctx().get<DofMap>();
    state::AcceptedState trial;
    trial.a = Eigen::VectorXd::Ones(map.num_total_dofs);
    ASSERT_GT(trial.a.size(), 0);
    EXPECT_FALSE(ExplicitSolver::integrate(registry, map, {}, trial, 1.0e-3));
    EXPECT_TRUE(trial.a.isOnes());
}
