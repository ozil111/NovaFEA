// tests/explicit/explicit_integration_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// Explicit integration contract: the only accumulated configuration variable is
// the nodal displacement. Position is the reference configuration and must stay
// untouched by the integrator; the current configuration is Position +
// Displacement (docs/design.md P1/P2).

#include <gtest/gtest.h>

#include <entt/entt.hpp>

#include "components/mesh_components.h"
#include "explicit/ExplicitSolver.h"

namespace {

entt::entity add_free_node(entt::registry& registry, double x, double y, double z) {
    const entt::entity node = registry.create();
    registry.emplace<Component::Position>(node, x, y, z);
    registry.emplace<Component::Mass>(node, 1.0);
    registry.emplace<Component::Velocity>(node, 0.0, 0.0, 0.0);
    registry.emplace<Component::Acceleration>(node, 0.0, 0.0, 0.0);
    registry.emplace<Component::Displacement>(node, 0.0, 0.0, 0.0);
    registry.emplace<Component::ExternalForce>(node, 0.0, 0.0, 0.0);
    return node;
}

}  // namespace

// Constant force on a unit mass: a = f/m is constant, so after N steps
// v = N*dt and u = dt^2 * N*(N+1)/2 (half-step velocity update).
TEST(ExplicitIntegration, AccumulatesDisplacementAndLeavesReferenceUntouched) {
    entt::registry registry;
    const entt::entity node = add_free_node(registry, 0.25, -0.5, 2.0);
    registry.get<Component::ExternalForce>(node).fx = 3.0;

    const double dt = 1.0e-3;
    const int steps = 50;
    for (int i = 0; i < steps; ++i) {
        ExplicitSolver::integrate(registry, dt);
    }

    const auto& velocity = registry.get<Component::Velocity>(node);
    const auto& displacement = registry.get<Component::Displacement>(node);
    const auto& position = registry.get<Component::Position>(node);

    const double expected_v = 3.0 * dt * steps;
    const double expected_u = 3.0 * dt * dt * steps * (steps + 1) / 2.0;
    EXPECT_NEAR(velocity.vx, expected_v, 1.0e-12);
    EXPECT_NEAR(displacement.dx, expected_u, 1.0e-12);
    EXPECT_DOUBLE_EQ(displacement.dy, 0.0);
    EXPECT_DOUBLE_EQ(displacement.dz, 0.0);

    // The reference configuration must not be written by the integrator.
    EXPECT_DOUBLE_EQ(position.x, 0.25);
    EXPECT_DOUBLE_EQ(position.y, -0.5);
    EXPECT_DOUBLE_EQ(position.z, 2.0);
}

// A node without any load keeps a zero displacement and an unchanged reference.
TEST(ExplicitIntegration, UnloadedNodeKeepsZeroDisplacement) {
    entt::registry registry;
    const entt::entity node = add_free_node(registry, 1.0, 2.0, 3.0);

    for (int i = 0; i < 10; ++i) {
        ExplicitSolver::integrate(registry, 1.0e-3);
    }

    const auto& displacement = registry.get<Component::Displacement>(node);
    EXPECT_DOUBLE_EQ(displacement.dx, 0.0);
    EXPECT_DOUBLE_EQ(displacement.dy, 0.0);
    EXPECT_DOUBLE_EQ(displacement.dz, 0.0);
    EXPECT_DOUBLE_EQ(registry.get<Component::Position>(node).x, 1.0);
}
