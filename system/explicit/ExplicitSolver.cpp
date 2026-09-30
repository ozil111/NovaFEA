// ExplicitSolver.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "ExplicitSolver.h"
#include "../../data_center/components/mesh_components.h"
#include "../../data_center/components/load_components.h"
#include "../../data_center/components/contact_components.h"
#include "../../data_center/components/material_components.h"
#include "../../data_center/TopologyData.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

// Integration protocol: every node entity must have Velocity / Acceleration /
// Displacement created (and Mass where applicable) by the solver driver during
// initialization. No component may be emplaced inside integrate(); the hot
// loop only reads and writes existing storage.

void ExplicitSolver::integrate(entt::registry& registry, double dt) {
    // Step 1: Compute acceleration: a = M^-1 * (f_ext - f_int)
    auto node_view = registry.view<Component::Position, Component::Mass, Component::Acceleration>();

    for (auto node_entity : node_view) {
        const auto& mass = registry.get<Component::Mass>(node_entity);
        if (std::abs(mass.value) < 1.0e-20) {
            continue;  // Skip nodes with zero mass
        }

        // Get forces (default to zero if not present)
        double fx_net = 0.0;
        double fy_net = 0.0;
        double fz_net = 0.0;

        if (const auto* ext_force = registry.try_get<Component::ExternalForce>(node_entity)) {
            fx_net += ext_force->fx;
            fy_net += ext_force->fy;
            fz_net += ext_force->fz;
        }

        if (const auto* int_force = registry.try_get<Component::InternalForce>(node_entity)) {
            fx_net -= int_force->fx;  // Internal force opposes motion
            fy_net -= int_force->fy;
            fz_net -= int_force->fz;
        }

        if (const auto* contact_force = registry.try_get<Component::ContactForce>(node_entity)) {
            fx_net += contact_force->fx;
            fy_net += contact_force->fy;
            fz_net += contact_force->fz;
        }

        // Compute acceleration
        auto& acceleration = registry.get<Component::Acceleration>(node_entity);
        acceleration.ax = fx_net / mass.value;
        acceleration.ay = fy_net / mass.value;
        acceleration.az = fz_net / mass.value;
    }

    // Step 2: Apply boundary conditions (SPC) - set constrained accelerations to 0
    auto boundary_view = registry.view<Component::AppliedBoundaryRef>();

    for (auto node_entity : boundary_view) {
        const auto& boundary_ref = registry.get<Component::AppliedBoundaryRef>(node_entity);

        auto* acceleration = registry.try_get<Component::Acceleration>(node_entity);
        if (!acceleration) {
            continue;
        }

        // Apply all SPCs attached to this node
        for (const auto boundary_entity : boundary_ref.boundary_entities) {
            if (!registry.valid(boundary_entity) || !registry.all_of<Component::BoundarySPC>(boundary_entity)) {
                continue;
            }

            const auto& boundary_spc = registry.get<Component::BoundarySPC>(boundary_entity);

            // Parsed at parse time; fall back to on-the-fly parsing only for
            // components created without a mask (should not happen normally).
            const unsigned char mask = boundary_spc.dof_mask != 0
                ? boundary_spc.dof_mask
                : Component::parse_dof_mask(boundary_spc.dof);

            // Apply constraints (set acceleration to 0 for constrained DOFs)
            // Note: current explicit solver only has translational DOFs (x,y,z).
            if (mask & Component::DOF_MASK_X) {
                acceleration->ax = 0.0;
            }
            if (mask & Component::DOF_MASK_Y) {
                acceleration->ay = 0.0;
            }
            if (mask & Component::DOF_MASK_Z) {
                acceleration->az = 0.0;
            }
        }
    }

    // Step 3: Update velocity (half-step): v_{t+1/2} = v_{t-1/2} + a_t * dt
    // Step 4: Update position: x_{t+1} = x_t + v_{t+1/2} * dt
    auto update_view = registry.view<Component::Position, Component::Acceleration,
                                     Component::Velocity, Component::Displacement>();
    for (auto node_entity : update_view) {
        const auto& acceleration = registry.get<Component::Acceleration>(node_entity);
        auto& velocity = registry.get<Component::Velocity>(node_entity);
        auto& displacement = registry.get<Component::Displacement>(node_entity);

        // Update velocity (half-step)
        velocity.vx += acceleration.ax * dt;
        velocity.vy += acceleration.ay * dt;
        velocity.vz += acceleration.az * dt;

        // Update displacement (before position)
        displacement.dx += velocity.vx * dt;
        displacement.dy += velocity.vy * dt;
        displacement.dz += velocity.vz * dt;

        // Update position
        auto& position = registry.get<Component::Position>(node_entity);
        position.x += velocity.vx * dt;
        position.y += velocity.vy * dt;
        position.z += velocity.vz * dt;
    }
}

double ExplicitSolver::compute_stable_timestep(entt::registry& registry) {
    // CFL condition: dt = CFL * min(Le / c), with wave speed c = sqrt(E / rho).
    // - Le: element characteristic length (minimum edge length)
    // - E, rho: from the LinearElasticParams component of the element's material
    //
    // This function refuses to guess: if the model does not provide enough
    // information to evaluate the CFL condition for an element, it aborts
    // loudly instead of silently returning a wrong time step.
    constexpr double CFL = 0.6;

    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::critical("compute_stable_timestep: TopologyData not found. "
                         "Run topology extraction to build element-material bindings first.");
        std::abort();
    }
    const auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();

    double min_dt = std::numeric_limits<double>::max();
    size_t evaluated = 0;

    auto view = registry.view<Component::Connectivity, Component::ElementType>();
    for (auto element_entity : view) {
        const int type_id = registry.get<Component::ElementType>(element_entity).type_id;
        const size_t num_nodes = registry.get<Component::Connectivity>(element_entity).nodes.size();

        // Only element types supported by the explicit solver are considered.
        if (!((type_id == 304 && num_nodes == 4) || (type_id == 308 && num_nodes == 8))) {
            spdlog::critical("compute_stable_timestep: unsupported element type {} ({} nodes). "
                             "Cannot evaluate the CFL condition.",
                             type_id, num_nodes);
            std::abort();
        }

        // Element characteristic length: minimum edge length
        const auto& conn = registry.get<Component::Connectivity>(element_entity);
        double min_edge = std::numeric_limits<double>::max();
        for (size_t a = 0; a < num_nodes; ++a) {
            const auto* pa = registry.try_get<Component::Position>(conn.nodes[a]);
            if (!pa) {
                spdlog::critical("compute_stable_timestep: node of element missing Position component.");
                std::abort();
            }
            for (size_t b = a + 1; b < num_nodes; ++b) {
                const auto* pb = registry.try_get<Component::Position>(conn.nodes[b]);
                if (!pb) {
                    spdlog::critical("compute_stable_timestep: node of element missing Position component.");
                    std::abort();
                }
                const double dx = pa->x - pb->x;
                const double dy = pa->y - pb->y;
                const double dz = pa->z - pb->z;
                const double edge = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (edge > 0.0 && edge < min_edge) {
                    min_edge = edge;
                }
            }
        }
        if (!(min_edge > 0.0) || !std::isfinite(min_edge)) {
            spdlog::critical("compute_stable_timestep: degenerate element geometry "
                             "(min edge = {}).", min_edge);
            std::abort();
        }

        // Material properties via TopologyData (element -> material binding)
        if (!registry.all_of<Component::ElementUid>(element_entity)) {
            spdlog::critical("compute_stable_timestep: element missing ElementUid component.");
            std::abort();
        }
        const int eid = registry.get<Component::ElementUid>(element_entity).value;
        if (eid < 0 || static_cast<size_t>(eid) >= topology.element_uid_to_material_map.size()) {
            spdlog::critical("compute_stable_timestep: element ID {} out of range for "
                             "element_uid_to_material_map.", eid);
            std::abort();
        }
        const entt::entity mat_entity = topology.element_uid_to_material_map[static_cast<size_t>(eid)];
        if (mat_entity == entt::null) {
            spdlog::critical("compute_stable_timestep: no material bound to element ID {}.", eid);
            std::abort();
        }
        const auto* params = registry.try_get<Component::LinearElasticParams>(mat_entity);
        if (!params || params->rho <= 0.0 || params->E <= 0.0) {
            spdlog::critical("compute_stable_timestep: material of element ID {} lacks valid "
                             "LinearElasticParams (E, rho). Cannot evaluate the CFL condition.", eid);
            std::abort();
        }

        const double wave_speed = std::sqrt(params->E / params->rho);
        const double dt_element = CFL * min_edge / wave_speed;
        if (dt_element < min_dt) {
            min_dt = dt_element;
        }
        ++evaluated;
    }

    if (evaluated == 0) {
        spdlog::critical("compute_stable_timestep: no evaluable elements in the model. "
                         "Cannot compute a CFL time step.");
        std::abort();
    }

    return min_dt;
}
