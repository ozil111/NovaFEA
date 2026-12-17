// ExplicitSolver.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "ExplicitSolver.h"
#include "../../data_center/DofMap.h"
#include "../../data_center/components/mesh_components.h"
#include "../../data_center/components/load_components.h"
#include "../../data_center/components/contact_components.h"
#include "../../data_center/components/material_components.h"
#include "../../data_center/TopologyData.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <vector>

// Integration protocol: the driver owns the state layer. integrate() reads the
// nodal mass and force components of the accepted configuration and advances
// the candidate state's u / v / a; the nodal components are mirrors written by
// the driver after the commit.

bool ExplicitSolver::integrate(entt::registry& registry, const DofMap& dof_map,
                               const std::vector<char>& is_constrained,
                               state::AcceptedState& trial, double dt) {
    const int ndof = dof_map.num_total_dofs;
    if (trial.u.size() != ndof || trial.v.size() != ndof || trial.a.size() != ndof) {
        return false;  // the driver must bind the state to the prepared dof numbering
    }

    // Step 1: acceleration a = M^-1 * (f_ext - f_int + f_contact). The candidate
    // starts as a copy of the accepted state, so the previous acceleration must
    // not survive this step.
    trial.a.setZero();
    auto node_view = registry.view<Component::Position, Component::Mass>();
    for (auto node_entity : node_view) {
        const auto& mass = registry.get<Component::Mass>(node_entity);
        if (std::abs(mass.value) < 1.0e-20) {
            continue;  // nodes without mass do not accelerate
        }

        double fx_net = 0.0;
        double fy_net = 0.0;
        double fz_net = 0.0;

        if (const auto* ext_force = registry.try_get<Component::ExternalForce>(node_entity)) {
            fx_net += ext_force->fx;
            fy_net += ext_force->fy;
            fz_net += ext_force->fz;
        }

        if (const auto* int_force = registry.try_get<Component::InternalForce>(node_entity)) {
            fx_net -= int_force->fx;  // internal force opposes motion
            fy_net -= int_force->fy;
            fz_net -= int_force->fz;
        }

        if (const auto* contact_force = registry.try_get<Component::ContactForce>(node_entity)) {
            fx_net += contact_force->fx;
            fy_net += contact_force->fy;
            fz_net += contact_force->fz;
        }

        const int base = dof_map.get_dof_index(node_entity, 0);
        if (base < 0 || base + 2 >= ndof) {
            continue;
        }
        trial.a[base] = fx_net / mass.value;
        trial.a[base + 1] = fy_net / mass.value;
        trial.a[base + 2] = fz_net / mass.value;
    }

    // Step 2: prepared single-point constraints (homogeneous): the acceleration
    // of a constrained dof is zero.
    for (int d = 0; d < ndof; ++d) {
        if (d < static_cast<int>(is_constrained.size()) &&
            is_constrained[static_cast<std::size_t>(d)] != 0) {
            trial.a[d] = 0.0;
        }
    }

    // Step 3: half-step velocity v_{t+1/2} = v_{t-1/2} + a_t * dt
    // Step 4: displacement u_{t+1} = u_t + v_{t+1/2} * dt
    trial.v += trial.a * dt;
    trial.u += trial.v * dt;
    return true;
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
