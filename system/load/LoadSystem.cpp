// LoadSystem.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "LoadSystem.h"
#include "../../data_center/components/mesh_components.h"
#include "../../data_center/components/load_components.h"
#include "../curve/CurveSystem.h"
#include <spdlog/spdlog.h>

void LoadSystem::reset_external_forces(entt::registry& registry) {
    auto node_view = registry.view<Component::ExternalForce>();
    for (auto node_entity : node_view) {
        auto& external_force = registry.get<Component::ExternalForce>(node_entity);
        external_force.fx = 0.0;
        external_force.fy = 0.0;
        external_force.fz = 0.0;
    }
}

void LoadSystem::apply_nodal_loads(entt::registry& registry, double t) {
    // Reset external forces first
    reset_external_forces(registry);

    // Traverse nodes with AppliedLoadRef
    auto node_view = registry.view<Component::AppliedLoadRef>();
    size_t load_count = 0;

    for (auto node_entity : node_view) {
        const auto& load_ref = registry.get<Component::AppliedLoadRef>(node_entity);

        // Ensure ExternalForce component exists (get_or_emplace: single lookup,
        // no storage migration once present)
        auto& external_force = registry.get_or_emplace<Component::ExternalForce>(
            node_entity, 0.0, 0.0, 0.0);

        // Apply all loads attached to this node
        for (const auto load_entity : load_ref.load_entities) {
            if (!registry.valid(load_entity) || !registry.all_of<Component::NodalLoad>(load_entity)) {
                spdlog::warn("Load entity missing NodalLoad component. Skipping.");
                continue;
            }

            const auto& nodal_load = registry.get<Component::NodalLoad>(load_entity);

            // Calculate scaling factor from curve if available
            double scale_factor = 1.0;
            entt::entity curve_ent = nodal_load.curve_entity;
            if (registry.valid(curve_ent)) {
                scale_factor = CurveSystem::evaluate_curve(registry, curve_ent, t);
            }

            // Calculate scaled load value
            const double scaled_value = nodal_load.value * scale_factor;

            // DOF mask is parsed at parse time; fall back to on-the-fly parsing
            // only for components created without a mask.
            const unsigned char mask = nodal_load.dof_mask != 0
                ? nodal_load.dof_mask
                : Component::parse_dof_mask(nodal_load.dof);

            if (mask == 0) {
                // Current explicit solver applies translational forces only.
                // Rotational dofs (rx/ry/rz) are ignored here.
                continue;
            }

            // Apply load based on the parsed DOF mask
            if (mask & Component::DOF_MASK_X) {
                external_force.fx += scaled_value;
            }
            if (mask & Component::DOF_MASK_Y) {
                external_force.fy += scaled_value;
            }
            if (mask & Component::DOF_MASK_Z) {
                external_force.fz += scaled_value;
            }

            load_count++;
        }
    }

    if (load_count > 0) {
        spdlog::debug("Applied {} nodal loads at time {:.6e}.", load_count, t);
    }
}
