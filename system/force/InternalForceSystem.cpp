// InternalForceSystem.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "InternalForceSystem.h"
#include "../../data_center/components/mesh_components.h"
#include "../element/FormulationRegistry.h"
#include "../prepare/PrepareAnalysis.h"
#include "c3d8r/C3D8RInternalForce.h"
#include "tet4/Tet4InternalForce.h"
#include <spdlog/spdlog.h>

void InternalForceSystem::reset_internal_forces(entt::registry& registry) {
    auto node_view = registry.view<Component::InternalForce>();
    for (auto node_entity : node_view) {
        auto& internal_force = registry.get<Component::InternalForce>(node_entity);
        internal_force.fx = 0.0;
        internal_force.fy = 0.0;
        internal_force.fz = 0.0;
    }
}

void InternalForceSystem::compute_internal_forces(entt::registry& registry) {
    // Reset internal forces first
    reset_internal_forces(registry);

    // The small-strain internal-force kernel comes from the prepared discrete
    // problem (SolvePlan); without a plan there is no discrete problem.
    auto element_view = registry.view<Component::Connectivity, Component::ElementType>();
    const prepare::SolvePlan* plan = prepare::plan(registry);
    if (plan == nullptr) {
        throw std::runtime_error(
            "InternalForceSystem: no prepared solve plan; the discrete problem must "
            "be prepared before computing internal forces.");
    }
    size_t element_count = 0;

    for (auto element_entity : element_view) {
        const prepare::ElementBinding* binding = plan->binding(element_entity);
        if (binding == nullptr) {
            spdlog::error("InternalForceSystem: element is not bound in the "
                          "prepared solve plan; skipped");
            continue;
        }
        const formulation::Definition* definition = binding->definition;
        const formulation::ForceKernel kernel = binding->force_kernel;

        switch (kernel) {
            case formulation::ForceKernel::C3D8R:
                if (compute_c3d8r_internal_forces(registry, element_entity)) {
                    element_count++;
                }
                break;
            case formulation::ForceKernel::Tet4:
                if (compute_tet4_internal_forces(registry, element_entity)) {
                    element_count++;
                }
                break;
            case formulation::ForceKernel::None:
            default:
                spdlog::error("InternalForceSystem: formulation '{}' provides no "
                              "small-strain internal force; element skipped",
                              definition->name);
                break;
        }
    }

    (void)element_count; // reserved for future logging/statistics
}
