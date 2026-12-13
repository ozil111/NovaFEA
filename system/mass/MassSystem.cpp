// MassSystem.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "MassSystem.h"
#include "../../data_center/components/mesh_components.h"
#include "../../data_center/components/property_components.h"
#include "../../data_center/components/material_components.h"
#include "../element/FormulationRegistry.h"
#include "../prepare/PrepareAnalysis.h"
#include "c3d8/C3D8Mass.h"
#include "tet4/Tet4Mass.h"
#include "c3d6/C3D6Mass.h"
#include <spdlog/spdlog.h>

void MassSystem::compute_lumped_mass(entt::registry& registry) {
    spdlog::info("Computing lumped mass matrix...");

    // Initialize mass to zero for all nodes
    auto node_view = registry.view<Component::Position>();
    for (auto node_entity : node_view) {
        if (!registry.all_of<Component::Mass>(node_entity)) {
            registry.emplace<Component::Mass>(node_entity, 0.0);
        } else {
            registry.get<Component::Mass>(node_entity).value = 0.0;
        }
    }

    // Traverse all elements. The lumped-mass kernel comes from the prepared
    // SolvePlan (docs/design.md P6); without a plan there is no discrete
    // problem to evaluate.
    auto element_view = registry.view<Component::Connectivity, Component::ElementType>();
    const prepare::SolvePlan* plan = prepare::plan(registry);
    if (plan == nullptr) {
        throw std::runtime_error(
            "MassSystem: no prepared solve plan; the discrete problem must be "
            "prepared before computing the lumped mass.");
    }

    size_t element_count = 0;

    for (auto element_entity : element_view) {
        const prepare::ElementBinding* binding = plan->binding(element_entity);
        if (binding == nullptr) {
            spdlog::error("MassSystem: element is not bound in the prepared solve plan; skipped");
            continue;
        }
        const formulation::Definition* definition = binding->definition;
        const formulation::MassKernel kernel = binding->mass_kernel;
        const int npts = binding->integration_points;

        switch (kernel) {
            case formulation::MassKernel::Hex8:
                if (compute_c3d8_mass(registry, element_entity, npts)) {
                    element_count++;
                }
                break;
            case formulation::MassKernel::Tet4:
                if (compute_tet4_mass(registry, element_entity)) {
                    element_count++;
                }
                break;
            case formulation::MassKernel::Wedge6:
                if (compute_c3d6_mass(registry, element_entity)) {
                    element_count++;
                }
                break;
            case formulation::MassKernel::None:
            default:
                spdlog::warn("MassSystem: formulation '{}' provides no lumped mass; "
                             "element skipped", definition->name);
                break;
        }
    }

    spdlog::info("Lumped mass computed for {} elements.", element_count);
}
