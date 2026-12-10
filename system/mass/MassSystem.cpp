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

    // Traverse all elements. The lumped-mass kernel comes from the same
    // formulation identity assembly uses (prepared SolvePlan when available,
    // otherwise the registry fallback for the explicit solver and unit tests).
    auto element_view = registry.view<Component::Connectivity, Component::ElementType>();
    const prepare::SolvePlan* plan = prepare::plan(registry);
    if (plan == nullptr) {
        spdlog::warn("MassSystem: no prepared solve plan; deriving element "
                     "formulations from the legacy integration-point representation");
    }

    size_t element_count = 0;

    for (auto element_entity : element_view) {
        const formulation::Definition* definition = nullptr;
        formulation::MassKernel kernel = formulation::MassKernel::None;
        int npts = 1;

        if (plan != nullptr) {
            const prepare::ElementBinding* binding = plan->binding(element_entity);
            if (binding == nullptr) {
                spdlog::warn("MassSystem: element is not bound in the prepared solve plan; skipped");
                continue;
            }
            definition = binding->definition;
            kernel = binding->mass_kernel;
            npts = binding->integration_points;
        } else {
            bool legacy = false;
            std::string why;
            definition =
                formulation::resolve_element(registry, element_entity, &legacy, &why);
            if (definition == nullptr) {
                spdlog::warn("MassSystem: element has no lumped-mass kernel: {}", why);
                continue;
            }
            npts = formulation::element_integration_points(registry, element_entity);
            kernel = definition->mass;
        }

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
