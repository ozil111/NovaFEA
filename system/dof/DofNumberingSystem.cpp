// DofNumberingSystem.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "DofNumberingSystem.h"
#include "../../data_center/components/mesh_components.h"
#include <spdlog/spdlog.h>

// -------------------------------------------------------------------
// **DOF 编号系统：构建节点到全局自由度的映射**
// -------------------------------------------------------------------
void DofNumberingSystem::build_dof_map(entt::registry& registry) {
    spdlog::info("DofNumberingSystem: Building DOF map...");
    
    auto& dof_map = registry.ctx().emplace<DofMap>();
    auto view = registry.view<Component::Position>();
    // The entity version changes on reimport and is not part of the dense slot index.
    std::size_t slots = 0;
    for (auto node : view) {
        const std::size_t end = static_cast<std::size_t>(entt::to_entity(node)) + 1;
        if (end > slots) slots = end;
    }
    dof_map.node_to_dof_index.assign(slots, -1);
    dof_map.node_handles.assign(slots, entt::null);
    dof_map.dofs_per_node = 3;
    int current_dof = 0;
    for (auto node : view) {
        const auto slot = entt::to_entity(node);
        dof_map.node_handles[slot] = node;
        dof_map.node_to_dof_index[slot] = current_dof;
        current_dof += dof_map.dofs_per_node;
    }
    dof_map.num_total_dofs = current_dof;
    
    spdlog::info("DofNumberingSystem: DOF map built successfully.");
    spdlog::debug("  - Node count: {}", static_cast<int>(view.size()));
    spdlog::debug("  - Total DOFs: {}", dof_map.num_total_dofs);
    spdlog::debug("  - DOFs per node: {}", dof_map.dofs_per_node);
    spdlog::debug("  - Mapping table size: {}", static_cast<int>(dof_map.node_to_dof_index.size()));
}

