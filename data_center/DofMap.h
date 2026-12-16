// DofMap.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <vector>
#include <entt/entt.hpp>

/**
 * @brief DOF Mapping Resource
 * @details 
 *   - Stores globally unique data in registry.ctx() (Context)
 *   - Provides fast mapping from node entities to global DOF indices
 *   - Built once before analysis starts, then shared by multiple systems
 * 
 * Architectural advantages:
 *   - Decoupling: StiffnessSystem, MassSystem, ForceSystem, etc. can all use it
 *   - Caching: DOF numbering remains constant during nonlinear iterations
 *   - Performance: Uses vector for O(1) access (entity slot as index)
 */
struct DofMap {
    /**
     * @brief Core mapping: Entity ID -> Global DOF Start Index
     * @details 
     *   - Index: entt::to_entity(node), without the generation bits
     *   - Value: the starting global DOF index for this node
     *   - Each node typically has 3 DOFs (x, y, z), so node DOF range is [index, index+2]
     *   - If value is -1, this entity ID is not a node or not assigned DOF
     */
    std::vector<int> node_to_dof_index;
    // Compare the full handle before reading a reused slot. Hand-built maps without
    // a handle table are restricted to the original (version zero) entities.
    std::vector<entt::entity> node_handles;

    /**
     * @brief Total number of DOFs (i.e., size of system equations)
     */
    int num_total_dofs = 0;

    /**
     * @brief Number of DOFs per node (usually 3, for 3D solid elements)
     * @details Can be extended in the future to support different node types (e.g., beam nodes have 6 DOFs)
     */
    int dofs_per_node = 3;

    /**
     * @brief Check if entity is in the mapping
     */
    bool has_node(entt::entity node_entity) const {
        const auto slot = entt::to_entity(node_entity);
        if (slot >= node_to_dof_index.size() || node_to_dof_index[slot] < 0) return false;
        if (node_handles.empty()) return entt::to_version(node_entity) == 0;
        return slot < node_handles.size() && node_handles[slot] == node_entity;
    }

    /// Missing nodes and out-of-range components have no equation.
    int get_dof_index(entt::entity node_entity, int dof) const {
        if (dof < 0 || dof >= dofs_per_node || !has_node(node_entity)) return -1;
        return node_to_dof_index[entt::to_entity(node_entity)] + dof;
    }
};
