// C3D8RMass.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <entt/entt.hpp>

/**
 * @brief Compute lumped mass for C3D8R (8-node hexahedron) elements
 * @param registry EnTT registry containing elements and nodes
 * @param element_entity Element entity to process
 * @return true if mass was successfully computed and distributed, false otherwise
 * @details
 *   - Gets material density from LinearElasticParams
 *   - Computes element volume using B-bar method
 *   - Distributes element mass by row-sum lumping of the consistent mass
 *     matrix (Abaqus convention, see compute_c3d8_mass)
 *   - Accumulates mass in Component::Mass for each node
 */
bool compute_c3d8r_mass(entt::registry& registry, entt::entity element_entity);
