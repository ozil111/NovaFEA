// system/contact/ContactPreprocessor.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <array>
#include <unordered_map>
#include <utility>
#include <vector>
#include <entt/entt.hpp>

struct DataContext;

/**
 * @brief Materialized runtime contact data (derived data, stored in registry.ctx())
 * @details Built once by ContactPreprocessor from the Contact definition entities
 *          (Component::ContactGeneral) and TopologyData. All geometry here is
 *          derivable from the authoritative model; no solver state is stored.
 */
struct ContactSurfaceData {
    /**
     * @brief One exterior face of a contact surface
     * @details nodes keep the element-local face node ordering returned by
     *          TopologySystems::get_faces_from_element. The outward normal is
     *          oriented geometrically at runtime (face centroid vs element
     *          centroid), so no fixed orientation convention is assumed here.
     */
    struct Face {
        std::array<entt::entity, 4> nodes{};
        int nnodes = 0;
        entt::entity parent_element = entt::null;
        int owner_surface = -1;   // index into ContactSurfaceData::surfaces
        int body = -1;            // contiguous body id (TopologyData::element_to_body)
    };

    /** One contact surface: the exterior faces of a single referenced eleset. */
    struct Surface {
        entt::entity eleset = entt::null;
        std::vector<entt::entity> nodes;  // deduped nodes of this surface's faces
    };

    std::vector<Surface> surfaces;
    std::vector<Face> faces;              // all exterior faces, deduped across surfaces

    /** Deduped union of all surface nodes (the slave candidate pool). */
    std::vector<entt::entity> nodes;

    /** Slave node -> surfaces containing it (for exclusion-pair filtering). */
    std::unordered_map<entt::entity, std::vector<int>> node_surfaces;

    /** Slave node -> contiguous body id (same-body pairs are excluded unless self_contact). */
    std::unordered_map<entt::entity, int> node_body;

    /** Normalized excluded surface-index pairs ({min,max} over surface indices). */
    std::vector<std::pair<int, int>> excluded_pairs;

    double stiffness_scale = 1.0;
    bool self_contact = false;

    /** Bucket (uniform grid) cell edge length: max face extent over all faces. */
    double search_cell_size = 0.0;
};

/** Collection of all materialized contact definitions (registry.ctx() storage). */
struct ContactSurfaceCollection {
    std::vector<ContactSurfaceData> contacts;
};

class ContactPreprocessor {
public:
    /**
     * @brief Materialize all Contact definition entities into ContactSurfaceData
     * @details Requires (and lazily builds) TopologyData and the contiguous-body
     *          identification. For each Contact entity:
     *           - exterior faces of the referenced elesets are extracted
     *             (face shared by exactly one element within the topology),
     *           - faces are deduped across surfaces of the same contact,
     *           - exclusion pairs are translated to surface-index pairs,
     *           - same-body pairing data (node_body) is prepared.
     * @param registry EnTT registry with the parsed model
     * @return true on success; false when a contact definition yields no usable
     *         faces (empty eleset, no solid elements, no exterior faces) so the
     *         caller can abort the solve with a clear diagnostic.
     */
    static bool build_contact_surfaces(entt::registry& registry);
};
