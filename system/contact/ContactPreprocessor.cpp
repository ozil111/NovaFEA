// system/contact/ContactPreprocessor.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "contact/ContactPreprocessor.h"

#include "DataContext.h"
#include "TopologyData.h"
#include "components/contact_components.h"
#include "components/mesh_components.h"
#include "mesh/TopologySystems.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace {

using FaceKeyEntities = std::vector<entt::entity>;

// Stable dedup key for a face: sorted node-entity handles (mirrors the sorted
// NodeID FaceKey used by TopologyData).
FaceKeyEntities make_key(const std::vector<entt::entity>& nodes) {
    FaceKeyEntities key(nodes);
    std::sort(key.begin(), key.end());
    return key;
}

// Largest pairwise node distance of a face (initial configuration); used as the
// bucket-search cell size so every face fits in a small number of grid cells.
double max_face_extent(const ContactSurfaceData::Face& face,
                       entt::registry& registry) {
    double extent = 0.0;
    for (int i = 0; i < face.nnodes; ++i) {
        const auto& a = registry.get<Component::Position>(face.nodes[static_cast<size_t>(i)]);
        for (int j = i + 1; j < face.nnodes; ++j) {
            const auto& b = registry.get<Component::Position>(face.nodes[static_cast<size_t>(j)]);
            extent = std::max(extent, std::sqrt((a.x - b.x) * (a.x - b.x) +
                                                (a.y - b.y) * (a.y - b.y) +
                                                (a.z - b.z) * (a.z - b.z)));
        }
    }
    return extent;
}

} // namespace

bool ContactPreprocessor::build_contact_surfaces(entt::registry& registry) {
    auto contact_view = registry.view<Component::ContactID, Component::ContactGeneral>();
    if (contact_view.size_hint() == 0) {
        return true;
    }

    // --- Ensure TopologyData exists (lazy, same policy as the runners) ---
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("ContactPreprocessor: TopologyData not found, building topology...");
        TopologySystems::extract_topology(registry);
    }
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();

    // --- Ensure contiguous-body identification (needed for same-body exclusion) ---
    if (topology.element_to_body.empty()) {
        TopologySystems::find_continuous_bodies(registry);
    }

    auto collection = std::make_unique<ContactSurfaceCollection>();

    for (auto [entity, cid, general] : contact_view.each()) {
        ContactSurfaceData csd;
        csd.stiffness_scale = general.stiffness_scale;
        csd.self_contact = general.self_contact;

        // Surface index lookup for exclusion translation
        std::unordered_map<entt::entity, int> surface_index;
        for (size_t i = 0; i < general.surface_elesets.size(); ++i) {
            surface_index[general.surface_elesets[i]] = static_cast<int>(i);
            csd.surfaces.push_back(ContactSurfaceData::Surface{general.surface_elesets[i], {}});
        }

        // Translate eleset exclusion pairs into normalized surface-index pairs
        for (const auto& exclusion : general.exclusions) {
            auto ia = surface_index.find(exclusion.first);
            auto ib = surface_index.find(exclusion.second);
            if (ia == surface_index.end() || ib == surface_index.end()) {
                continue;  // exclusion references an eleset that is not a surface here
            }
            int lo = std::min(ia->second, ib->second);
            int hi = std::max(ia->second, ib->second);
            if (lo != hi &&
                std::find(csd.excluded_pairs.begin(), csd.excluded_pairs.end(),
                          std::make_pair(lo, hi)) == csd.excluded_pairs.end()) {
                csd.excluded_pairs.emplace_back(lo, hi);
            }
        }

        std::set<FaceKeyEntities> seen_faces;  // cross-surface face dedup
        double cell_size = 0.0;

        for (size_t s = 0; s < general.surface_elesets.size(); ++s) {
            entt::entity eleset_entity = general.surface_elesets[s];
            if (!registry.all_of<Component::ElementSetMembers>(eleset_entity)) {
                spdlog::error("Contact {}: surface eleset entity has no members.", cid.value);
                return false;
            }
            const auto& members =
                registry.get<Component::ElementSetMembers>(eleset_entity).members;
            if (members.empty()) {
                spdlog::error("Contact {}: surface eleset is empty.", cid.value);
                return false;
            }

            int surface_faces = 0;
            for (entt::entity element : members) {
                if (!registry.all_of<Component::Connectivity, Component::ElementType>(element)) {
                    continue;
                }
                const auto& conn = registry.get<Component::Connectivity>(element).nodes;
                const int etype = registry.get<Component::ElementType>(element).type_id;

                // External node IDs in element connectivity order
                std::vector<NodeID> node_ids;
                node_ids.reserve(conn.size());
                for (entt::entity node : conn) {
                    node_ids.push_back(registry.get<Component::NodeUid>(node).value);
                }

                // Ordered face node lists (element-local ordering, unsorted)
                std::vector<FaceKey> elem_faces;
                try {
                    elem_faces = TopologySystems::get_faces_from_element(node_ids, etype);
                } catch (const std::exception&) {
                    continue;  // unknown element type: no faces
                }

                // Local lookup: external node id -> entity handle
                std::unordered_map<NodeID, entt::entity> id_to_entity;
                id_to_entity.reserve(conn.size());
                for (size_t i = 0; i < conn.size(); ++i) {
                    id_to_entity[node_ids[i]] = conn[i];
                }

                auto body_it = topology.element_to_body.find(element);
                const int body = (body_it != topology.element_to_body.end())
                                     ? body_it->second : -1;

                for (const auto& face_nodes : elem_faces) {
                    if (face_nodes.size() < 3 || face_nodes.size() > 4) {
                        continue;  // 1D edges of 2D elements are not phase-1 contact geometry
                    }
                    FaceKey sorted_ids(face_nodes);
                    std::sort(sorted_ids.begin(), sorted_ids.end());
                    auto fid_it = topology.face_key_to_id.find(sorted_ids);
                    if (fid_it == topology.face_key_to_id.end()) {
                        continue;  // should not happen: the face came from this element
                    }
                    if (topology.face_to_elements[fid_it->second].size() != 1) {
                        continue;  // interior face: not part of the contact surface
                    }

                    // Resolve face nodes to entity handles (ordered)
                    std::vector<entt::entity> face_entities;
                    face_entities.reserve(face_nodes.size());
                    bool resolved = true;
                    for (NodeID nid : face_nodes) {
                        auto it = id_to_entity.find(nid);
                        if (it == id_to_entity.end()) { resolved = false; break; }
                        face_entities.push_back(it->second);
                    }
                    if (!resolved) {
                        continue;
                    }

                    auto key = make_key(face_entities);
                    if (!seen_faces.insert(key).second) {
                        continue;  // already materialized from another eleset
                    }

                    ContactSurfaceData::Face face;
                    face.nnodes = static_cast<int>(face_entities.size());
                    for (int i = 0; i < face.nnodes; ++i) {
                        face.nodes[static_cast<size_t>(i)] = face_entities[static_cast<size_t>(i)];
                    }
                    face.parent_element = element;
                    face.owner_surface = static_cast<int>(s);
                    face.body = body;

                    cell_size = std::max(cell_size, max_face_extent(face, registry));
                    for (int i = 0; i < face.nnodes; ++i) {
                        entt::entity node = face.nodes[static_cast<size_t>(i)];
                        csd.surfaces[s].nodes.push_back(node);
                        csd.node_surfaces[node].push_back(static_cast<int>(s));
                        csd.node_body.emplace(node, body);
                    }
                    csd.faces.push_back(face);
                    ++surface_faces;
                }
            }

            if (surface_faces == 0) {
                spdlog::error("Contact {}: surface {} produced no exterior faces "
                              "(no solid elements or no boundary faces).",
                              cid.value, s);
                return false;
            }

            // Dedup surface node lists, preserving first-occurrence order
            auto& surface_nodes = csd.surfaces[s].nodes;
            std::unordered_set<entt::entity> unique_nodes;
            std::vector<entt::entity> deduped;
            deduped.reserve(surface_nodes.size());
            for (entt::entity node : surface_nodes) {
                if (unique_nodes.insert(node).second) {
                    deduped.push_back(node);
                }
            }
            surface_nodes.swap(deduped);

            spdlog::debug("Contact {}: surface {} -> {} exterior face(s), {} node(s)",
                          cid.value, s, surface_faces, surface_nodes.size());
        }

        // Union of all surface nodes (the slave candidate pool, deduped)
        {
            std::unordered_set<entt::entity> seen;
            for (const auto& surface : csd.surfaces) {
                for (entt::entity node : surface.nodes) {
                    if (seen.insert(node).second) {
                        csd.nodes.push_back(node);
                    }
                }
            }
        }

        csd.search_cell_size = std::max(cell_size, 1.0e-12);
        spdlog::info("Contact {}: materialized {} surface(s), {} exterior face(s), "
                     "{} exclusion pair(s), cell size {:.6g}",
                     cid.value, csd.surfaces.size(), csd.faces.size(),
                     csd.excluded_pairs.size(), csd.search_cell_size);
        collection->contacts.push_back(std::move(csd));
    }

    registry.ctx().emplace<ContactSurfaceCollection>(std::move(*collection));
    return true;
}
