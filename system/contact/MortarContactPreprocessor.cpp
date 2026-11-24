// system/contact/MortarContactPreprocessor.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * ============================================================================
 * Mortar segment-to-segment preprocessing (Puso & Laursen 2003)
 * ============================================================================
 */
#include "contact/ContactPreprocessor.h"

#include "contact/ContactPreprocessGeometry.h"
#include "TopologyData.h"
#include "components/contact_components.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "mesh/TopologySystems.h"
#include <spdlog/spdlog.h>
#include <Eigen/Dense>
#include <algorithm>
#include <unordered_set>

using namespace contact_preprocess;

namespace {

// Orient a face's cyclic node ordering outward (away from the parent element
// centroid): required so the Appendix-A corner edge cross products of every
// attached facet point out of the slave body and the averaged normal v_A is
// consistently oriented. Reversing the cyclic order flips the orientation.
ContactSurfaceData::Face orient_face_outward(entt::registry& registry,
                                             const TieFace& tf) {
    ContactSurfaceData::Face f;
    f.nnodes = tf.nnodes;
    // Mortar contact requests corner faces only (<= 4 nodes).
    for (int i = 0; i < f.nnodes; ++i) {
        f.nodes[static_cast<size_t>(i)] = tf.nodes[static_cast<size_t>(i)];
    }
    f.parent_element = tf.parent_element;
    f.owner_surface = -1;
    f.body = -1;

    const Eigen::Vector3d a = node_pos(registry, tf.nodes[0]);
    const Eigen::Vector3d b = node_pos(registry, tf.nodes[1]);
    const Eigen::Vector3d c = node_pos(registry, tf.nodes[2]);
    const Eigen::Vector3d n_order = (b - a).cross(c - a);  // unnormalized
    const Eigen::Vector3d n_out = face_outward_normal(registry, tf);
    if (n_out.norm() < 0.5 || n_order.norm() < 1.0e-300) {
        return f;  // degenerate: leave the ordering untouched
    }
    if (n_order.dot(n_out) < 0.0) {
        // Reverse the cyclic ordering (keep the starting node).
        std::array<entt::entity, 4> flipped{};
        flipped[0] = f.nodes[0];
        flipped[1] = f.nodes[static_cast<size_t>(f.nnodes - 1)];
        flipped[2] = f.nodes[static_cast<size_t>(f.nnodes - 2)];
        flipped[3] = f.nodes[static_cast<size_t>(f.nnodes - 3)];
        f.nodes = flipped;
    }
    return f;
}

}  // namespace

bool ContactPreprocessor::build_mortar_surfaces(entt::registry& registry) {
    auto mortar_view = registry.view<Component::ContactID, Component::ContactMortar>();
    if (mortar_view.size_hint() == 0) {
        return true;
    }

    // --- Ensure TopologyData exists (lazy, same policy as the runners) ---
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("ContactPreprocessor: TopologyData not found, building topology...");
        TopologySystems::extract_topology(registry);
    }
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();

    auto collection = std::make_unique<MortarSurfaceCollection>();

    for (auto [entity, cid, mortar] : mortar_view.each()) {
        MortarSurfaceData data;
        data.ctid = cid.value;
        data.stiffness_scale = mortar.stiffness_scale;
        data.augmented_lagrange = mortar.augmented_lagrange;

        const std::vector<TieFace> slave_tf =
            extract_exterior_faces(registry, topology, mortar.slave_eleset);
        if (slave_tf.empty()) {
            spdlog::error("Mortar contact {}: slave (non-mortar) eleset "
                          "produced no exterior faces.",
                          cid.value);
            return false;
        }
        const std::vector<TieFace> master_tf =
            extract_exterior_faces(registry, topology, mortar.master_eleset);
        if (master_tf.empty()) {
            spdlog::error("Mortar contact {}: master (mortar) eleset "
                          "produced no exterior faces.",
                          cid.value);
            return false;
        }

        // Orientation filter (same policy as the tie preprocessor): keep only
        // slave faces whose outward normal points toward the master surface,
        // so the non-mortar surface is the interface (a closed eleset
        // boundary would pollute the Appendix-A averaged normals with the
        // far-side facet normals).
        Eigen::Vector3d master_centroid = Eigen::Vector3d::Zero();
        size_t master_node_count = 0;
        for (const TieFace& tf : master_tf) {
            for (int i = 0; i < tf.nnodes; ++i) {
                master_centroid += node_pos(registry, tf.nodes[static_cast<size_t>(i)]);
                ++master_node_count;
            }
        }
        master_centroid /=
            static_cast<double>(master_node_count > 0 ? master_node_count : 1);
        std::vector<TieFace> slave_oriented;
        for (const TieFace& tf : slave_tf) {
            const Eigen::Vector3d n_out = face_outward_normal(registry, tf);
            if (n_out.norm() < 0.5) {
                continue;  // degenerate face
            }
            Eigen::Vector3d fc = Eigen::Vector3d::Zero();
            for (int i = 0; i < tf.nnodes; ++i) {
                fc += node_pos(registry, tf.nodes[static_cast<size_t>(i)]);
            }
            fc /= static_cast<double>(tf.nnodes);
            if (n_out.dot(master_centroid - fc) > 0.0) {
                slave_oriented.push_back(tf);
            }
        }
        const std::vector<TieFace>& slave_filtered =
            slave_oriented.empty() ? slave_tf : slave_oriented;

        // Master-side filter: keep only mortar faces whose outward normal
        // points toward the slave surface. Without it, the far-side master
        // faces project onto the non-mortar plane with a full-overlap
        // footprint and their node coordinates (a whole body-thickness away)
        // poison the weighted gap.
        Eigen::Vector3d slave_centroid = Eigen::Vector3d::Zero();
        size_t slave_face_node_count = 0;
        for (const TieFace& tf : slave_tf) {
            for (int i = 0; i < tf.nnodes; ++i) {
                slave_centroid += node_pos(registry, tf.nodes[static_cast<size_t>(i)]);
                ++slave_face_node_count;
            }
        }
        slave_centroid /=
            static_cast<double>(slave_face_node_count > 0 ? slave_face_node_count : 1);
        std::vector<TieFace> master_oriented;
        for (const TieFace& tf : master_tf) {
            const Eigen::Vector3d n_out = face_outward_normal(registry, tf);
            if (n_out.norm() < 0.5) {
                continue;
            }
            Eigen::Vector3d fc = Eigen::Vector3d::Zero();
            for (int i = 0; i < tf.nnodes; ++i) {
                fc += node_pos(registry, tf.nodes[static_cast<size_t>(i)]);
            }
            fc /= static_cast<double>(tf.nnodes);
            if (n_out.dot(slave_centroid - fc) > 0.0) {
                master_oriented.push_back(tf);
            }
        }
        const std::vector<TieFace>& master_filtered =
            master_oriented.empty() ? master_tf : master_oriented;

        // Slave-side reference modulus (same policy as the tie preprocessor).
        {
            const auto& members =
                registry.get<Component::ElementSetMembers>(mortar.slave_eleset).members;
            for (entt::entity element : members) {
                if (!registry.all_of<Component::ElementUid>(element)) {
                    continue;
                }
                const int uid = registry.get<Component::ElementUid>(element).value;
                if (uid < 0 ||
                    static_cast<size_t>(uid) >= topology.element_uid_to_material_map.size()) {
                    continue;
                }
                const entt::entity mat =
                    topology.element_uid_to_material_map[static_cast<size_t>(uid)];
                if (mat != entt::null &&
                    registry.all_of<Component::LinearElasticParams>(mat)) {
                    data.e_ref = registry.get<Component::LinearElasticParams>(mat).E;
                    break;
                }
            }
            if (data.e_ref <= 0.0) {
                spdlog::error("Mortar contact {}: slave eleset has no element "
                              "with a LinearElastic material for the penalty "
                              "modulus.", cid.value);
                return false;
            }
        }

        // Outward-oriented slave faces + facet-corner adjacency for v_A.
        std::unordered_set<entt::entity> slave_node_set;
        double cell_size = 0.0;
        for (size_t fi = 0; fi < slave_filtered.size(); ++fi) {
            ContactSurfaceData::Face f = orient_face_outward(registry, slave_filtered[fi]);
            for (int i = 0; i < f.nnodes; ++i) {
                const entt::entity node = f.nodes[static_cast<size_t>(i)];
                data.slave_node_corners[node].push_back(
                    MortarSurfaceData::CornerRef{static_cast<int>(fi), i});
                slave_node_set.insert(node);
            }
            cell_size = std::max(cell_size, max_face_extent(f, registry));
            data.slave_faces.push_back(f);
        }
        // Deterministic node order (bitwise reproducibility, P7).
        data.slave_nodes.assign(slave_node_set.begin(), slave_node_set.end());
        std::sort(data.slave_nodes.begin(), data.slave_nodes.end(),
                  [&registry](entt::entity a, entt::entity b) {
                      return registry.get<Component::NodeUid>(a).value <
                             registry.get<Component::NodeUid>(b).value;
                  });

        for (const TieFace& tf : master_filtered) {
            ContactSurfaceData::Face f;
            f.nnodes = tf.nnodes;
            for (int i = 0; i < f.nnodes; ++i) {
                f.nodes[static_cast<size_t>(i)] =
                    tf.nodes[static_cast<size_t>(i)];
            }
            f.parent_element = tf.parent_element;
            f.owner_surface = -1;
            f.body = -1;
            cell_size = std::max(cell_size, max_face_extent(f, registry));
            data.master_faces.push_back(f);
        }
        data.search_cell_size = cell_size;

        spdlog::info("Mortar contact {}: {} non-mortar face(s) / {} node(s), "
                     "{} mortar face(s), stiffness_scale={}, normal_behavior={}",
                     data.ctid, data.slave_faces.size(), data.slave_nodes.size(),
                     data.master_faces.size(), data.stiffness_scale,
                     data.augmented_lagrange ? "augmented_lagrange" : "penalty");
        collection->contacts.push_back(std::move(data));
    }

    registry.ctx().emplace<MortarSurfaceCollection>(std::move(*collection));
    return true;
}
