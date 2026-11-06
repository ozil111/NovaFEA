// system/contact/ContactPreprocessor.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "contact/ContactPreprocessor.h"

#include "contact/ContactGeometry.h"
#include "contact/TieMortar.h"
#include "DataContext.h"
#include "TopologyData.h"
#include "DofMap.h"
#include "components/contact_components.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "mesh/TopologySystems.h"
#include <spdlog/spdlog.h>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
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
        csd.friction_coefficient = general.friction_coefficient;
        csd.shear_stiffness_scale = general.shear_stiffness_scale;
        csd.augmented_lagrange = general.augmented_lagrange;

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

// ============================================================================
// Tie preprocessing: freeze slave->master projections in the reference config
// ============================================================================

namespace {

// One exterior face of an eleset, element-local node ordering.
struct TieFace {
    std::array<entt::entity, 4> nodes{};
    int nnodes = 0;
    entt::entity parent_element = entt::null;
};

// Extract all exterior faces (shared by exactly one element) of an eleset.
std::vector<TieFace> extract_exterior_faces(entt::registry& registry,
                                            TopologyData& topology,
                                            entt::entity eleset_entity,
                                            const std::vector<std::pair<entt::entity, int>>& selection = {}) {
    std::vector<TieFace> faces;
    if (!registry.all_of<Component::ElementSetMembers>(eleset_entity)) {
        return faces;
    }
    const auto& members =
        registry.get<Component::ElementSetMembers>(eleset_entity).members;
    for (entt::entity element : members) {
        if (!registry.all_of<Component::Connectivity, Component::ElementType>(element)) {
            continue;
        }
        const auto& conn = registry.get<Component::Connectivity>(element).nodes;
        const int etype = registry.get<Component::ElementType>(element).type_id;

        std::vector<NodeID> node_ids;
        node_ids.reserve(conn.size());
        for (entt::entity node : conn) {
            node_ids.push_back(registry.get<Component::NodeUid>(node).value);
        }
        std::vector<FaceKey> elem_faces;
        try {
            elem_faces = TopologySystems::get_faces_from_element(node_ids, etype);
        } catch (const std::exception&) {
            continue;  // unknown element type: no faces
        }
        std::unordered_map<NodeID, entt::entity> id_to_entity;
        id_to_entity.reserve(conn.size());
        for (size_t i = 0; i < conn.size(); ++i) {
            id_to_entity[node_ids[i]] = conn[i];
        }

        for (size_t local = 0; local < elem_faces.size(); ++local) {
            const auto& face_nodes = elem_faces[local];
            if (!selection.empty()) {
                // Topology's hex face order differs from Abaqus S1..S6.
                static constexpr int hex_face_ids[] = {1, 2, 3, 5, 6, 4};
                const int face_id = (etype == 308 || etype == 320)
                    ? hex_face_ids[local] : static_cast<int>(local + 1);
                if (std::find(selection.begin(), selection.end(),
                              std::make_pair(element, face_id)) == selection.end()) {
                    continue;
                }
            }
            if (face_nodes.size() < 3 || face_nodes.size() > 4) {
                continue;
            }
            FaceKey sorted_ids(face_nodes);
            std::sort(sorted_ids.begin(), sorted_ids.end());
            auto fid_it = topology.face_key_to_id.find(sorted_ids);
            if (fid_it == topology.face_key_to_id.end()) {
                continue;
            }
            if (selection.empty() && topology.face_to_elements[fid_it->second].size() != 1) {
                continue;  // interior face
            }
            TieFace face;
            face.nnodes = static_cast<int>(face_nodes.size());
            bool resolved = true;
            for (int i = 0; i < face.nnodes; ++i) {
                auto it = id_to_entity.find(face_nodes[static_cast<size_t>(i)]);
                if (it == id_to_entity.end()) { resolved = false; break; }
                face.nodes[static_cast<size_t>(i)] = it->second;
            }
            if (!resolved) {
                continue;
            }
            face.parent_element = element;
            faces.push_back(face);
        }
    }
    return faces;
}

Eigen::Vector3d node_pos(entt::registry& registry, entt::entity node) {
    const auto& p = registry.get<Component::Position>(node);
    return {p.x, p.y, p.z};
}

// Check candidate reference geometry before committing an ADJUST move. Use
// relative, normalized coordinates to keep the sign check independent of units
// and of the model's distance from the origin.
bool valid_tie_element_geometry(std::vector<Eigen::Vector3d> x) {
    if (x.size() != 4 && x.size() != 8) {
        return false;
    }
    const Eigen::Vector3d origin = x.front();
    double scale = 0.0;
    for (auto& p : x) {
        p -= origin;
        if (!p.allFinite()) return false;
        scale = std::max(scale, p.norm());
    }
    if (!(scale > 0.0) || !std::isfinite(scale)) return false;
    for (auto& p : x) p /= scale;
    auto positive = [](const Eigen::Matrix3d& jac) {
        const double det = jac.determinant();
        return std::isfinite(det) && det > 0.0;
    };
    if (x.size() == 4) {
        Eigen::Matrix3d jac;
        for (int j = 0; j < 3; ++j) jac.col(j) = x[j + 1] - x[0];
        return positive(jac);
    }
    constexpr int signs[8][3] = {
        {-1,-1,-1}, {1,-1,-1}, {1,1,-1}, {-1,1,-1},
        {-1,-1,1}, {1,-1,1}, {1,1,1}, {-1,1,1}};
    auto check_at = [&](double r, double s, double t) {
        Eigen::Matrix3d jac = Eigen::Matrix3d::Zero();
        for (size_t a = 0; a < 8; ++a) {
            const auto& q = signs[a];
            jac.col(0) += x[a] * (q[0] * (1 + q[1]*s) * (1 + q[2]*t) / 8.0);
            jac.col(1) += x[a] * (q[1] * (1 + q[0]*r) * (1 + q[2]*t) / 8.0);
            jac.col(2) += x[a] * (q[2] * (1 + q[0]*r) * (1 + q[1]*s) / 8.0);
        }
        return positive(jac);
    };
    if (!check_at(0, 0, 0)) return false;
    // A positive center alone misses local inversion in a distorted hex.
    const double g = 1.0 / std::sqrt(3.0);
    for (const auto& q : signs) {
        if (!check_at(q[0]*g, q[1]*g, q[2]*g) ||
            !check_at(q[0], q[1], q[2])) return false;
    }
    return true;
}

// Use the material side of the surface for orientation inference, even when
// the other surface is an explicit zero-gap face lying on the same plane.
Eigen::Vector3d tie_body_centroid(entt::registry& registry,
                                  const std::vector<TieFace>& faces) {
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    std::unordered_set<entt::entity> seen;
    for (const auto& face : faces) {
        for (auto node : registry.get<Component::Connectivity>(face.parent_element).nodes) {
            if (seen.insert(node).second) center += node_pos(registry, node);
        }
    }
    return center / static_cast<double>(seen.size());
}

// Geometrically outward unit normal of a face (oriented by its parent element
// centroid); zero vector for a degenerate face.
Eigen::Vector3d face_outward_normal(entt::registry& registry,
                                    const TieFace& face) {
    const Eigen::Vector3d a = node_pos(registry, face.nodes[0]);
    const Eigen::Vector3d b = node_pos(registry, face.nodes[1]);
    const Eigen::Vector3d c = node_pos(registry, face.nodes[2]);
    Eigen::Vector3d n = (b - a).cross(c - a);
    const double area2 = n.norm();
    if (area2 < 1.0e-300) {
        return Eigen::Vector3d::Zero();
    }
    n /= area2;
    const Eigen::Vector3d face_centroid =
        (a + b + c + (face.nnodes == 4 ? node_pos(registry, face.nodes[3])
                                       : Eigen::Vector3d::Zero())) /
        static_cast<double>(face.nnodes);
    Eigen::Vector3d elem_centroid = Eigen::Vector3d::Zero();
    const auto& conn =
        registry.get<Component::Connectivity>(face.parent_element).nodes;
    for (entt::entity node : conn) {
        elem_centroid += node_pos(registry, node);
    }
    elem_centroid /= static_cast<double>(conn.size());
    if (n.dot(face_centroid - elem_centroid) < 0.0) {
        n = -n;
    }
    return n;
}

// Largest pairwise node distance of a face (reference configuration).
double tie_face_extent(entt::registry& registry, const TieFace& face) {
    double extent = 0.0;
    for (int i = 0; i < face.nnodes; ++i) {
        const Eigen::Vector3d a = node_pos(registry, face.nodes[static_cast<size_t>(i)]);
        for (int j = i + 1; j < face.nnodes; ++j) {
            const Eigen::Vector3d b = node_pos(registry, face.nodes[static_cast<size_t>(j)]);
            extent = std::max(extent, (a - b).norm());
        }
    }
    return extent;
}

// Characteristic length of the face's parent element (see TiePairData::Pair).
double parent_element_h_char(entt::registry& registry, entt::entity element) {
    const auto& conn = registry.get<Component::Connectivity>(element).nodes;
    const Eigen::Vector3d x1 = node_pos(registry, conn[0]);
    double volume = 0.0;
    if (conn.size() == 8) {
        volume = std::abs((node_pos(registry, conn[1]) - x1)
                              .cross(node_pos(registry, conn[3]) - x1)
                              .dot(node_pos(registry, conn[4]) - x1));
    } else if (conn.size() == 4) {
        volume = std::abs((node_pos(registry, conn[1]) - x1)
                              .cross(node_pos(registry, conn[2]) - x1)
                              .dot(node_pos(registry, conn[3]) - x1)) / 6.0;
    } else {
        return 0.0;
    }
    return std::cbrt(volume);
}

// Closest distance from p to a segment [a, b].
double segment_distance(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                        const Eigen::Vector3d& p) {
    const Eigen::Vector3d ab = b - a;
    const double denom = ab.dot(ab);
    if (denom < 1.0e-300) {
        return (p - a).norm();
    }
    const double t = std::clamp((p - a).dot(ab) / denom, 0.0, 1.0);
    return (p - (a + t * ab)).norm();
}

// Closest-point distance from p to a triangle (plane projection when inside,
// closest edge otherwise).
double triangle_distance(const Eigen::Vector3d& ta, const Eigen::Vector3d& tb,
                         const Eigen::Vector3d& tc, const Eigen::Vector3d& p) {
    const Eigen::Vector3d n_raw = (tb - ta).cross(tc - ta);
    const double area2 = n_raw.norm();
    if (area2 < 1.0e-300) {
        return std::min(segment_distance(ta, tb, p),
                        std::min(segment_distance(tb, tc, p),
                                 segment_distance(tc, ta, p)));
    }
    const Eigen::Vector3d n = n_raw / area2;
    const Eigen::Vector3d q = p - (p - ta).dot(n) * n;
    const Eigen::Vector3d v0 = tb - ta;
    const Eigen::Vector3d v1 = tc - ta;
    const double d00 = v0.dot(v0), d01 = v0.dot(v1), d11 = v1.dot(v1);
    const double denom = d00 * d11 - d01 * d01;
    if (std::abs(denom) < 1.0e-300) {
        return (p - ta).norm();
    }
    const Eigen::Vector3d v2 = q - ta;
    const double w_b = (d11 * v2.dot(v0) - d01 * v2.dot(v1)) / denom;
    const double w_c = (d00 * v2.dot(v1) - d01 * v2.dot(v0)) / denom;
    const double w_a = 1.0 - w_b - w_c;
    if (w_a >= 0.0 && w_b >= 0.0 && w_c >= 0.0) {
        return (p - q).norm();
    }
    return std::min(segment_distance(ta, tb, p),
                    std::min(segment_distance(tb, tc, p),
                             segment_distance(tc, ta, p)));
}

// Closest-point distance from p to a face polygon (clamped to the boundary).
double clamped_face_distance(entt::registry& registry, const TieFace& face,
                             const Eigen::Vector3d& p) {
    const Eigen::Vector3d a = node_pos(registry, face.nodes[0]);
    const Eigen::Vector3d b = node_pos(registry, face.nodes[1]);
    const Eigen::Vector3d c = node_pos(registry, face.nodes[2]);
    if (face.nnodes == 3) {
        return triangle_distance(a, b, c, p);
    }
    const Eigen::Vector3d d = node_pos(registry, face.nodes[3]);
    return std::min(triangle_distance(a, b, c, p),
                    triangle_distance(a, c, d, p));
}

} // namespace

bool ContactPreprocessor::build_tie_pairs(entt::registry& registry) {
    auto tie_view = registry.view<Component::ContactID, Component::ContactTie>();
    if (tie_view.size_hint() == 0) {
        return true;
    }

    // --- Ensure TopologyData exists (lazy, same policy as the runners) ---
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("ContactPreprocessor: TopologyData not found, building topology...");
        TopologySystems::extract_topology(registry);
    }
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();
    if (topology.element_to_body.empty()) {
        TopologySystems::find_continuous_bodies(registry);
    }

    const ContactCoordFn coord = position_coord_fn(registry);
    auto collection = std::make_unique<TiePairCollection>();

    for (auto [entity, cid, tie] : tie_view.each()) {
        if (tie.mortar_elimination) {
            continue;  // handled by build_tie_mortar (dual mortar S2S)
        }
        TiePairData data;
        data.ctid = cid.value;

        // --- Master faces + reference centroid of the master surface nodes ---
        const std::vector<TieFace> master_faces =
            extract_exterior_faces(registry, topology, tie.master_eleset, tie.master_faces);
        if (master_faces.empty()) {
            spdlog::error("Tie {}: master eleset produced no exterior faces "
                          "(empty eleset, no solid elements or no boundary faces).",
                          cid.value);
            return false;
        }
        const Eigen::Vector3d master_centroid = tie_body_centroid(registry, master_faces);

        double max_master_extent = 0.0;
        for (const TieFace& face : master_faces) {
            max_master_extent = std::max(max_master_extent, tie_face_extent(registry, face));
        }
        data.position_tolerance = (tie.position_tolerance > 0.0)
                                      ? tie.position_tolerance
                                      : 0.25 * max_master_extent;

        // --- Slave candidates: nodes of slave faces pointing toward master ---
        // Wrap TieFace into ContactSurfaceData::Face so ContactGeometry's
        // projection can be reused directly.
        auto as_contact_face = [](const TieFace& tf) {
            ContactSurfaceData::Face f;
            f.nnodes = tf.nnodes;
            f.nodes = tf.nodes;
            f.parent_element = tf.parent_element;
            f.owner_surface = -1;
            f.body = -1;
            return f;
        };

        const std::vector<TieFace> slave_faces =
            extract_exterior_faces(registry, topology, tie.slave_eleset, tie.slave_faces);
        if (slave_faces.empty()) {
            spdlog::error("Tie {}: slave eleset produced no exterior faces.",
                          cid.value);
            return false;
        }

        // Slave-side reference modulus: material of the slave eleset's first
        // element with a usable material mapping.
        double e_ref = 0.0;
        {
            const auto& members =
                registry.get<Component::ElementSetMembers>(tie.slave_eleset).members;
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
                    e_ref = registry.get<Component::LinearElasticParams>(mat).E;
                    break;
                }
            }
            if (e_ref <= 0.0) {
                spdlog::error("Tie {}: slave eleset has no element with a "
                              "LinearElastic material for the penalty stiffness.",
                              cid.value);
                return false;
            }
        }

        // Wrap master faces once for projection
        std::vector<ContactSurfaceData::Face> master_contact_faces;
        master_contact_faces.reserve(master_faces.size());
        for (const TieFace& tf : master_faces) {
            master_contact_faces.push_back(as_contact_face(tf));
        }

        size_t candidate_count = 0;
        std::unordered_set<entt::entity> seen_candidates;
        for (const TieFace& slave_face : slave_faces) {
            // Orientation filter: only faces whose outward normal points
            // toward the master surface are interface candidates.
            const Eigen::Vector3d n_out = face_outward_normal(registry, slave_face);
            if (n_out.norm() < 0.5) {
                continue;  // degenerate face
            }
            Eigen::Vector3d face_centroid = Eigen::Vector3d::Zero();
            for (int i = 0; i < slave_face.nnodes; ++i) {
                face_centroid += node_pos(registry, slave_face.nodes[static_cast<size_t>(i)]);
            }
            face_centroid /= static_cast<double>(slave_face.nnodes);
            if (tie.slave_faces.empty() &&
                n_out.dot(master_centroid - face_centroid) <= 0.0) {
                continue;  // face on the far side of the slave body
            }

            for (int i = 0; i < slave_face.nnodes; ++i) {
                const entt::entity node = slave_face.nodes[static_cast<size_t>(i)];
                if (!seen_candidates.insert(node).second) {
                    continue;  // node shared by several candidate faces
                }
                ++candidate_count;
                const Eigen::Vector3d p = node_pos(registry, node);

                // Closest master face with an in-polygon plane projection
                // (min signed distance; face order tie-break is deterministic).
                int best_face = -1;
                ProjectionResult best_proj;
                for (size_t fi = 0; fi < master_contact_faces.size(); ++fi) {
                    const ProjectionResult proj = ContactGeometry::project_node_to_face(
                        registry, master_contact_faces[fi], p.x(), p.y(), p.z(), coord);
                    if (!proj.valid || proj.gap < -1.0e-9) {
                        continue;  // projection outside polygon or node inside the body
                    }
                    if (best_face < 0 || proj.gap < best_proj.gap) {
                        best_face = static_cast<int>(fi);
                        best_proj = proj;
                    }
                }

                const bool tied = best_face >= 0 && best_proj.gap <= data.position_tolerance;
                if (!tied) {
                    // Diagnosability: clamped distance to the master surface
                    double d_clamped = 1.0e300;
                    for (const TieFace& mf : master_faces) {
                        d_clamped = std::min(d_clamped,
                                             clamped_face_distance(registry, mf, p));
                    }
                    const int nid = registry.get<Component::NodeUid>(node).value;
                    spdlog::warn("Tie {}: node {} is an untied slave node "
                                 "(distance {:.6g} > position_tolerance {:.6g}); "
                                 "it will not follow the master surface.",
                                 cid.value, nid, d_clamped, data.position_tolerance);
                    data.untied_nodes.push_back(node);
                    continue;
                }

                TiePairData::Pair pair;
                pair.slave_node = node;
                const ContactSurfaceData::Face& mf = master_contact_faces[static_cast<size_t>(best_face)];
                for (int j = 0; j < mf.nnodes; ++j) {
                    pair.master_nodes[static_cast<size_t>(j)] = mf.nodes[static_cast<size_t>(j)];
                    pair.weights[static_cast<size_t>(j)] = best_proj.weights[static_cast<size_t>(j)];
                }
                Eigen::Vector3d master_disp0 = Eigen::Vector3d::Zero();
                for (int j = 0; j < mf.nnodes; ++j) {
                    master_disp0 += best_proj.weights[static_cast<size_t>(j)] *
                                    node_pos(registry, mf.nodes[static_cast<size_t>(j)]);
                }
                const Eigen::Vector3d offset = p - master_disp0;
                pair.initial_offset = {offset.x(), offset.y(), offset.z()};
                pair.penalty = tie.stiffness_scale * e_ref *
                               parent_element_h_char(registry, mf.parent_element);
                data.pairs.push_back(pair);
            }
        }

        spdlog::info("Tie {}: tied {} of {} candidate slave node(s), {} untied, "
                     "position_tolerance {:.6g}",
                     data.ctid, data.pairs.size(), candidate_count,
                     data.untied_nodes.size(), data.position_tolerance);
        collection->ties.push_back(std::move(data));
    }

    registry.ctx().emplace<TiePairCollection>(std::move(*collection));
    return true;
}

// ============================================================================
// Dual mortar S2S tie preprocessing (Puso 2004)
// ============================================================================

bool ContactPreprocessor::build_tie_mortar(entt::registry& registry) {
    auto tie_view = registry.view<Component::ContactID, Component::ContactTie>();
    bool any_mortar = false;
    for (auto [entity, cid, tie] : tie_view.each()) {
        if (tie.mortar_elimination) {
            any_mortar = true;
            break;
        }
    }
    if (!any_mortar) {
        return true;
    }

    // --- Ensure TopologyData exists (lazy, same policy as the runners) ---
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("ContactPreprocessor: TopologyData not found, building topology...");
        TopologySystems::extract_topology(registry);
    }
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();

    auto collection = std::make_unique<TieMortarCollection>();

    for (auto [entity, cid, tie] : tie_view.each()) {
        if (!tie.mortar_elimination) {
            continue;  // penalty N2S: handled by build_tie_pairs
        }
        TieMortarData data;
        data.ctid = cid.value;

        const std::vector<TieFace> master_faces =
            extract_exterior_faces(registry, topology, tie.master_eleset, tie.master_faces);
        if (master_faces.empty()) {
            spdlog::error("Tie {}: master eleset produced no exterior faces "
                          "(empty eleset, no solid elements or no boundary faces).",
                          cid.value);
            return false;
        }
        const std::vector<TieFace> slave_faces =
            extract_exterior_faces(registry, topology, tie.slave_eleset, tie.slave_faces);
        if (slave_faces.empty()) {
            spdlog::error("Tie {}: slave eleset produced no exterior faces.",
                          cid.value);
            return false;
        }

        // Master-surface centroid for the orientation filter (same policy as
        // build_tie_pairs: only slave faces pointing toward the master side
        // form the interface).
        const Eigen::Vector3d master_centroid = tie_body_centroid(registry, master_faces);

        // Interface facets + node ids in one integer space (slave ids first,
        // then master ids; deterministic first-appearance order).
        std::vector<mortar::Facet> slave_facets;
        std::vector<std::array<int, 4>> slave_nodes;
        std::vector<mortar::Facet> master_facets;
        std::vector<std::array<int, 4>> master_nodes;
        std::vector<entt::entity> id_to_entity;
        std::unordered_map<entt::entity, int> entity_to_id;
        auto intern = [&](entt::entity node) {
            auto it = entity_to_id.find(node);
            if (it != entity_to_id.end()) {
                return it->second;
            }
            const int id = static_cast<int>(id_to_entity.size());
            entity_to_id.emplace(node, id);
            id_to_entity.push_back(node);
            return id;
        };
        auto push_facet = [&](const TieFace& face,
                              std::vector<mortar::Facet>& facets,
                              std::vector<std::array<int, 4>>& nodes) {
            mortar::Facet f;
            f.nnodes = face.nnodes;
            std::array<int, 4> ids{};
            for (int i = 0; i < face.nnodes; ++i) {
                f.x[static_cast<size_t>(i)] = node_pos(registry, face.nodes[static_cast<size_t>(i)]);
                ids[static_cast<size_t>(i)] = intern(face.nodes[static_cast<size_t>(i)]);
            }
            facets.push_back(f);
            nodes.push_back(ids);
        };

        for (const TieFace& slave_face : slave_faces) {
            const Eigen::Vector3d n_out = face_outward_normal(registry, slave_face);
            if (n_out.norm() < 0.5) {
                continue;  // degenerate face
            }
            Eigen::Vector3d face_centroid = Eigen::Vector3d::Zero();
            for (int i = 0; i < slave_face.nnodes; ++i) {
                face_centroid += node_pos(registry, slave_face.nodes[static_cast<size_t>(i)]);
            }
            face_centroid /= static_cast<double>(slave_face.nnodes);
            if (tie.slave_faces.empty() &&
                n_out.dot(master_centroid - face_centroid) <= 0.0) {
                continue;  // face on the far side of the slave body
            }
            push_facet(slave_face, slave_facets, slave_nodes);
        }
        const Eigen::Vector3d slave_centroid = tie_body_centroid(registry, slave_faces);
        for (const TieFace& master_face : master_faces) {
            if (tie.master_faces.empty()) {
                // Infer both sides of an interface. Merely padding AABBs
                // also admits the back face of a thin master solid; after
                // projection that face would duplicate the coverage.
                Eigen::Vector3d center = Eigen::Vector3d::Zero();
                for (int i = 0; i < master_face.nnodes; ++i) {
                    center += node_pos(registry, master_face.nodes[i]);
                }
                center /= static_cast<double>(master_face.nnodes);
                if (face_outward_normal(registry, master_face).dot(
                        slave_centroid - center) <= 0.0) {
                    continue;
                }
            }
            push_facet(master_face, master_facets, master_nodes);
        }
        if (slave_facets.empty() || master_facets.empty()) {
            spdlog::error("Tie {}: no slave interface faces pointing toward the "
                          "master surface (orientation filter).", cid.value);
            return false;
        }

        // Pair-screen tolerance: the tie position tolerance (default 0.25 x
        // max master face extent, same resolution as the penalty path) so
        // parallel interfaces with an initial normal gap are not rejected by
        // the AABB screen (the pair integration itself projects the master
        // facet onto the slave plane).
        double screen_tol = tie.position_tolerance;
        if (screen_tol <= 0.0) {
            double max_extent = 0.0;
            for (const TieFace& face : master_faces) {
                max_extent = std::max(max_extent,
                                      tie_face_extent(registry, face));
            }
            screen_tol = 0.25 * max_extent;
        }

        tiemortar::TieWeights w = tiemortar::assemble_tie_weights(
            slave_facets, slave_nodes, master_facets, master_nodes, 7,
            screen_tol, tie.tie_integration == "equal_weight");
        if (!w.error.empty()) {
            spdlog::error("Tie {}: {}", cid.value, w.error);
            return false;
        }

        for (size_t k : w.degenerate_facets) {
            spdlog::warn("Tie {}: slave facet {} is degenerate (dual basis "
                         "failed); its nodes are not tied.", cid.value, k);
        }
        for (int id : w.untied) {
            const int nid = registry.get<Component::NodeUid>(
                id_to_entity[static_cast<size_t>(id)]).value;
            spdlog::warn("Tie {}: node {} is an untied slave node "
                         "(no master coverage of its support); "
                         "it will not follow the master surface.",
                         cid.value, nid);
            data.untied_nodes.push_back(id_to_entity[static_cast<size_t>(id)]);
        }

        for (const auto& row : w.rows) {
            TieMortarData::Row r;
            r.slave_node = id_to_entity[static_cast<size_t>(row.slave)];
            r.master_nodes.reserve(row.masters.size());
            r.weights.reserve(row.weights.size());
            for (size_t i = 0; i < row.masters.size(); ++i) {
                r.master_nodes.push_back(
                    id_to_entity[static_cast<size_t>(row.masters[i])]);
                r.weights.push_back(row.weights[i]);
            }
            // Retained-gap coupling only exists while the gap is kept: with
            // ADJUST the Eq. 26 relocation (alpha=1) puts each slave node
            // exactly at sum W_AB X_B (zero retained gap), so the coupling
            // is identically zero and is not carried over.
            if (!tie.adjust) {
                r.offset_master_nodes.reserve(row.offset_masters.size());
                r.offset_weights.reserve(row.offset_weights.size());
                for (size_t i = 0; i < row.offset_masters.size(); ++i) {
                    r.offset_master_nodes.push_back(
                        id_to_entity[static_cast<size_t>(row.offset_masters[i])]);
                    r.offset_weights.push_back(row.offset_weights[i]);
                }
            }
            data.rows.push_back(std::move(r));
            if (row.diag_mass > 0.0) {
                data.max_offdiag_mass_ratio =
                    std::max(data.max_offdiag_mass_ratio,
                             row.offdiag_mass / row.diag_mass);
            }
        }
        if (data.max_offdiag_mass_ratio > 1e-6) {
            spdlog::warn("Tie {}: incomplete slave-side coverage detected "
                         "(max off-diagonal dual mass ratio {:.3g}); the "
                         "eliminated constraints are an approximation outside "
                         "the flat/complete-coverage scope.",
                         cid.value, data.max_offdiag_mass_ratio);
        }

        // Mesh initialization (Puso 2004 Eq. 26, alpha=1): with ADJUST the
        // tied slave nodes move to the mortar-weighted master position so
        // the adjusted reference geometry satisfies the same fixed weights
        // used by the elimination. Side effect on Component::Position —
        // callers must run this before anything geometry-dependent.
        if (tie.adjust) {
            // Original coordinates of every node attached to the slave-side
            // exterior-face parent elements (for the 80% edge diagnostic).
            std::unordered_set<entt::entity> slave_parents;
            for (const TieFace& face : slave_faces) {
                slave_parents.insert(face.parent_element);
            }
            std::unordered_map<entt::entity, Eigen::Vector3d> x0;
            for (entt::entity element : slave_parents) {
                for (entt::entity node :
                     registry.get<Component::Connectivity>(element).nodes) {
                    x0.emplace(node, node_pos(registry, node));
                }
            }

            std::vector<mortar::Vec3> positions(id_to_entity.size());
            for (size_t i = 0; i < id_to_entity.size(); ++i) {
                positions[i] = node_pos(registry, id_to_entity[i]);
            }
            tiemortar::RelocationStats stats;
            if (!tiemortar::relocate_slave_nodes(w, positions, stats)) {
                spdlog::error("Tie {}: slave-node relocation failed "
                              "(invalid weight rows).", cid.value);
                return false;
            }
            std::unordered_map<entt::entity, Eigen::Vector3d> proposed;
            for (const auto& row : w.rows) {
                proposed.emplace(id_to_entity[static_cast<size_t>(row.slave)],
                                 positions[static_cast<size_t>(row.slave)]);
            }
            // Every incident solid can change, including elements which do
            // not own a selected tie face. Do not write any coordinates until
            // the complete candidate move has passed validation.
            for (auto [element, conn] : registry.view<Component::Connectivity>().each()) {
                if (std::none_of(conn.nodes.begin(), conn.nodes.end(),
                                 [&](entt::entity n) { return proposed.count(n) != 0; })) {
                    continue;
                }
                std::vector<Eigen::Vector3d> candidate;
                candidate.reserve(conn.nodes.size());
                for (entt::entity node : conn.nodes) {
                    const auto it = proposed.find(node);
                    candidate.push_back(it != proposed.end() ? it->second : node_pos(registry, node));
                }
                if (!valid_tie_element_geometry(std::move(candidate))) {
                    const auto* uid = registry.try_get<Component::ElementUid>(element);
                    spdlog::error("Tie {}: ADJUST rejected: element {} would have "
                                  "invalid reference geometry (non-positive/non-finite "
                                  "Jacobian or unsupported topology); alpha<1/shift "
                                  "correction is not implemented.",
                                  cid.value, uid ? uid->value : -1);
                    return false;
                }
            }
            for (const auto& row : w.rows) {
                const mortar::Vec3& X = positions[static_cast<size_t>(row.slave)];
                auto& p = registry.get<Component::Position>(
                    id_to_entity[static_cast<size_t>(row.slave)]);
                p.x = X.x();
                p.y = X.y();
                p.z = X.z();
            }
            data.adjust_applied = true;
            data.max_adjust_move = stats.max_move;

            // 80% edge-change heuristic from the paper's alpha rule: with
            // alpha=1 a move that alters an attached element edge by more
            // than 80% of its length signals mesh distortion (possible
            // element inversion). Diagnostic warning only; the scale-back +
            // 'shift' branch (Eqs. 27-29) stays out of scope.
            double worst_ratio = 0.0;
            entt::entity worst_node = entt::null;
            for (entt::entity element : slave_parents) {
                const auto& conn =
                    registry.get<Component::Connectivity>(element).nodes;
                auto check_edge = [&](entt::entity a, entt::entity b) {
                    const auto ia = x0.find(a);
                    const auto ib = x0.find(b);
                    if (ia == x0.end() || ib == x0.end()) {
                        return;
                    }
                    const double L0 = (ia->second - ib->second).norm();
                    if (L0 <= 0.0) {
                        return;
                    }
                    const double ratio = std::abs(
                        (node_pos(registry, a) - node_pos(registry, b)).norm() - L0) / L0;
                    if (ratio > worst_ratio) {
                        worst_ratio = ratio;
                        worst_node = a;
                    }
                };
                if (conn.size() == 8) {  // hex edges (bottom/top ring + posts)
                    for (size_t i = 0; i < 4; ++i) {
                        check_edge(conn[i], conn[(i + 1) % 4]);
                        check_edge(conn[4 + i], conn[4 + (i + 1) % 4]);
                        check_edge(conn[i], conn[4 + i]);
                    }
                } else if (conn.size() == 4) {  // tet4 edges
                    for (size_t i = 0; i < 4; ++i) {
                        for (size_t j = i + 1; j < 4; ++j) {
                            check_edge(conn[i], conn[j]);
                        }
                    }
                }
            }
            if (worst_ratio > 0.8 && worst_node != entt::null) {
                spdlog::warn("Tie {}: ADJUST moves slave node {} far enough to "
                             "change an attached element edge by {:.0f}% of "
                             "its length; likely mesh distortion (the alpha<1 "
                             "shift correction is not implemented).",
                             cid.value,
                             registry.get<Component::NodeUid>(worst_node).value,
                             100.0 * worst_ratio);
            }
            spdlog::info("Tie {}: ADJUST relocated {} slave node(s), "
                         "max move {:.3g}.",
                         cid.value, stats.relocated, stats.max_move);
        }

        spdlog::info("Tie {}: mortar tie materialized: {} tied / {} untied "
                     "slave node(s), off-diagonal ratio {:.3g}",
                     data.ctid, data.rows.size(), data.untied_nodes.size(),
                     data.max_offdiag_mass_ratio);
        collection->ties.push_back(std::move(data));
    }

    registry.ctx().emplace<TieMortarCollection>(std::move(*collection));
    return true;
}

std::vector<tiemortar::TieRow>
ContactPreprocessor::build_tie_mortar_scalar_rows(const entt::registry& registry,
                                                  const DofMap& dof_map) {
    std::vector<tiemortar::TieRow> rows;
    if (!registry.ctx().contains<TieMortarCollection>()) {
        return rows;
    }
    for (const auto& tie : registry.ctx().get<TieMortarCollection>().ties) {
        for (const auto& row : tie.rows) {
            if (!dof_map.has_node(row.slave_node)) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                tiemortar::TieRow r;
                r.slave = dof_map.get_dof_index(row.slave_node, c);
                if (r.slave < 0) {
                    continue;
                }
                // u_A,c = sum W_AB u_B,c + sum offset (c,d) u_B,d:
                // merge the same-component W weights with the retained-gap
                // coupling coefficients per master dof (sorted, no duplicates).
                std::map<int, double> merged;
                for (size_t i = 0; i < row.master_nodes.size(); ++i) {
                    const int md = dof_map.get_dof_index(row.master_nodes[i], c);
                    if (md >= 0) {
                        merged[md] += row.weights[i];
                    }
                }
                for (size_t i = 0; i < row.offset_master_nodes.size(); ++i) {
                    for (int d = 0; d < 3; ++d) {
                        const double w = row.offset_weights[i](c, d);
                        if (w == 0.0) {
                            continue;
                        }
                        const int md =
                            dof_map.get_dof_index(row.offset_master_nodes[i], d);
                        if (md >= 0) {
                            merged[md] += w;
                        }
                    }
                }
                for (const auto& [md, w] : merged) {
                    r.masters.emplace_back(md, w);
                }
                if (!r.masters.empty()) {
                    rows.push_back(std::move(r));
                }
            }
        }
    }
    return rows;
}

// ============================================================================
// Mortar segment-to-segment preprocessing (Puso & Laursen 2003)
// ============================================================================

namespace {

// Orient a face's cyclic node ordering outward (away from the parent element
// centroid): required so the Appendix-A corner edge cross products of every
// attached facet point out of the slave body and the averaged normal v_A is
// consistently oriented. Reversing the cyclic order flips the orientation.
ContactSurfaceData::Face orient_face_outward(entt::registry& registry,
                                             const TieFace& tf) {
    ContactSurfaceData::Face f;
    f.nnodes = tf.nnodes;
    f.nodes = tf.nodes;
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
            f.nodes = tf.nodes;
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
