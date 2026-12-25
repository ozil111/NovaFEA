// system/contact/ContactPreprocessGeometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "contact/ContactPreprocessGeometry.h"

#include "components/mesh_components.h"
#include "element/FormulationRegistry.h"
#include "mesh/TopologySystems.h"
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace contact_preprocess {

// Extract all exterior faces (shared by exactly one element) of an eleset.
std::vector<TieFace> extract_exterior_faces(entt::registry& registry,
                                            TopologyData& topology,
                                            entt::entity eleset_entity,
                                            const std::vector<std::pair<entt::entity, int>>& selection,
                                            bool include_mids) {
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
        // Full face node lists (edge midnodes included for C3D10/C3D20) in the
        // same local face order: the corner entries stay identical, so the
        // selection/topology tests below keep using the corner face.
        std::vector<FaceKey> full_faces;
        if (include_mids) {
            try {
                full_faces = TopologySystems::get_face_nodes_quadratic(node_ids, etype);
            } catch (const std::exception&) {
                full_faces.clear();
            }
            if (full_faces.size() != elem_faces.size()) {
                full_faces.clear();  // fall back to corner faces
            }

            if (!full_faces.empty() && etype == 310 && node_ids.size() == 10) {
                static constexpr int kMids[6][2] = {{0, 1}, {1, 2}, {0, 2},
                                                    {0, 3}, {1, 3}, {2, 3}};
                static constexpr int kCorners[4][3] = {{0, 1, 2},
                                                       {0, 3, 1},
                                                       {1, 3, 2},
                                                       {2, 3, 0}};
                for (size_t local = 0; local < full_faces.size(); ++local) {
                    int c[3] = {kCorners[local][0], kCorners[local][1],
                                kCorners[local][2]};
                    std::sort(c, c + 3);
                    auto mid = [&](int a, int b) {
                        const int lo = std::min(a, b);
                        const int hi = std::max(a, b);
                        for (int m = 0; m < 6; ++m) {
                            if (kMids[m][0] == lo && kMids[m][1] == hi) {
                                return node_ids[static_cast<size_t>(4 + m)];
                            }
                        }
                        return NodeID{};
                    };
                    full_faces[local] = FaceKey{node_ids[static_cast<size_t>(c[0])],
                                                node_ids[static_cast<size_t>(c[1])],
                                                node_ids[static_cast<size_t>(c[2])],
                                                mid(c[0], c[1]), mid(c[1], c[2]),
                                                mid(c[2], c[0])};
                }
            }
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
            const FaceKey& out_nodes =
                full_faces.empty() ? face_nodes : full_faces[local];
            if (out_nodes.size() < 3 || out_nodes.size() > 8) {
                continue;
            }
            TieFace face;
            face.nnodes = static_cast<int>(out_nodes.size());
            bool resolved = true;
            for (int i = 0; i < face.nnodes; ++i) {
                auto it = id_to_entity.find(out_nodes[static_cast<size_t>(i)]);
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
    Eigen::Vector3d face_centroid = Eigen::Vector3d::Zero();
    for (int i = 0; i < face.nnodes; ++i) {
        face_centroid += node_pos(registry, face.nodes[static_cast<size_t>(i)]);
    }
    face_centroid /= static_cast<double>(face.nnodes);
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

ContactPreprocessor::GeometryBindingResolver tie_geometry_binding_resolver(
    entt::registry& registry,
    const ContactPreprocessor::GeometryBindingResolver& geometry_binding) {
    if (geometry_binding) {
        return geometry_binding;
    }
    return [&registry](entt::entity element)
        -> const element::geometry_check::GeometrySpec* {
        const formulation::Definition* definition =
            formulation::resolve_element(registry, element, nullptr, nullptr);
        return definition != nullptr ? formulation::geometry_spec(*definition)
                                     : nullptr;
    };
}

bool valid_tie_element_geometry(
    entt::entity element,
    const ContactPreprocessor::GeometryBindingResolver& geometry_for_element,
    const std::vector<Eigen::Vector3d>& candidate,
    element::geometry_check::GeometryCheckResult* result) {
    using namespace element::geometry_check;
    const GeometrySpec* spec =
        geometry_for_element ? geometry_for_element(element) : nullptr;
    if (spec == nullptr) {
        if (result) {
            *result = GeometryCheckResult{};
            result->ok = false;
            result->kind = FailureKind::Unsupported;
            result->point_label = "missing geometry binding";
        }
        return false;
    }
    const GeometryCheckResult check = check_element(*spec, candidate);
    if (result) *result = check;
    return check.ok;
}

}  // namespace contact_preprocess
