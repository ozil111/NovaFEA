// system/contact/ContactPreprocessGeometry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

// Geometric helpers shared by the contact preprocessing flows (general
// contact, penalty tie, mortar tie and mortar contact). Internal to the
// preprocessors; not part of the public contact interface.

#include <array>
#include <vector>

#include <entt/entt.hpp>
#include <Eigen/Dense>

#include "ContactSurfaceData.h"  // ContactSurfaceData::Face
#include "TopologyData.h"        // FaceKey

namespace contact_preprocess {

// One exterior face of an eleset, element-local node ordering.
struct TieFace {
    std::array<entt::entity, 4> nodes{};
    int nnodes = 0;
    entt::entity parent_element = entt::null;
};

// Extract all exterior faces (shared by exactly one element) of an eleset.
// With a non-empty (element, Abaqus face id) selection, return exactly the
// selected faces instead (bypassing the exterior-face test).
std::vector<TieFace> extract_exterior_faces(entt::registry& registry,
                                            TopologyData& topology,
                                            entt::entity eleset_entity,
                                            const std::vector<std::pair<entt::entity, int>>& selection = {});

// Reference-configuration position of a node as an Eigen vector.
Eigen::Vector3d node_pos(entt::registry& registry, entt::entity node);

// Largest pairwise node distance of a face (initial configuration); used as the
// bucket-search cell size so every face fits in a small number of grid cells.
double max_face_extent(const ContactSurfaceData::Face& face,
                       entt::registry& registry);

// Use the material side of the surface for orientation inference, even when
// the other surface is an explicit zero-gap face lying on the same plane.
Eigen::Vector3d tie_body_centroid(entt::registry& registry,
                                  const std::vector<TieFace>& faces);

// Geometrically outward unit normal of a face (oriented by its parent element
// centroid); zero vector for a degenerate face.
Eigen::Vector3d face_outward_normal(entt::registry& registry,
                                    const TieFace& face);

// Largest pairwise node distance of a face (reference configuration).
double tie_face_extent(entt::registry& registry, const TieFace& face);

}  // namespace contact_preprocess
