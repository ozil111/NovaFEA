// system/contact/ContactGeometry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <unordered_map>
#include <vector>

#include <entt/entt.hpp>
#include <Eigen/Dense>

#include "contact/ContactPreprocessor.h"  // ContactSurfaceData::Face

/**
 * @brief Signed node-to-face projection result (shared by explicit/implicit)
 * @details gap is the signed distance along the outward face normal
 *          (negative = penetration); weights are the face-node weights of
 *          the plane projection; min_weight is 0 on the polygon boundary.
 */
struct ProjectionResult {
    bool valid = false;
    double gap = 0.0;
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    std::array<double, 4> weights{};
    double min_weight = 1.0;
};

/**
 * @brief Coordinate accessor: fills (x, y, z) of a node in the configuration
 *        the caller is working in (Component::Position for the explicit
 *        solver, x0 + u_trial buffer for the implicit solver).
 */
using ContactCoordFn = std::function<void(entt::entity, double&, double&, double&)>;

/** Coordinate accessor reading the current Component::Position (explicit path). */
ContactCoordFn position_coord_fn(entt::registry& registry);

/**
 * @brief Uniform-grid bucket index over contact faces (shared spatial search)
 * @details Faces are inserted into every grid cell their (margin-expanded)
 *          AABB overlaps; slave nodes query the cell they fall into. Hash
 *          collisions only add candidate checks, never wrong results.
 */
struct FaceBucketGrid {
    double cell = 0.0;    ///< grid cell edge length
    double margin = 0.0;  ///< AABB expansion (covers gaps up to one cell)
    std::unordered_map<std::size_t, std::vector<int>> buckets;
};

class ContactGeometry {
public:
    static std::size_t cell_hash(int ix, int iy, int iz);

    /**
     * @brief Bucket all faces by the cells their expanded AABB overlaps
     * @param cell Grid cell edge length (typically the max face extent).
     *             Faces whose AABB spans more than 64 cells per axis are
     *             skipped with a one-shot warning (diverging solution guard).
     */
    static FaceBucketGrid build_face_buckets(entt::registry& registry,
                                             const std::vector<ContactSurfaceData::Face>& faces,
                                             double cell,
                                             const ContactCoordFn& coord);

    /** Bucket list of the cell containing (x, y, z), or nullptr when empty. */
    static const std::vector<int>* query_cell(const FaceBucketGrid& grid,
                                              double x, double y, double z);

    /**
     * @brief Project a node onto a (tri or quad) master face
     * @details Quads are split into two triangles; the more penetrating one
     *          wins. The face normal is oriented outward using the parent
     *          element centroid, so the signed gap is negative iff the node
     *          lies behind the face with its plane projection inside the
     *          polygon (boundary included, eps = -1e-9).
     */
    static ProjectionResult project_node_to_face(entt::registry& registry,
                                                 const ContactSurfaceData::Face& face,
                                                 double px, double py, double pz,
                                                 const ContactCoordFn& coord);
};
