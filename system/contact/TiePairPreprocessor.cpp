// system/contact/TiePairPreprocessor.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * ============================================================================
 * Tie preprocessing: freeze slave->master projections in the reference config
 * ============================================================================
 */
#include "contact/ContactPreprocessor.h"

#include "contact/ContactGeometry.h"
#include "contact/ContactPreprocessGeometry.h"
#include "TopologyData.h"
#include "components/contact_components.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "mesh/TopologySystems.h"
#include <spdlog/spdlog.h>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

using namespace contact_preprocess;

namespace {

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
        if (tie.method == Component::TieMethod::Elimination) {
            continue;  // S2S: build_tie_mortar; N2S: build_tie_node_to_surface
        }
        if (!tie.slave_nodes.empty()) {
            spdlog::error("Tie {}: a node-based secondary surface is only "
                          "supported with method 'elimination'.", cid.value);
            return false;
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
        // Default position tolerance follows the Abaqus *TIE defaults:
        // 5% (node-to-surface) or 10% (surface-to-surface) of the master
        // typical facet diagonal, approximated by the longest master extent.
        const double default_tolerance_fraction =
            tie.type == Component::TieType::NodeToSurface ? 0.05 : 0.10;
        data.position_tolerance = (tie.position_tolerance > 0.0)
                                      ? tie.position_tolerance
                                      : default_tolerance_fraction * max_master_extent;

        // --- Slave candidates: nodes of slave faces pointing toward master ---
        // Wrap TieFace into ContactSurfaceData::Face so ContactGeometry's
        // projection can be reused directly.
        auto as_contact_face = [](const TieFace& tf) {
            ContactSurfaceData::Face f;
            f.nnodes = tf.nnodes;
            // The penalty path requests corner faces only (<= 4 nodes).
            for (int i = 0; i < f.nnodes; ++i) {
                f.nodes[static_cast<size_t>(i)] =
                    tf.nodes[static_cast<size_t>(i)];
            }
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
