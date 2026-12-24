// system/contact/TieNodePreprocessor.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * ============================================================================
 * Node-to-surface tie preprocessing (projection shape-function weights)
 * ============================================================================
 */
#include "contact/ContactPreprocessor.h"

#include "contact/ContactPreprocessGeometry.h"
#include "contact/tie/TieNodeWeights.h"
#include "DofMap.h"
#include "TopologyData.h"
#include "components/contact_components.h"
#include "components/mesh_components.h"
#include "mesh/TopologySystems.h"
#include <spdlog/spdlog.h>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>
#include <unordered_set>

using namespace contact_preprocess;

namespace {

// ADJUST validity check of one solid element after a candidate coordinate
// move: same policy as the surface-to-surface relocation (positive Jacobian
// at the center, the Gauss points and the corners of a hex; the constant
// Jacobian of a tet). Relative, normalized coordinates keep the sign check
// independent of units and of the model's distance from the origin.
bool valid_element_geometry(std::vector<Eigen::Vector3d> x) {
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
    const double g = 1.0 / std::sqrt(3.0);
    for (const auto& q : signs) {
        if (!check_at(q[0]*g, q[1]*g, q[2]*g) ||
            !check_at(q[0], q[1], q[2])) return false;
    }
    return true;
}

} // namespace

bool ContactPreprocessor::build_tie_node_to_surface(entt::registry& registry) {
    auto tie_view = registry.view<Component::ContactID, Component::ContactTie>();
    bool any_node_tie = false;
    for (auto [entity, cid, tie] : tie_view.each()) {
        if (tie.type == Component::TieType::NodeToSurface &&
            tie.method == Component::TieMethod::Elimination) {
            any_node_tie = true;
            break;
        }
    }
    if (!any_node_tie) {
        return true;
    }

    // --- Ensure TopologyData exists (lazy, same policy as the runners) ---
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("ContactPreprocessor: TopologyData not found, building topology...");
        TopologySystems::extract_topology(registry);
    }
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();

    auto collection = std::make_unique<TieNodeCollection>();

    for (auto [entity, cid, tie] : tie_view.each()) {
        if (tie.type != Component::TieType::NodeToSurface ||
            tie.method != Component::TieMethod::Elimination) {
            continue;
        }
        TieNodeData data;
        data.ctid = cid.value;

        // --- Main facets: exterior faces of the master eleset, or the exact
        //     (element, face) selection when the surface names them.
        const std::vector<TieFace> master_faces =
            extract_exterior_faces(registry, topology, tie.master_eleset,
                                   tie.master_faces, true);
        if (master_faces.empty()) {
            spdlog::error("Tie {}: node-to-surface main surface produced no "
                          "exterior faces (empty eleset, no solid elements or "
                          "no boundary faces).", cid.value);
            return false;
        }

        // --- Secondary nodes: the explicit node-based surface, or the nodes
        //     of the secondary eleset's interface faces.
        std::vector<entt::entity> slave_nodes = tie.slave_nodes;
        if (slave_nodes.empty()) {
            const std::vector<TieFace> slave_faces =
                extract_exterior_faces(registry, topology, tie.slave_eleset,
                                       tie.slave_faces, true);
            if (slave_faces.empty()) {
                spdlog::error("Tie {}: node-to-surface secondary surface has "
                              "neither nodes nor exterior faces.", cid.value);
                return false;
            }
            const Eigen::Vector3d master_centroid =
                tie_body_centroid(registry, master_faces);
            std::unordered_set<entt::entity> seen;
            for (const TieFace& face : slave_faces) {
                if (face.nnodes > 4) {
                    spdlog::error("Tie {}: node-to-surface tie with a quadratic "
                                  "secondary facet is not implemented (first "
                                  "version covers linear facets).", cid.value);
                    return false;
                }
                const Eigen::Vector3d n_out = face_outward_normal(registry, face);
                if (n_out.norm() < 0.5) {
                    continue;  // degenerate face
                }
                Eigen::Vector3d face_centroid = Eigen::Vector3d::Zero();
                for (int i = 0; i < face.nnodes; ++i) {
                    face_centroid += node_pos(registry, face.nodes[static_cast<size_t>(i)]);
                }
                face_centroid /= static_cast<double>(face.nnodes);
                if (tie.slave_faces.empty() &&
                    n_out.dot(master_centroid - face_centroid) <= 0.0) {
                    continue;  // face on the far side of the secondary body
                }
                for (int i = 0; i < face.nnodes; ++i) {
                    const entt::entity node = face.nodes[static_cast<size_t>(i)];
                    if (seen.insert(node).second) {
                        slave_nodes.push_back(node);
                    }
                }
            }
        }
        if (slave_nodes.empty()) {
            spdlog::error("Tie {}: node-to-surface secondary surface resolved "
                          "to no node.", cid.value);
            return false;
        }

        // --- Intern the main facets in one integer id space ---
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

        std::vector<tiemortar::Facet> master_facets;
        std::vector<std::array<int, 4>> master_ids;
        master_facets.reserve(master_faces.size());
        master_ids.reserve(master_faces.size());
        for (const TieFace& face : master_faces) {
            // First version: linear main facets only. A quadratic main facet
            // would need its own shape functions; using the corner nodes alone
            // would silently change the constraint, so it is rejected.
            if (face.nnodes > 4) {
                spdlog::error("Tie {}: node-to-surface tie with a quadratic main "
                              "facet is not implemented (first version covers "
                              "linear facets).", cid.value);
                return false;
            }
            tiemortar::Facet f;
            f.nnodes = face.nnodes;
            std::array<int, 4> ids{-1, -1, -1, -1};
            for (int i = 0; i < face.nnodes; ++i) {
                const entt::entity node = face.nodes[static_cast<size_t>(i)];
                f.x[static_cast<size_t>(i)] = node_pos(registry, node);
                ids[static_cast<size_t>(i)] = intern(node);
            }
            master_facets.push_back(f);
            master_ids.push_back(ids);
        }

        std::vector<tiemortar::Vec3> slave_positions;
        std::vector<int> slave_ids;
        slave_positions.reserve(slave_nodes.size());
        slave_ids.reserve(slave_nodes.size());
        for (entt::entity node : slave_nodes) {
            slave_positions.push_back(node_pos(registry, node));
            slave_ids.push_back(intern(node));
        }

        // Position tolerance: explicit value, else the Abaqus default for
        // node-to-surface ties (5% of the master typical facet diagonal,
        // approximated here by the longest master facet extent).
        double tolerance = tie.position_tolerance;
        if (tolerance <= 0.0) {
            double max_extent = 0.0;
            for (const TieFace& face : master_faces) {
                max_extent = std::max(max_extent, tie_face_extent(registry, face));
            }
            tolerance = 0.05 * max_extent;
        }

        const tiemortar::NodeTieWeights w = tiemortar::assemble_node_tie_weights(
            master_facets, master_ids, slave_positions, slave_ids, tolerance);
        if (!w.error.empty()) {
            spdlog::error("Tie {}: {}", cid.value, w.error);
            return false;
        }

        for (int id : w.untied) {
            const entt::entity node = id_to_entity[static_cast<size_t>(id)];
            spdlog::warn("Tie {}: node {} is an untied secondary node (no main "
                         "facet within the position tolerance {:.6g}); it will "
                         "not follow the main surface.",
                         cid.value, registry.get<Component::NodeUid>(node).value,
                         tolerance);
            data.untied_nodes.push_back(node);
        }

        for (const auto& row : w.rows) {
            TieNodeData::Row r;
            r.slave_node = id_to_entity[static_cast<size_t>(row.slave)];
            r.distance = row.distance;
            r.master_nodes.reserve(row.masters.size());
            r.weights.reserve(row.weights.size());
            for (size_t i = 0; i < row.masters.size(); ++i) {
                r.master_nodes.push_back(
                    id_to_entity[static_cast<size_t>(row.masters[i])]);
                r.weights.push_back(row.weights[i]);
            }
            // Retained-gap coupling only exists while the initial offset is
            // kept: with ADJUST the slave node is relocated onto the weighted
            // main position (zero offset), so the coupling is dropped.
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
        }

        if (data.rows.empty()) {
            // A tie that binds nothing would leave the two sides unbonded
            // while the analysis still reports a tie definition.
            spdlog::error("Tie {}: no secondary node could be tied to the main "
                          "surface ({} candidate node(s), position_tolerance "
                          "{:.6g}); the constraint would be missing.",
                          cid.value, slave_nodes.size(), tolerance);
            return false;
        }

        // --- ADJUST: relocate the tied secondary nodes onto the weighted main
        //     position (reference-geometry change). The complete candidate
        //     move is validated before any coordinate is written.
        if (tie.adjust && !data.rows.empty()) {
            std::unordered_map<entt::entity, Eigen::Vector3d> proposed;
            for (const TieNodeData::Row& row : data.rows) {
                Eigen::Vector3d x = Eigen::Vector3d::Zero();
                for (size_t i = 0; i < row.master_nodes.size(); ++i) {
                    x += row.weights[i] * node_pos(registry, row.master_nodes[i]);
                }
                proposed.emplace(row.slave_node, x);
            }
            for (auto [element, conn] : registry.view<Component::Connectivity>().each()) {
                if (std::none_of(conn.nodes.begin(), conn.nodes.end(),
                                 [&](entt::entity n) { return proposed.count(n) != 0; })) {
                    continue;
                }
                std::vector<Eigen::Vector3d> candidate;
                candidate.reserve(conn.nodes.size());
                for (entt::entity node : conn.nodes) {
                    const auto it = proposed.find(node);
                    candidate.push_back(it != proposed.end() ? it->second
                                                            : node_pos(registry, node));
                }
                if (!valid_element_geometry(std::move(candidate))) {
                    const auto* uid = registry.try_get<Component::ElementUid>(element);
                    spdlog::error("Tie {}: ADJUST rejected: element {} would have "
                                  "invalid reference geometry (non-positive/"
                                  "non-finite Jacobian or unsupported topology).",
                                  cid.value, uid ? uid->value : -1);
                    return false;
                }
            }
            double max_move = 0.0;
            for (const auto& [node, x] : proposed) {
                auto& p = registry.get<Component::Position>(node);
                max_move = std::max(max_move, (x - node_pos(registry, node)).norm());
                // 记录调整前坐标: 重新准备时据此还原参考几何 (幂等)。
                if (!registry.all_of<Component::PreAdjustPosition>(node)) {
                    registry.emplace<Component::PreAdjustPosition>(node, p.x, p.y, p.z);
                }
                p.x = x.x();
                p.y = x.y();
                p.z = x.z();
            }
            data.adjust_applied = true;
            data.max_adjust_move = max_move;
            spdlog::info("Tie {}: ADJUST relocated {} secondary node(s), "
                         "max move {:.3g}.", cid.value, proposed.size(), max_move);
        }

        spdlog::info("Tie {}: node-to-surface tie materialized: {} tied / {} "
                     "untied secondary node(s), position_tolerance {:.6g}",
                     data.ctid, data.rows.size(), data.untied_nodes.size(),
                     tolerance);
        collection->ties.push_back(std::move(data));
    }

    registry.ctx().emplace<TieNodeCollection>(std::move(*collection));
    return true;
}

std::vector<tiemortar::TieRow>
ContactPreprocessor::build_tie_node_scalar_rows(const entt::registry& registry,
                                               const DofMap& dof_map) {
    std::vector<tiemortar::TieRow> rows;
    if (!registry.ctx().contains<TieNodeCollection>()) {
        return rows;
    }
    for (const auto& tie : registry.ctx().get<TieNodeCollection>().ties) {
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
                // u_s,c = sum_i w_i u_{m_i,c} + sum_j offset(c,d) u_{m_j,d}:
                // merge the same-component projection weights with the
                // retained-gap normal-rotation coupling per main dof
                // (sorted, no duplicates).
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
                        const int md = dof_map.get_dof_index(
                            row.offset_master_nodes[i], d);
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
