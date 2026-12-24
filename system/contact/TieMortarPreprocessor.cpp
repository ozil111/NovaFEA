// system/contact/TieMortarPreprocessor.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * ============================================================================
 * Dual mortar S2S tie preprocessing (Puso 2004)
 * ============================================================================
 */
#include "contact/ContactPreprocessor.h"

#include "contact/TieGapRuntime.h"
#include "contact/ContactPreprocessGeometry.h"
#include "DofMap.h"
#include "TopologyData.h"
#include "components/contact_components.h"
#include "components/mesh_components.h"
#include "element/ElementFailure.h"
#include "element/ElementGeometryCheck.h"
#include "element/FormulationRegistry.h"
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

// Check candidate reference geometry before committing an ADJUST move. The
// sample set and Jacobian criteria are shared with prepare and solver trials
// (element/ElementGeometryCheck): center/Gauss/corners, normalized coordinates,
// signed detJ and the relative Hadamard singularity bound.
bool valid_tie_element_geometry(entt::entity element,
                                const ContactPreprocessor::GeometryBindingResolver&
                                    geometry_for_element,
                                const std::vector<Eigen::Vector3d>& candidate,
                                element::geometry_check::GeometryCheckResult* result) {
    using namespace element::geometry_check;
    const GeometrySpec* spec = geometry_for_element ? geometry_for_element(element) : nullptr;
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

// ---------------------------------------------------------------------------
// Phases of build_tie_mortar, so the main flow reads:
//   filter interface faces -> intern algorithm facets -> assemble tie weights
//   -> materialize TieMortarData -> compute/validate/commit ADJUST
// ---------------------------------------------------------------------------

// Interface facets + node ids in one integer space (slave ids first, then
// master ids; deterministic first-appearance order).
struct TieMortarInterface {
    std::vector<tiemortar::TieFacet> slave_facets;
    std::vector<std::array<int, 8>> slave_nodes;
    std::vector<tiemortar::TieFacet> master_facets;
    std::vector<std::array<int, 8>> master_nodes;
    std::vector<entt::entity> id_to_entity;
    std::unordered_map<entt::entity, int> entity_to_id;
};

// Orientation-filter both sides toward the opposite surface and intern the
// kept faces as algorithm facets. Returns false when no slave interface face
// points toward the master surface (caller aborts with the diagnostic).
bool collect_interface_facets(entt::registry& registry,
                              const Component::ContactTie& tie,
                              const std::vector<TieFace>& master_faces,
                              const std::vector<TieFace>& slave_faces,
                              int ctid,
                              TieMortarInterface& iface) {
    // Master-surface centroid for the orientation filter (same policy as
    // build_tie_pairs: only slave faces pointing toward the master side
    // form the interface).
    const Eigen::Vector3d master_centroid = tie_body_centroid(registry, master_faces);

    auto intern = [&](entt::entity node) {
        auto it = iface.entity_to_id.find(node);
        if (it != iface.entity_to_id.end()) {
            return it->second;
        }
        const int id = static_cast<int>(iface.id_to_entity.size());
        iface.entity_to_id.emplace(node, id);
        iface.id_to_entity.push_back(node);
        return id;
    };
    auto push_facet = [&](const TieFace& face,
                          std::vector<tiemortar::TieFacet>& facets,
                          std::vector<std::array<int, 8>>& nodes) {
        tiemortar::TieFacet f;
        f.nnodes = face.nnodes;
        std::array<int, 8> ids{};
        for (int i = 0; i < face.nnodes; ++i) {
            const entt::entity node = face.nodes[static_cast<size_t>(i)];
            f.x[static_cast<size_t>(i)] = node_pos(registry, node);
            ids[static_cast<size_t>(i)] = intern(node);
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
        push_facet(slave_face, iface.slave_facets, iface.slave_nodes);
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
        push_facet(master_face, iface.master_facets, iface.master_nodes);
    }
    if (iface.slave_facets.empty() || iface.master_facets.empty()) {
        spdlog::error("Tie {}: no slave interface faces pointing toward the "
                      "master surface (orientation filter).", ctid);
        return false;
    }
    return true;
}

// Convert the assembled tie weights into TieMortarData rows, reporting
// degenerate facets, untied nodes and incomplete slave-side coverage.
void materialize_tie_rows(entt::registry& registry,
                          const Component::ContactTie& tie,
                          const tiemortar::TieWeights& w,
                          const std::vector<entt::entity>& id_to_entity,
                          int ctid,
                          TieMortarData& data) {
    for (size_t k : w.degenerate_facets) {
        spdlog::warn("Tie {}: slave facet {} is degenerate (dual basis "
                     "failed); its nodes are not tied.", ctid, k);
    }
    for (int id : w.untied) {
        const int nid = registry.get<Component::NodeUid>(
            id_to_entity[static_cast<size_t>(id)]).value;
        spdlog::warn("Tie {}: node {} is an untied slave node "
                     "(no master coverage of its support); "
                     "it will not follow the master surface.",
                     ctid, nid);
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
            // Nonlinear (NLGEOM) deformed-normal form of the same coupling.
            r.gap_samples.reserve(row.gap_samples.size());
            for (const auto& gs : row.gap_samples) {
                TieGapSample sample;
                sample.nmaster = gs.nmaster;
                for (int b = 0; b < gs.nmaster; ++b) {
                    sample.master_nodes[static_cast<size_t>(b)] =
                        id_to_entity[static_cast<size_t>(
                            gs.master_nodes[static_cast<size_t>(b)])];
                    sample.dn1[static_cast<size_t>(b)] = gs.dn1[static_cast<size_t>(b)];
                    sample.dn2[static_cast<size_t>(b)] = gs.dn2[static_cast<size_t>(b)];
                }
                for (size_t b = static_cast<size_t>(gs.nmaster); b < 8; ++b) {
                    sample.master_nodes[b] = entt::null;
                }
                sample.beta = gs.beta;
                sample.e1 = gs.e1;
                sample.e2 = gs.e2;
                r.gap_samples.push_back(std::move(sample));
            }
        }
        data.rows.push_back(std::move(r));
        if (std::abs(row.diag_mass) > 0.0) {
            data.max_offdiag_mass_ratio =
                std::max(data.max_offdiag_mass_ratio,
                         row.offdiag_mass / std::abs(row.diag_mass));
        }
    }
    if (data.max_offdiag_mass_ratio > 1e-6) {
        spdlog::warn("Tie {}: incomplete slave-side coverage detected "
                     "(max off-diagonal dual mass ratio {:.3g}); the "
                     "eliminated constraints are an approximation outside "
                     "the flat/complete-coverage scope.",
                     ctid, data.max_offdiag_mass_ratio);
    }
}

// ADJUST phase (Puso 2004 Eq. 26, alpha=1): with ADJUST the tied slave nodes
// move to the mortar-weighted master position so the adjusted reference
// geometry satisfies the same fixed weights used by the elimination. Side
// effect on Component::Position — callers must run this before anything
// geometry-dependent. Computes the complete candidate move first, validates
// every affected element, and only then writes any coordinate back. Returns
// false when the move must be rejected (caller aborts the tie).
bool apply_tie_adjust(entt::registry& registry,
                      const Component::ContactTie& tie,
                      const tiemortar::TieWeights& w,
                      const std::vector<TieFace>& slave_faces,
                      const std::vector<entt::entity>& id_to_entity,
                      int ctid,
                      const ContactPreprocessor::GeometryBindingResolver&
                          geometry_for_element,
                      TieMortarData& data) {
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
                      "(invalid weight rows).", ctid);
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
        element::geometry_check::GeometryCheckResult check;
        if (!valid_tie_element_geometry(element, geometry_for_element,
                                        candidate, &check)) {
            const auto* uid = registry.try_get<Component::ElementUid>(element);
            std::string formulation = "unknown";
            if (const auto* declared =
                    registry.try_get<Component::ElementFormulation>(element)) {
                if (!declared->name.empty()) formulation = declared->name;
            } else if (const auto* definition =
                           formulation::resolve_element(registry, element, nullptr, nullptr)) {
                if (definition->name != nullptr) formulation = definition->name;
            }
            element::ElementFailure failure =
                element::make_geometry_failure(
                    check, element::Configuration::Reference);
            spdlog::error("Tie {}: ADJUST rejected: element {} (formulation '{}') would have "
                          "invalid reference geometry: {}; alpha<1/shift correction is not implemented.",
                          ctid, uid ? uid->value : -1, formulation,
                          element::describe_failure(failure));
            return false;
        }
    }
    for (const auto& row : w.rows) {
        const mortar::Vec3& X = positions[static_cast<size_t>(row.slave)];
        const entt::entity node = id_to_entity[static_cast<size_t>(row.slave)];
        auto& p = registry.get<Component::Position>(node);
        // 记录调整前坐标: 重新准备时据此还原参考几何 (幂等)。
        if (!registry.all_of<Component::PreAdjustPosition>(node)) {
            registry.emplace<Component::PreAdjustPosition>(node, p.x, p.y, p.z);
        }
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
                     ctid,
                     registry.get<Component::NodeUid>(worst_node).value,
                     100.0 * worst_ratio);
    }
    spdlog::info("Tie {}: ADJUST relocated {} slave node(s), "
                 "max move {:.3g}.",
                 ctid, stats.relocated, stats.max_move);
    return true;
}

} // namespace

bool ContactPreprocessor::build_tie_mortar(
    entt::registry& registry,
    const GeometryBindingResolver& geometry_binding) {
    auto tie_view = registry.view<Component::ContactID, Component::ContactTie>();
    // Surface-to-surface ties with exact elimination; the node-to-surface and
    // penalty ties are handled by their own preprocessors.
    const auto is_mortar_tie = [](const Component::ContactTie& tie) {
        return tie.type == Component::TieType::SurfaceToSurface &&
               tie.method == Component::TieMethod::Elimination;
    };
    bool any_mortar = false;
    for (auto [entity, cid, tie] : tie_view.each()) {
        if (is_mortar_tie(tie)) {
            any_mortar = true;
            break;
        }
    }
    if (!any_mortar) {
        return true;
    }

    const GeometryBindingResolver geometry_for_element =
        geometry_binding
            ? geometry_binding
            : GeometryBindingResolver(
                  [&registry](entt::entity element)
                      -> const element::geometry_check::GeometrySpec* {
                      const formulation::Definition* definition =
                          formulation::resolve_element(registry, element, nullptr, nullptr);
                      return definition != nullptr
                                 ? formulation::geometry_spec(*definition)
                                 : nullptr;
                  });

    // --- Ensure TopologyData exists (lazy, same policy as the runners) ---
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("ContactPreprocessor: TopologyData not found, building topology...");
        TopologySystems::extract_topology(registry);
    }
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();

    auto collection = std::make_unique<TieMortarCollection>();

    for (auto [entity, cid, tie] : tie_view.each()) {
        if (!is_mortar_tie(tie)) {
            continue;  // penalty tie: build_tie_pairs; N2S: build_tie_node_to_surface
        }
        TieMortarData data;
        data.ctid = cid.value;

        const std::vector<TieFace> master_faces =
            extract_exterior_faces(registry, topology, tie.master_eleset,
                                   tie.master_faces, true);
        if (master_faces.empty()) {
            spdlog::error("Tie {}: master eleset produced no exterior faces "
                          "(empty eleset, no solid elements or no boundary faces).",
                          cid.value);
            return false;
        }
        const std::vector<TieFace> slave_faces =
            extract_exterior_faces(registry, topology, tie.slave_eleset,
                                   tie.slave_faces, true);
        if (slave_faces.empty()) {
            spdlog::error("Tie {}: slave eleset produced no exterior faces.",
                          cid.value);
            return false;
        }

        TieMortarInterface iface;
        if (!collect_interface_facets(registry, tie, master_faces, slave_faces,
                                      cid.value, iface)) {
            return false;
        }

        // Pair-screen tolerance: the tie position tolerance (default 10% of
        // the master typical facet diagonal, approximated by the longest
        // master facet extent) so parallel interfaces with an initial normal
        // gap are not rejected by the AABB screen (the pair integration
        // itself projects the master facet onto the slave plane).
        double screen_tol = tie.position_tolerance;
        if (screen_tol <= 0.0) {
            double max_extent = 0.0;
            for (const TieFace& face : master_faces) {
                max_extent = std::max(max_extent,
                                      tie_face_extent(registry, face));
            }
            screen_tol = 0.10 * max_extent;
        }

        tiemortar::TieWeights w = tiemortar::assemble_tie_weights(
            iface.slave_facets, iface.slave_nodes, iface.master_facets, iface.master_nodes, 7,
            screen_tol, tie.tie_integration == "equal_weight",
            // Explicit tolerance only: the derived default (10% of the
            // longest master facet extent) is a pair-screen slack, not a user
            // request to tie slave nodes that far outside the master coverage.
            tie.position_tolerance);
        if (!w.error.empty()) {
            spdlog::error("Tie {}: {}", cid.value, w.error);
            return false;
        }

        materialize_tie_rows(registry, tie, w, iface.id_to_entity, cid.value, data);

        // Mesh initialization (Puso 2004 Eq. 26, alpha=1).
        if (tie.adjust &&
            !apply_tie_adjust(registry, tie, w, slave_faces, iface.id_to_entity,
                              cid.value, geometry_for_element, data)) {
            return false;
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

namespace tiegap {

Data build(const entt::registry& registry, const DofMap& dof_map,
           const std::vector<int>& prescribed_dofs) {
    Data data;
    if (!registry.ctx().contains<TieMortarCollection>()) {
        return data;
    }
    data.is_constrained.assign(
        static_cast<size_t>(std::max(dof_map.num_total_dofs, 0)), 0);
    for (int d : prescribed_dofs) {
        if (d >= 0 &&
            d < static_cast<int>(data.is_constrained.size())) {
            data.is_constrained[static_cast<size_t>(d)] = 1;
        }
    }
    for (const auto& tie : registry.ctx().get<TieMortarCollection>().ties) {
        for (const auto& row : tie.rows) {
            if (row.gap_samples.empty()) {
                continue;  // ADJUST=YES / zero gap: fixed rows are exact
            }
            Data::Row out;
            for (int c = 0; c < 3; ++c) {
                out.slave_dofs[static_cast<size_t>(c)] =
                    dof_map.has_node(row.slave_node)
                        ? dof_map.get_dof_index(row.slave_node, c)
                        : -1;
            }
            auto intern = [&](entt::entity node) {
                auto it = out.node_dofs.find(node);
                if (it == out.node_dofs.end()) {
                    std::array<int, 3> dofs{-1, -1, -1};
                    if (dof_map.has_node(node)) {
                        for (int c = 0; c < 3; ++c) {
                            dofs[static_cast<size_t>(c)] =
                                dof_map.get_dof_index(node, c);
                        }
                    }
                    it = out.node_dofs.emplace(node, dofs).first;
                }
                return it;
            };
            for (size_t i = 0; i < row.master_nodes.size(); ++i) {
                const int md = dof_map.has_node(row.master_nodes[i])
                    ? dof_map.get_dof_index(row.master_nodes[i], 0)
                    : -1;
                if (md < 0) {
                    continue;
                }
                for (int c = 0; c < 3; ++c) {
                    out.w[static_cast<size_t>(c)].emplace_back(md + c,
                                                               row.weights[i]);
                }
            }
            for (const auto& gs : row.gap_samples) {
                tiemortar::GapRotationSampleT<entt::entity> sample;
                sample.nmaster = gs.nmaster;
                for (int b = 0; b < gs.nmaster; ++b) {
                    const entt::entity node =
                        gs.master_nodes[static_cast<size_t>(b)];
                    sample.master_nodes[static_cast<size_t>(b)] = node;
                    intern(node);  // every sample master node must be known
                    sample.dn1[static_cast<size_t>(b)] = gs.dn1[static_cast<size_t>(b)];
                    sample.dn2[static_cast<size_t>(b)] = gs.dn2[static_cast<size_t>(b)];
                }
                sample.beta = gs.beta;
                sample.e1 = gs.e1;
                sample.e2 = gs.e2;
                out.samples.push_back(std::move(sample));
            }
            if (!out.samples.empty()) {
                data.rows.push_back(std::move(out));
            }
        }
    }
    return data;
}

}  // namespace tiegap
