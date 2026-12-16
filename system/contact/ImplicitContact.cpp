// system/contact/ImplicitContact.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "contact/ImplicitContact.h"

#include "contact/ContactGeometry.h"
#include "ContactSurfaceData.h"
#include "TiePairData.h"
#include "contact/ContactState.h"
#include "components/contact_components.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "TopologyData.h"
#include "DofMap.h"
#include <spdlog/spdlog.h>
#include <cmath>
#include <unordered_map>

bool ImplicitContact::assemble_tie(entt::registry& registry,
                                   const Eigen::VectorXd& u,
                                   Eigen::VectorXd* F_int,
                                   std::vector<AssemblySystem::Triplet>* triplets) {
    const auto* collection = registry.ctx().find<TiePairCollection>();
    if (collection == nullptr || collection->ties.empty()) {
        return true;
    }
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("ImplicitContact: DofMap not found in Context.");
        return false;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;

    // Serial loop in materialized order: bitwise reproducible (P7).
    for (const TiePairData& tie : collection->ties) {
        for (const TiePairData::Pair& pair : tie.pairs) {
            const int s_base = dof_map.get_dof_index(pair.slave_node, 0);
            if (s_base < 0 || s_base + 2 >= ndof) {
                continue;  // slave node without DOFs (not part of the model)
            }
            const double k = pair.penalty;
            if (!(k > 0.0)) {
                continue;
            }

            // Homogeneous constraint violation per spatial component:
            // g_d = u_s[d] - sum_i w_i u_m,i[d]
            double g[3] = {0.0, 0.0, 0.0};
            for (int d = 0; d < 3; ++d) {
                g[d] = u[s_base + d];
            }
            for (int i = 0; i < 4; ++i) {
                const double w = pair.weights[static_cast<size_t>(i)];
                if (w == 0.0) {
                    continue;
                }
                const int m_base = dof_map.get_dof_index(pair.master_nodes[static_cast<size_t>(i)], 0);
                if (m_base < 0 || m_base + 2 >= ndof) {
                    continue;
                }
                for (int d = 0; d < 3; ++d) {
                    g[d] -= w * u[m_base + d];
                }
            }

            // Residual: internal (restoring) constraint force
            if (F_int != nullptr) {
                for (int d = 0; d < 3; ++d) {
                    (*F_int)(s_base + d) += k * g[d];
                }
                for (int i = 0; i < 4; ++i) {
                    const double w = pair.weights[static_cast<size_t>(i)];
                    if (w == 0.0) {
                        continue;
                    }
                    const int m_base = dof_map.get_dof_index(pair.master_nodes[static_cast<size_t>(i)], 0);
                    if (m_base < 0 || m_base + 2 >= ndof) {
                        continue;
                    }
                    for (int d = 0; d < 3; ++d) {
                        (*F_int)(m_base + d) -= k * w * g[d];
                    }
                }
            }

            // Tangent: k * G^T G -> node-level 3x3 blocks k * c_a * c_b * I
            // with coefficients c_s = 1, c_m,i = -w_i.
            if (triplets != nullptr) {
                auto emit_block = [&](entt::entity a, double ca, entt::entity b, double cb) {
                    const int a_base = dof_map.get_dof_index(a, 0);
                    const int b_base = dof_map.get_dof_index(b, 0);
                    if (a_base < 0 || b_base < 0 || a_base + 2 >= ndof || b_base + 2 >= ndof) {
                        return;
                    }
                    const double v = k * ca * cb;
                    if (v == 0.0) {
                        return;
                    }
                    for (int d = 0; d < 3; ++d) {
                        triplets->emplace_back(a_base + d, b_base + d, v);
                    }
                };
                emit_block(pair.slave_node, 1.0, pair.slave_node, 1.0);
                for (int i = 0; i < 4; ++i) {
                    const double w = pair.weights[static_cast<size_t>(i)];
                    if (w == 0.0) {
                        continue;
                    }
                    emit_block(pair.slave_node, 1.0, pair.master_nodes[static_cast<size_t>(i)], -w);
                    emit_block(pair.master_nodes[static_cast<size_t>(i)], -w, pair.slave_node, 1.0);
                    for (int j = 0; j < 4; ++j) {
                        const double wj = pair.weights[static_cast<size_t>(j)];
                        if (wj == 0.0) {
                            continue;
                        }
                        emit_block(pair.master_nodes[static_cast<size_t>(i)], -w,
                                   pair.master_nodes[static_cast<size_t>(j)], -wj);
                    }
                }
            }
        }
    }
    return true;
}

// ============================================================================
// Frictionless penalty general contact (implicit, stateless active set)
// ============================================================================

namespace {

// One engaged contact pair at the evaluated configuration.
struct ContactPairState {
    entt::entity slave = entt::null;
    const ContactSurfaceData::Face* face = nullptr;
    ProjectionResult proj;
    double penetration = 0.0;  // max(0, -g_n)
    double k = 0.0;            // normal penalty stiffness
    bool tangent_on = false;   // within activation band (stiffness even at g>=0)

    // ---- identity / owner (state lookup and commit) ----
    int csd_index = -1;        // index into ContactSurfaceCollection::contacts
    int face_index = -1;       // index into ContactSurfaceData::faces

    // ---- normal force context (ALM) ----
    bool alm = false;          // contact uses augmented_lagrange normal behavior
    double lambda = 0.0;       // effective multiplier (trial if valid, else accepted)
    double p_n = 0.0;          // carrying normal force max(0, lambda + k*pen)

    // ---- friction context (Coulomb penalty, frozen anchor) ----
    double mu = 0.0;           // friction coefficient of the owning contact
    double kt = 0.0;           // tangential penalty stiffness (shear scale * k)
    bool anchored = false;     // valid anchor from the last commit
    Eigen::Vector3d traction_n = Eigen::Vector3d::Zero();  // accepted traction
    Eigen::Vector3d slip_t = Eigen::Vector3d::Zero();      // tangential slip from anchor
    Eigen::Vector3d rel_pos = Eigen::Vector3d::Zero();     // r(u) with CURRENT weights
                                                           // (re-anchor offset at commit)
};

// Characteristic length of an element (parallelepiped volume^(1/3); exact for
// rectangular hex8/tet4; see TiePairData docs).
double implicit_element_h_char(entt::registry& registry, entt::entity element) {
    const auto& conn = registry.get<Component::Connectivity>(element).nodes;
    auto pos = [&registry](entt::entity n) {
        const auto& p = registry.get<Component::Position>(n);
        return Eigen::Vector3d(p.x, p.y, p.z);
    };
    const Eigen::Vector3d x1 = pos(conn[0]);
    double volume = 0.0;
    if (conn.size() == 8) {
        volume = std::abs((pos(conn[1]) - x1).cross(pos(conn[3]) - x1)
                              .dot(pos(conn[4]) - x1));
    } else if (conn.size() == 4) {
        volume = std::abs((pos(conn[1]) - x1).cross(pos(conn[2]) - x1)
                              .dot(pos(conn[3]) - x1)) / 6.0;
    } else {
        return 0.0;
    }
    return std::cbrt(volume);
}

// Evaluate all engaged pairs at configuration x0 + u. Stateless: Position is
// never modified, the trial configuration lives in a local coordinate buffer.
bool evaluate_contact_pairs(entt::registry& registry,
                            const ContactStateCollection* states,
                            const Eigen::VectorXd& u,
                            std::vector<ContactPairState>& out) {
    out.clear();
    const auto* collection = registry.ctx().find<ContactSurfaceCollection>();
    if (collection == nullptr || collection->contacts.empty()) {
        return true;
    }
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("ImplicitContact: DofMap not found in Context.");
        return false;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;

    // Per-pair history states come from the caller's state object (accepted
    // during Newton, trial during augmentation); may be empty for pure
    // frictionless penalty paths.

    for (size_t ci = 0; ci < collection->contacts.size(); ++ci) {
        const ContactSurfaceData& csd = collection->contacts[ci];
        if (csd.faces.empty() || csd.nodes.empty()) {
            continue;
        }

        // Trial-configuration coordinate buffer over all surface nodes.
        std::unordered_map<entt::entity, Eigen::Vector3d> coords;
        coords.reserve(csd.nodes.size() * 2);
        for (entt::entity node : csd.nodes) {
            const auto& p = registry.get<Component::Position>(node);
            Eigen::Vector3d x(p.x, p.y, p.z);
            const int base = dof_map.get_dof_index(node, 0);
            if (base >= 0 && base + 2 < ndof) {
                x += Eigen::Vector3d(u[base], u[base + 1], u[base + 2]);
            }
            coords.emplace(node, x);
        }
        const ContactCoordFn coord = [&coords](entt::entity node, double& x, double& y, double& z) {
            auto it = coords.find(node);
            if (it != coords.end()) {
                x = it->second.x();
                y = it->second.y();
                z = it->second.z();
            }
        };

        // Slave-side reference modulus (first slave-surface element with a
        // linear-elastic material).
        double e_ref = 0.0;
        {
            auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();
            const auto& members =
                registry.get<Component::ElementSetMembers>(csd.surfaces.front().eleset).members;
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
        }
        if (e_ref <= 0.0) {
            spdlog::error("ImplicitContact: contact surface {} has no slave-side "
                          "LinearElastic material for the penalty stiffness.",
                          static_cast<std::uint64_t>(csd.surfaces.front().eleset));
            return false;
        }

        // Per-face penalty stiffness (master parent element characteristic length)
        std::vector<double> face_k(csd.faces.size(), 0.0);
        for (size_t fi = 0; fi < csd.faces.size(); ++fi) {
            const double h = implicit_element_h_char(registry, csd.faces[fi].parent_element);
            face_k[fi] = csd.stiffness_scale * e_ref * h;
        }

        // Activation band: pairs within the band are accepted as pair
        // candidates (and ALM-multiplier carriers) but emit a tangent only
        // when they carry normal force (p_n > 0) — see the tangent
        // consistency note at pair.tangent_on below.
        const double activation_band = 0.05 * csd.search_cell_size;

        const FaceBucketGrid grid =
            ContactGeometry::build_face_buckets(registry, csd.faces, csd.search_cell_size, coord);

        auto pair_excluded = [&](int surf_a, int surf_b) {
            if (surf_a == surf_b) {
                return !csd.self_contact;
            }
            const int lo = std::min(surf_a, surf_b);
            const int hi = std::max(surf_a, surf_b);
            return std::find(csd.excluded_pairs.begin(), csd.excluded_pairs.end(),
                             std::make_pair(lo, hi)) != csd.excluded_pairs.end();
        };

        // Deepest-penetration single-master rule (phase-1 simplification,
        // identical to the explicit path).
        for (entt::entity slave : csd.nodes) {
            auto slave_it = coords.find(slave);
            if (slave_it == coords.end()) {
                continue;
            }
            const Eigen::Vector3d p = slave_it->second;
            const std::vector<int>* bucket =
                ContactGeometry::query_cell(grid, p.x(), p.y(), p.z());
            if (bucket == nullptr) {
                continue;
            }
            const int slave_body = [&]() {
                auto it = csd.node_body.find(slave);
                return it != csd.node_body.end() ? it->second : -1;
            }();
            const auto slave_surfaces_it = csd.node_surfaces.find(slave);
            if (slave_surfaces_it == csd.node_surfaces.end()) {
                continue;
            }

            // Per-body candidate scan with multi-face penetration
            // discrimination. 当从节点同时贯入同一主块体的多个面（对闭合
            // 块体即从节点位于块体内部）时，deepest-penetration 规则会
            // 选中 bogus 候选（如侧面投影：法向水平、对竖向压穿零阻力）
            // 劫持真接触面。此时该块体改选贯入最浅的面（从节点最早穿过
            // 的面）；仅单个贯入面时保持原有的最深贯入规则。
            struct BodyCands {
                int body = -1;
                int deepest_fi = -1;   // deepest-penetration candidate
                ProjectionResult deepest_proj;
                int pen_count = 0;     // penetrating candidates (gap < 0)
                int shallow_fi = -1;   // shallowest penetrating candidate
                ProjectionResult shallow_proj;
            };
            std::vector<BodyCands> body_cands;
            auto body_cands_for = [&](int body) -> BodyCands& {
                for (BodyCands& bc : body_cands) {
                    if (bc.body == body) {
                        return bc;
                    }
                }
                body_cands.push_back(BodyCands{});
                body_cands.back().body = body;
                return body_cands.back();
            };

            for (int fi : *bucket) {
                const ContactSurfaceData::Face& face = csd.faces[static_cast<size_t>(fi)];
                bool own_face = false;
                for (int i = 0; i < face.nnodes; ++i) {
                    if (face.nodes[static_cast<size_t>(i)] == slave) { own_face = true; break; }
                }
                if (own_face) {
                    continue;
                }
                if (!csd.self_contact && slave_body == face.body) {
                    continue;
                }
                int slave_surface = -1;
                for (int i : slave_surfaces_it->second) {
                    if (i < face.owner_surface &&
                        (slave_surface == -1 || i < slave_surface)) {
                        slave_surface = i;
                    }
                }
                if (slave_surface < 0) {
                    continue;
                }
                if (pair_excluded(slave_surface, face.owner_surface)) {
                    continue;
                }
                const ProjectionResult proj = ContactGeometry::project_node_to_face(
                    registry, face, p.x(), p.y(), p.z(), coord);
                if (!proj.valid) {
                    continue;
                }
                // Candidate acceptance (mirrors the explicit two-tier filter):
                //  - too far in front of the face plane: not engaged;
                //  - too deep behind (e.g. the opposite face of the master
                //    body, which projects a bogus deep "penetration"):
                //    rejected by the search band, two tiers by min_weight.
                if (proj.gap > activation_band) {
                    continue;
                }
                const double penetration = std::max(0.0, -proj.gap);
                const double interior_band = 0.25 * csd.search_cell_size;
                const double boundary_band = 0.02 * csd.search_cell_size;
                const double search_band = (proj.min_weight < 0.05)
                                               ? boundary_band : interior_band;
                if (penetration > search_band) {
                    continue;
                }
                BodyCands& bc = body_cands_for(face.body);
                if (bc.deepest_fi < 0 || proj.gap < bc.deepest_proj.gap) {
                    bc.deepest_fi = fi;
                    bc.deepest_proj = proj;
                }
                if (proj.gap < 0.0) {
                    ++bc.pen_count;
                    if (bc.shallow_fi < 0 || proj.gap > bc.shallow_proj.gap) {
                        bc.shallow_fi = fi;
                        bc.shallow_proj = proj;
                    }
                }
            }

            int best_fi = -1;
            ProjectionResult best_proj;
            for (const BodyCands& bc : body_cands) {
                const bool inside = bc.pen_count >= 2;
                const int fi = inside ? bc.shallow_fi : bc.deepest_fi;
                if (fi < 0) {
                    continue;
                }
                const ProjectionResult& cand_proj =
                    inside ? bc.shallow_proj : bc.deepest_proj;
                if (best_fi < 0 || cand_proj.gap < best_proj.gap) {
                    best_fi = fi;
                    best_proj = cand_proj;
                }
            }

            if (best_fi < 0 || best_proj.gap > activation_band) {
                continue;  // not engaged
            }

            // Accepted history of this slave node's pair (may be absent).
            const ContactNodeState* st = nullptr;
            if (states && ci < states->per_contact.size()) {
                const auto& smap = states->per_contact[ci];
                auto it = smap.find(slave);
                if (it != smap.end()) {
                    st = &it->second;
                }
            }

            ContactPairState pair;
            pair.slave = slave;
            pair.csd_index = static_cast<int>(ci);
            pair.face_index = best_fi;
            pair.face = &csd.faces[static_cast<size_t>(best_fi)];
            pair.proj = best_proj;
            pair.penetration = std::max(0.0, -best_proj.gap);
            pair.k = face_k[static_cast<size_t>(best_fi)];

            // Normal force context (ALM multiplier estimate).
            pair.alm = csd.augmented_lagrange;
            if (pair.alm) {
                pair.lambda = st ? (st->lambda_trial_valid ? st->lambda_trial
                                                           : st->normal_lambda)
                                 : 0.0;
            }
            pair.p_n = pair.alm
                ? std::max(0.0, pair.lambda + pair.k * pair.penetration)
                : pair.k * pair.penetration;
            // Tangent consistency: emit the contact tangent only where the
            // one-sided penalty law actually has that slope — pairs carrying
            // normal force (df/dg_n = k: penetration > 0, or ALM pairs with
            // lambda > 0 whose force varies linearly with g_n until the
            // clamp) — or exactly at the g_n = 0 kink, where k is a valid
            // subgradient and also keeps the first Newton tangent of a body
            // pressed against a rigid support non-singular. In-band pairs at
            // g_n > 0 have zero residual force with zero derivative; emitting
            // k*nn^T there adds a spurious stiffness ~8x the elastic
            // coupling and reduces Newton to a constant-ratio fixed-point
            // iteration (measured contraction k_c/(k_c+K_e) = 0.889) that
            // never converges, regardless of step size (separation failure).
            pair.tangent_on = pair.p_n > 0.0 || best_proj.gap == 0.0;

            // Friction context: relative position w.r.t. the current master
            // face (re-anchor offset at commit) and the frozen-anchor
            // tangential slip (return-mapping drive during Newton).
            pair.mu = csd.friction_coefficient;
            pair.kt = csd.shear_stiffness_scale * pair.k;
            if (pair.mu > 0.0) {
                auto node_coord = [&coords](entt::entity n) -> Eigen::Vector3d {
                    auto it = coords.find(n);
                    return it != coords.end() ? it->second : Eigen::Vector3d::Zero();
                };
                Eigen::Vector3d r_cur = slave_it->second;
                for (int i = 0; i < pair.face->nnodes; ++i) {
                    const double w = pair.proj.weights[static_cast<size_t>(i)];
                    if (w == 0.0) continue;
                    r_cur -= w * node_coord(pair.face->nodes[static_cast<size_t>(i)]);
                }
                pair.rel_pos = r_cur;

                if (st != nullptr && st->anchored &&
                    st->anchor_face >= 0 &&
                    st->anchor_face < static_cast<int>(csd.faces.size())) {
                    pair.anchored = true;
                    pair.traction_n = st->traction;
                    const ContactSurfaceData::Face& af =
                        csd.faces[static_cast<size_t>(st->anchor_face)];
                    Eigen::Vector3d r_anchor = slave_it->second;
                    for (int i = 0; i < af.nnodes; ++i) {
                        const double w = st->anchor_weights[static_cast<size_t>(i)];
                        if (w == 0.0) continue;
                        r_anchor -= w * node_coord(af.nodes[static_cast<size_t>(i)]);
                    }
                    const Eigen::Vector3d slip = r_anchor - st->anchor_offset;
                    pair.slip_t = slip - slip.dot(pair.proj.normal) * pair.proj.normal;
                }
            }
            out.push_back(pair);
        }
    }
    return true;
}

// Emit the frozen-normal tangent blocks of one pair with
// c_s = +1, c_m,i = -w_i (residual f_slave = f*n + t, f_master,i = -w_i*f):
//   block = c_a c_b ( k * n n^T + kt * (I - n n^T) )
// kt = 0 recovers the frictionless/penalty form; kt > 0 adds the tangential
// elastic-slip stiffness of stick (or not-yet-anchored) pairs. Slip pairs
// pass kt = 0: the non-symmetric mu-coupling d t / d g_n is dropped (the
// documented symmetric approximation) and the tangential force is treated
// as constant w.r.t. u at fixed slip direction.
void emit_contact_tangent(std::vector<AssemblySystem::Triplet>& triplets,
                          const DofMap& dof_map, int ndof,
                          const ContactPairState& pair, double kt) {
    const int s_base = dof_map.get_dof_index(pair.slave, 0);
    if (s_base < 0 || s_base + 2 >= ndof) {
        return;
    }
    const Eigen::Vector3d& n = pair.proj.normal;
    auto emit = [&](entt::entity a, double ca, entt::entity b, double cb) {
        const int a_base = dof_map.get_dof_index(a, 0);
        const int b_base = dof_map.get_dof_index(b, 0);
        if (a_base < 0 || b_base < 0 || a_base + 2 >= ndof || b_base + 2 >= ndof) {
            return;
        }
        const double v = ca * cb;
        for (int d = 0; d < 3; ++d) {
            for (int e = 0; e < 3; ++e) {
                const double kn = pair.k * n[d] * n[e];
                const double ktp = (d == e) ? kt * (1.0 - n[d] * n[e])
                                            : -kt * n[d] * n[e];
                const double value = v * (kn + ktp);
                if (value != 0.0) {
                    triplets.emplace_back(a_base + d, b_base + e, value);
                }
            }
        }
    };
    emit(pair.slave, 1.0, pair.slave, 1.0);
    for (int i = 0; i < pair.face->nnodes; ++i) {
        const double w = pair.proj.weights[static_cast<size_t>(i)];
        if (w == 0.0) {
            continue;
        }
        const entt::entity m = pair.face->nodes[static_cast<size_t>(i)];
        emit(pair.slave, 1.0, m, -w);
        emit(m, -w, pair.slave, 1.0);
        for (int j = 0; j < pair.face->nnodes; ++j) {
            const double wj = pair.proj.weights[static_cast<size_t>(j)];
            if (wj == 0.0) {
                continue;
            }
            emit(m, -w, pair.face->nodes[static_cast<size_t>(j)], -wj);
        }
    }
}

} // namespace

bool ImplicitContact::assemble_contact(entt::registry& registry,
                                       const ContactStateCollection& states,
                                       const Eigen::VectorXd& u,
                                       Eigen::VectorXd* F_int,
                                       std::vector<AssemblySystem::Triplet>* triplets) {
    const auto* collection = registry.ctx().find<ContactSurfaceCollection>();
    if (collection == nullptr || collection->contacts.empty()) {
        return true;
    }
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("ImplicitContact: DofMap not found in Context.");
        return false;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;

    std::vector<ContactPairState> pairs;
    if (!evaluate_contact_pairs(registry, &states, u, pairs)) {
        return false;
    }

    // Serial in materialized order: bitwise reproducible (P7).
    // Sign convention: F_int is the internal RESISTING force (equilibrium
    // F_ext = F_int). The contact pushes the slave along +n (out of the
    // master), so the resisting contribution carries the opposite sign —
    // matching the tie scheme (F_int_s = -k*pen*n = +k*g_n*n, whose
    // derivative is the PSD tangent k*n*n^T).
    spdlog::debug("ImplicitContact::assemble_contact: {} engaged pair(s)", pairs.size());
    for (const ContactPairState& pair : pairs) {
        const int dbg_nid = registry.all_of<Component::NodeUid>(pair.slave)
                                ? registry.get<Component::NodeUid>(pair.slave).value : -1;
        spdlog::debug("  pair slave nid {} gap {:.3e} pen {:.3e} k {:.3e} n=({:.2f},{:.2f},{:.2f})",
                      dbg_nid, pair.proj.gap, pair.penetration, pair.k,
                      pair.proj.normal.x(), pair.proj.normal.y(), pair.proj.normal.z());
    }
    for (const ContactPairState& pair : pairs) {
        // Physical contact force on the slave: normal p_n * n plus the
        // Coulomb tangential traction (incremental return mapping against
        // the frozen anchor; pure function of u and the accepted state).
        Eigen::Vector3d t = Eigen::Vector3d::Zero();
        bool slipping = false;
        if (pair.mu > 0.0) {
            const Eigen::Vector3d t_trial = pair.traction_n - pair.kt * pair.slip_t;
            const double t_mag = t_trial.norm();
            const double t_max = pair.mu * pair.p_n;
            if (t_mag > t_max) {
                slipping = true;
                if (t_mag > 0.0) {
                    t = (t_max / t_mag) * t_trial;
                }
            } else {
                t = t_trial;
            }
        }
        const Eigen::Vector3d f = pair.p_n * pair.proj.normal + t;

        if (pair.p_n > 0.0 && F_int != nullptr) {
            const int s_base = dof_map.get_dof_index(pair.slave, 0);
            if (s_base >= 0 && s_base + 2 < ndof) {
                for (int d = 0; d < 3; ++d) {
                    (*F_int)(s_base + d) -= f[d];
                }
            }
            for (int i = 0; i < pair.face->nnodes; ++i) {
                const double w = pair.proj.weights[static_cast<size_t>(i)];
                if (w == 0.0) {
                    continue;
                }
                const int m_base = dof_map.get_dof_index(pair.face->nodes[static_cast<size_t>(i)], 0);
                if (m_base < 0 || m_base + 2 >= ndof) {
                    continue;
                }
                for (int d = 0; d < 3; ++d) {
                    (*F_int)(m_base + d) += w * f[d];
                }
            }
        }
        if (pair.tangent_on && triplets != nullptr) {
            // Stick (and not-yet-anchored) pairs carry the tangential
            // elastic-slip stiffness; slip pairs keep the normal part only
            // (symmetric approximation, see emit_contact_tangent docs).
            const double kt_tan = (pair.mu > 0.0 && !slipping) ? pair.kt : 0.0;
            emit_contact_tangent(*triplets, dof_map, ndof, pair, kt_tan);
        }
    }
    return true;
}

// ============================================================================
// State commit / ALM augmentation (P5: accepted-state writes only here)
// ============================================================================

namespace {

// Coulomb return mapping shared by assembly and commit: returns the physical
// tangential force on the slave and reports slip status.
Eigen::Vector3d friction_return_mapping(const ContactPairState& pair,
                                        bool& slipping) {
    slipping = false;
    if (pair.mu <= 0.0) {
        return Eigen::Vector3d::Zero();
    }
    const Eigen::Vector3d t_trial = pair.traction_n - pair.kt * pair.slip_t;
    const double t_mag = t_trial.norm();
    const double t_max = pair.mu * pair.p_n;
    if (t_mag > t_max) {
        slipping = true;
        if (t_mag > 0.0) {
            return (t_max / t_mag) * t_trial;
        }
        return Eigen::Vector3d::Zero();
    }
    return t_trial;
}

} // namespace

bool ImplicitContact::commit_contact_state(entt::registry& registry,
                                           ContactStateCollection& states,
                                           const Eigen::VectorXd& u) {
    const auto* collection = registry.ctx().find<ContactSurfaceCollection>();
    if (collection == nullptr || collection->contacts.empty()) {
        return true;
    }
    if (states.per_contact.size() < collection->contacts.size()) {
        states.resize_for(collection->contacts.size());
    }

    std::vector<ContactPairState> pairs;
    if (!evaluate_contact_pairs(registry, &states, u, pairs)) {
        spdlog::error("ImplicitContact::commit_contact_state: pair evaluation "
                      "failed at the accepted state.");
        return false;
    }

    std::vector<bool> engaged(collection->contacts.size(), false);
    std::vector<std::unordered_map<entt::entity, bool>> touched(
        collection->contacts.size());
    for (const ContactPairState& pair : pairs) {
        if (pair.csd_index < 0 ||
            pair.csd_index >= static_cast<int>(collection->contacts.size())) {
            continue;
        }
        const size_t ci = static_cast<size_t>(pair.csd_index);
        engaged[ci] = true;
        ContactNodeState& s = states.per_contact[ci][pair.slave];
        touched[ci][pair.slave] = true;

        bool slipping = false;
        const Eigen::Vector3d t = friction_return_mapping(pair, slipping);
        s.anchored = true;
        s.anchor_face = pair.face_index;
        s.anchor_weights = pair.proj.weights;
        s.anchor_offset = pair.rel_pos;
        s.traction = t;
        s.slipping = slipping;
        // ALM: promote the outer-loop trial multiplier, if one was staged.
        if (s.lambda_trial_valid) {
            s.normal_lambda = s.lambda_trial;
            s.lambda_trial_valid = false;
        }
    }

    // Pairs no longer engaged: separation forgets the friction/ALM history.
    for (size_t ci = 0; ci < collection->contacts.size(); ++ci) {
        for (auto& [slave, s] : states.per_contact[ci]) {
            if (touched[ci].count(slave) == 0) {
                s.anchored = false;
                s.traction = Eigen::Vector3d::Zero();
                s.slipping = false;
                s.normal_lambda = 0.0;
                s.lambda_trial = 0.0;
                s.lambda_trial_valid = false;
            }
        }
    }
    return true;
}

std::optional<double> ImplicitContact::alm_augment_if_needed(entt::registry& registry,
                                              ContactStateCollection& states,
                                              const Eigen::VectorXd& u) {
    const auto* collection = registry.ctx().find<ContactSurfaceCollection>();
    if (collection == nullptr || collection->contacts.empty()) {
        return 0.0;
    }
    if (states.per_contact.size() < collection->contacts.size()) {
        states.resize_for(collection->contacts.size());
    }

    std::vector<ContactPairState> pairs;
    if (!evaluate_contact_pairs(registry, &states, u, pairs)) {
        spdlog::error("ImplicitContact::alm_augment_if_needed: pair evaluation "
                      "failed at the converged trial state.");
        return std::nullopt;
    }

    double corr_max = 0.0;
    for (const ContactPairState& pair : pairs) {
        if (!pair.alm || pair.csd_index < 0 ||
            pair.csd_index >= static_cast<int>(collection->contacts.size())) {
            continue;
        }
        // Only pairs carrying (or having carried) normal force participate;
        // untouched band pairs (lambda = 0, g_n > 0) must not drive the
        // outer loop.
        if (pair.penetration <= 0.0 && pair.lambda <= 0.0) {
            continue;
        }
        ContactNodeState& s = states.per_contact[static_cast<size_t>(pair.csd_index)][pair.slave];
        const double lambda_eff = s.lambda_trial_valid ? s.lambda_trial
                                                       : s.normal_lambda;
        // Signed-gap update: penetrating pairs (g_n < 0) raise lambda,
        // opening pairs (g_n > 0) reduce it toward zero (never tensile).
        const double update = lambda_eff - pair.k * pair.proj.gap;
        if (!std::isfinite(update)) return std::nullopt;
        const double lambda_new = std::max(0.0, update);
        s.lambda_trial = lambda_new;
        s.lambda_trial_valid = true;
        corr_max = std::max(corr_max, std::abs(lambda_new - lambda_eff));
    }
    return corr_max;
}

bool ImplicitContact::evaluate_contact_diagnostics(entt::registry& registry,
                                                   const ContactStateCollection& states,
                                                   const Eigen::VectorXd& u,
                                                   ContactDiagnostics& out) {
    out = ContactDiagnostics{};
    const auto* collection = registry.ctx().find<ContactSurfaceCollection>();
    if (collection == nullptr || collection->contacts.empty()) {
        return true;
    }
    if (!registry.ctx().contains<DofMap>()) {
        return false;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;

    std::vector<ContactPairState> pairs;
    if (!evaluate_contact_pairs(registry, &states, u, pairs)) {
        return false;
    }

    // Accumulate pair forces into the ContactForce scratch components.
    // Statistics are force-based: a pair counts as active when it carries a
    // normal force p_n > 0. For the penalty path this is identical to
    // penetration > 0; under ALM, converged pairs sit at g_n ~ 0 while
    // carrying the multiplier force, and must still be reported.
    ContactSystem::reset_contact_forces(registry);
    for (const ContactPairState& pair : pairs) {
        if (pair.p_n <= 0.0) {
            continue;
        }
        // Physical force on the slave: normal + Coulomb tangential traction
        // (same return mapping as the residual assembly).
        bool slipping = false;
        const Eigen::Vector3d t = friction_return_mapping(pair, slipping);
        const Eigen::Vector3d f = pair.p_n * pair.proj.normal + t;
        ++out.active_pairs;
        out.max_penetration = std::max(out.max_penetration, pair.penetration);
        const int s_base = dof_map.get_dof_index(pair.slave, 0);
        if (s_base >= 0 && s_base + 2 < ndof) {
            auto& cf = registry.get<Component::ContactForce>(pair.slave);
            cf.fx += f.x();
            cf.fy += f.y();
            cf.fz += f.z();
        }
        for (int i = 0; i < pair.face->nnodes; ++i) {
            const double w = pair.proj.weights[static_cast<size_t>(i)];
            if (w == 0.0) {
                continue;
            }
            auto& cf = registry.get<Component::ContactForce>(pair.face->nodes[static_cast<size_t>(i)]);
            cf.fx -= w * f.x();
            cf.fy -= w * f.y();
            cf.fz -= w * f.z();
        }
    }

    // Net force per surface (surface index across all contacts, in order)
    int surface_count = 0;
    for (const ContactSurfaceData& csd : collection->contacts) {
        surface_count += static_cast<int>(csd.surfaces.size());
    }
    out.surface_force.assign(static_cast<size_t>(surface_count) * 3, 0.0);
    int s = 0;
    for (const ContactSurfaceData& csd : collection->contacts) {
        for (const auto& surface : csd.surfaces) {
            const size_t base = static_cast<size_t>(s) * 3;
            for (entt::entity node : surface.nodes) {
                if (auto* cf = registry.try_get<Component::ContactForce>(node)) {
                    out.surface_force[base + 0] += cf->fx;
                    out.surface_force[base + 1] += cf->fy;
                    out.surface_force[base + 2] += cf->fz;
                }
            }
            ++s;
        }
    }
    return true;
}
