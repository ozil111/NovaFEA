// system/contact/ImplicitContact.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "contact/ImplicitContact.h"

#include "contact/ContactGeometry.h"
#include "contact/ContactPreprocessor.h"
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
    double k = 0.0;            // penalty stiffness
    bool tangent_on = false;   // within activation band (stiffness even at g>=0)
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

    for (const ContactSurfaceData& csd : collection->contacts) {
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

        // Activation band: pairs within the band carry tangent (no force at
        // g >= 0), keeping the first Newton tangent non-singular.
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

            int best_fi = -1;
            ProjectionResult best_proj;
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
                if (best_fi < 0 || proj.gap < best_proj.gap) {
                    best_fi = fi;
                    best_proj = proj;
                }
            }

            if (best_fi < 0 || best_proj.gap > activation_band) {
                continue;  // not engaged
            }
            ContactPairState pair;
            pair.slave = slave;
            pair.face = &csd.faces[static_cast<size_t>(best_fi)];
            pair.proj = best_proj;
            pair.penetration = std::max(0.0, -best_proj.gap);
            pair.k = face_k[static_cast<size_t>(best_fi)];
            pair.tangent_on = true;
            out.push_back(pair);
        }
    }
    return true;
}

// Emit the frozen-normal tangent blocks of one pair: k * n n^T * c_a c_b with
// c_s = +1, c_m,i = -w_i (residual f_slave = f*n, f_master,i = -w_i*f*n).
void emit_contact_tangent(std::vector<AssemblySystem::Triplet>& triplets,
                          const DofMap& dof_map, int ndof,
                          const ContactPairState& pair) {
    const int s_base = dof_map.get_dof_index(pair.slave, 0);
    if (s_base < 0 || s_base + 2 >= ndof) {
        return;
    }
    auto emit = [&](entt::entity a, double ca, entt::entity b, double cb) {
        const int a_base = dof_map.get_dof_index(a, 0);
        const int b_base = dof_map.get_dof_index(b, 0);
        if (a_base < 0 || b_base < 0 || a_base + 2 >= ndof || b_base + 2 >= ndof) {
            return;
        }
        const double v = pair.k * ca * cb;
        for (int d = 0; d < 3; ++d) {
            for (int e = 0; e < 3; ++e) {
                triplets.emplace_back(a_base + d, b_base + e, v * pair.proj.normal[d] *
                                                                   pair.proj.normal[e]);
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
    if (!evaluate_contact_pairs(registry, u, pairs)) {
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
        if (pair.penetration > 0.0 && F_int != nullptr) {
            const Eigen::Vector3d f = pair.k * pair.penetration * pair.proj.normal;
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
            emit_contact_tangent(*triplets, dof_map, ndof, pair);
        }
    }
    return true;
}

bool ImplicitContact::evaluate_contact_diagnostics(entt::registry& registry,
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
    if (!evaluate_contact_pairs(registry, u, pairs)) {
        return false;
    }

    // Accumulate pair forces into the ContactForce scratch components
    ContactSystem::reset_contact_forces(registry);
    for (const ContactPairState& pair : pairs) {
        const Eigen::Vector3d f = pair.k * pair.penetration * pair.proj.normal;
        if (pair.penetration <= 0.0) {
            continue;
        }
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
