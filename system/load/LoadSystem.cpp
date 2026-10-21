// LoadSystem.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "LoadSystem.h"
#include "../../data_center/components/mesh_components.h"
#include "../../data_center/components/load_components.h"
#include "../../data_center/DofMap.h"
#include "../curve/CurveSystem.h"
#include <spdlog/spdlog.h>
#include <array>
#include <unordered_map>

void LoadSystem::reset_external_forces(entt::registry& registry) {
    auto node_view = registry.view<Component::ExternalForce>();
    for (auto node_entity : node_view) {
        auto& external_force = registry.get<Component::ExternalForce>(node_entity);
        external_force.fx = 0.0;
        external_force.fy = 0.0;
        external_force.fz = 0.0;
    }
}

void LoadSystem::apply_nodal_loads(entt::registry& registry, double t) {
    // Reset external forces first
    reset_external_forces(registry);

    // Traverse nodes with AppliedLoadRef
    auto node_view = registry.view<Component::AppliedLoadRef>();
    size_t load_count = 0;

    for (auto node_entity : node_view) {
        const auto& load_ref = registry.get<Component::AppliedLoadRef>(node_entity);

        // Ensure ExternalForce component exists (get_or_emplace: single lookup,
        // no storage migration once present)
        auto& external_force = registry.get_or_emplace<Component::ExternalForce>(
            node_entity, 0.0, 0.0, 0.0);

        // Apply all loads attached to this node
        for (const auto load_entity : load_ref.load_entities) {
            if (!registry.valid(load_entity) || !registry.all_of<Component::NodalLoad>(load_entity)) {
                spdlog::warn("Load entity missing NodalLoad component. Skipping.");
                continue;
            }

            const auto& nodal_load = registry.get<Component::NodalLoad>(load_entity);

            // Calculate scaling factor from curve if available
            double scale_factor = 1.0;
            entt::entity curve_ent = nodal_load.curve_entity;
            if (registry.valid(curve_ent)) {
                scale_factor = CurveSystem::evaluate_curve(registry, curve_ent, t);
            }

            // Calculate scaled load value
            const double scaled_value = nodal_load.value * scale_factor;

            // DOF mask is parsed at parse time; fall back to on-the-fly parsing
            // only for components created without a mask.
            const unsigned char mask = nodal_load.dof_mask != 0
                ? nodal_load.dof_mask
                : Component::parse_dof_mask(nodal_load.dof);

            if (mask == 0) {
                // Current explicit solver applies translational forces only.
                // Rotational dofs (rx/ry/rz) are ignored here.
                continue;
            }

            // Apply load based on the parsed DOF mask
            if (mask & Component::DOF_MASK_X) {
                external_force.fx += scaled_value;
            }
            if (mask & Component::DOF_MASK_Y) {
                external_force.fy += scaled_value;
            }
            if (mask & Component::DOF_MASK_Z) {
                external_force.fz += scaled_value;
            }

            load_count++;
        }
    }

    if (load_count > 0) {
        spdlog::debug("Applied {} nodal loads at time {:.6e}.", load_count, t);
    }
}

// ---------------------------------------------------------------------------
// Surface pressure (*DSLOAD) -> consistent nodal forces
// ---------------------------------------------------------------------------

void LoadSystem::apply_surface_pressures(entt::registry& registry, double t,
                                         const double* u_global,
                                         double ramp_endtime,
                                         std::vector<Eigen::Triplet<double>>* force_derivative) {
    auto load_view = registry.view<Component::SurfacePressureLoad>();
    if (load_view.size() == 0) return;

    // Follower-load support: when a displacement vector is provided, face
    // geometry is evaluated on the deformed configuration (position + u,
    // initial position = InitialPosition if present, else Position — same
    // convention as the assembly phase).
    const DofMap* dof_map = nullptr;
    if (u_global != nullptr) {
        dof_map = registry.ctx().find<DofMap>();
        if (dof_map == nullptr) {
            static bool warned_no_dofmap = false;
            if (!warned_no_dofmap) {
                spdlog::warn("SurfacePressureLoad: displacement given but DofMap missing; "
                             "falling back to reference configuration");
                warned_no_dofmap = true;
            }
            u_global = nullptr;
        }
    }
    auto base_position = [&](entt::entity node, int d) -> double {
        const auto& pos = registry.get<Component::Position>(node);
        double base = (d == 0) ? pos.x : (d == 1) ? pos.y : pos.z;
        if (const auto* ip = registry.try_get<Component::InitialPosition>(node)) {
            base = (d == 0) ? ip->x0 : (d == 1) ? ip->y0 : ip->z0;
        }
        return base;
    };

    // Element uid -> entity map (rebuilt per call; cost is one pass over the
    // mesh, negligible next to the per-increment element assembly).
    std::unordered_map<int, entt::entity> elem_by_uid;
    for (auto [e, uid] : registry.view<Component::ElementUid>().each()) {
        elem_by_uid.emplace(uid.value, e);
    }

    // Abaqus C3D8 face-node tables (0-based positions into Connectivity,
    // ordered as proper quad cycles; the outward orientation is fixed
    // geometrically below, so only cyclicity matters here):
    //   S1: 1-2-3-4, S2: 5-8-7-6, S3: 1-2-6-5,
    //   S4: 2-3-7-6, S5: 3-4-8-7, S6: 4-1-5-8
    static constexpr int hex8_faces[6][4] = {
        {0, 1, 2, 3}, {4, 7, 6, 5}, {0, 1, 5, 4},
        {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7},
    };
    static constexpr double kGauss = 0.5773502691896258;  // 2-point Gauss
    static constexpr double kGaussWeight = 1.0;

    size_t applied_faces = 0;
    for (auto [load_e, spl] : load_view.each()) {
        double scale = 1.0;
        if (registry.valid(spl.curve_entity)) {
            scale = CurveSystem::evaluate_curve(registry, spl.curve_entity, t);
        } else if (ramp_endtime > 0.0) {
            // Abaqus 默认幅值 RAMP: 载荷随 step 时间 0 -> value 线性上升
            scale = t / ramp_endtime;
        }
        const double p = spl.value * scale;

        for (const auto& [elem_uid, face_id] : spl.faces) {
            if (face_id < 1 || face_id > 6) {
                spdlog::warn("SurfacePressureLoad: element {} face id {} out of range [1,6], skipping",
                             elem_uid, face_id);
                continue;
            }
            auto eit = elem_by_uid.find(elem_uid);
            if (eit == elem_by_uid.end()) {
                spdlog::warn("SurfacePressureLoad: element uid {} not found, skipping", elem_uid);
                continue;
            }
            const auto& conn = registry.get<Component::Connectivity>(eit->second);
            if (conn.nodes.size() != 8) {
                static bool warned_non_hex = false;
                if (!warned_non_hex) {
                    spdlog::warn("SurfacePressureLoad: non-hex8 element uid {} skipped "
                                 "(only 8-node faces are supported)", elem_uid);
                    warned_non_hex = true;
                }
                continue;
            }

            // Face corner positions (quad cycle order) and element centroid,
            // evaluated on the reference or deformed configuration.
            auto node_coord = [&](entt::entity node, int d) -> double {
                double x = base_position(node, d);
                if (u_global != nullptr && dof_map != nullptr) {
                    const int gi = dof_map->get_dof_index(node, d);
                    if (gi >= 0 && gi < dof_map->num_total_dofs) {
                        x += u_global[gi];
                    }
                }
                return x;
            };
            double xc[4][3];
            double centroid[3] = {0.0, 0.0, 0.0};
            for (int k = 0; k < 8; ++k) {
                for (int d = 0; d < 3; ++d) {
                    centroid[d] += node_coord(conn.nodes[k], d);
                }
            }
            for (int a = 0; a < 3; ++a) centroid[a] *= 0.125;
            for (int k = 0; k < 4; ++k) {
                for (int d = 0; d < 3; ++d) {
                    xc[k][d] = node_coord(conn.nodes[hex8_faces[face_id - 1][k]], d);
                }
            }

            // 2x2 Gauss integration of the consistent load vector
            //   f_a = -p * int( N_a * (dx/dxi x dx/deta) ) dxi deta
            // The cross product already carries the area Jacobian; its
            // direction is oriented OUTWARD against the element centroid so
            // positive pressure always acts into the element (Abaqus P>0),
            // independent of the per-face node ordering convention.
            double f[4][3] = {};
            double derivative[12][12] = {};
            const bool need_derivative = force_derivative != nullptr && u_global != nullptr;
            for (int ig = 0; ig < 2; ++ig) {
                for (int jg = 0; jg < 2; ++jg) {
                    const double xi  = ig == 0 ? -kGauss : kGauss;
                    const double eta = jg == 0 ? -kGauss : kGauss;
                    // Bilinear quad shape functions (corner order = xc order)
                    const double N[4] = {
                        0.25 * (1.0 - xi) * (1.0 - eta),
                        0.25 * (1.0 + xi) * (1.0 - eta),
                        0.25 * (1.0 + xi) * (1.0 + eta),
                        0.25 * (1.0 - xi) * (1.0 + eta),
                    };
                    const double dNdxi[4] = {
                        -0.25 * (1.0 - eta), 0.25 * (1.0 - eta),
                         0.25 * (1.0 + eta), -0.25 * (1.0 + eta),
                    };
                    const double dNdeta[4] = {
                        -0.25 * (1.0 - xi), -0.25 * (1.0 + xi),
                         0.25 * (1.0 + xi),  0.25 * (1.0 - xi),
                    };

                    double dx_dxi[3] = {0.0, 0.0, 0.0};
                    double dx_deta[3] = {0.0, 0.0, 0.0};
                    double face_center[3] = {0.0, 0.0, 0.0};
                    for (int a = 0; a < 4; ++a) {
                        for (int d = 0; d < 3; ++d) {
                            dx_dxi[d]  += dNdxi[a]  * xc[a][d];
                            dx_deta[d] += dNdeta[a] * xc[a][d];
                            face_center[d] += 0.25 * xc[a][d];
                        }
                    }

                    double m[3] = {
                        dx_dxi[1] * dx_deta[2] - dx_dxi[2] * dx_deta[1],
                        dx_dxi[2] * dx_deta[0] - dx_dxi[0] * dx_deta[2],
                        dx_dxi[0] * dx_deta[1] - dx_dxi[1] * dx_deta[0],
                    };
                    // Outward check: away from the element interior.
                    double outward[3] = {
                        face_center[0] - centroid[0],
                        face_center[1] - centroid[1],
                        face_center[2] - centroid[2],
                    };
                    const double orientation =
                        m[0] * outward[0] + m[1] * outward[1] + m[2] * outward[2] < 0.0
                        ? -1.0 : 1.0;
                    if (orientation < 0.0) {
                        m[0] = -m[0]; m[1] = -m[1]; m[2] = -m[2];
                    }

                    for (int a = 0; a < 4; ++a) {
                        for (int d = 0; d < 3; ++d) {
                            f[a][d] -= p * N[a] * m[d] * kGaussWeight * kGaussWeight;
                        }
                    }
                    if (need_derivative) {
                        for (int b = 0; b < 4; ++b) {
                            for (int j = 0; j < 3; ++j) {
                                double basis[3] = {};
                                basis[j] = 1.0;
                                double dm[3];
                                for (int i = 0; i < 3; ++i) {
                                    const int k = (i + 1) % 3;
                                    const int l = (i + 2) % 3;
                                    dm[i] = orientation * (
                                        dNdxi[b] * (basis[k] * dx_deta[l] - basis[l] * dx_deta[k])
                                        + dNdeta[b] * (dx_dxi[k] * basis[l] - dx_dxi[l] * basis[k]));
                                }
                                for (int a = 0; a < 4; ++a) {
                                    for (int i = 0; i < 3; ++i) {
                                        derivative[3 * a + i][3 * b + j] -=
                                            p * N[a] * dm[i] * kGaussWeight * kGaussWeight;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for (int a = 0; a < 4; ++a) {
                auto& ext = registry.get_or_emplace<Component::ExternalForce>(
                    conn.nodes[hex8_faces[face_id - 1][a]], 0.0, 0.0, 0.0);
                ext.fx += f[a][0];
                ext.fy += f[a][1];
                ext.fz += f[a][2];
            }
            if (need_derivative) {
                for (int a = 0; a < 4; ++a) {
                    for (int i = 0; i < 3; ++i) {
                        const int row = dof_map->get_dof_index(conn.nodes[hex8_faces[face_id - 1][a]], i);
                        if (row < 0 || row >= dof_map->num_total_dofs) continue;
                        for (int b = 0; b < 4; ++b) {
                            for (int j = 0; j < 3; ++j) {
                                const double value = derivative[3 * a + i][3 * b + j];
                                if (value == 0.0) continue;
                                const int col = dof_map->get_dof_index(conn.nodes[hex8_faces[face_id - 1][b]], j);
                                if (col >= 0 && col < dof_map->num_total_dofs) {
                                    force_derivative->emplace_back(row, col, value);
                                }
                            }
                        }
                    }
                }
            }
            ++applied_faces;
        }
    }

    if (applied_faces > 0) {
        spdlog::debug("Applied surface pressure on {} element face(s) at time {:.6e}.",
                      applied_faces, t);
    }
}
