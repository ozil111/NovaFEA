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
#include "../../data_center/ElementRegistry.h"
#include "../curve/CurveSystem.h"
#include "../prepare/PrepareAnalysis.h"
#include <spdlog/spdlog.h>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <utility>

void LoadSystem::reset_external_forces(entt::registry& registry) {
    auto node_view = registry.view<Component::ExternalForce>();
    for (auto node_entity : node_view) {
        auto& external_force = registry.get<Component::ExternalForce>(node_entity);
        external_force.fx = 0.0;
        external_force.fy = 0.0;
        external_force.fz = 0.0;
    }
}

std::vector<NodalLoadBinding> LoadSystem::bind_nodal_loads(const entt::registry& registry) {
    std::vector<NodalLoadBinding> bindings;
    auto node_view = registry.view<Component::AppliedLoadRef>();
    for (auto node_entity : node_view) {
        const auto& load_ref = registry.get<Component::AppliedLoadRef>(node_entity);
        for (const auto load_entity : load_ref.load_entities) {
            if (!registry.valid(load_entity) ||
                !registry.all_of<Component::NodalLoad>(load_entity)) {
                continue;
            }
            const auto& nodal_load = registry.get<Component::NodalLoad>(load_entity);
            // DOF mask is parsed at parse time; fall back to on-the-fly parsing
            // only for components created without a mask.
            const unsigned char mask = nodal_load.dof_mask != 0
                ? nodal_load.dof_mask
                : Component::parse_dof_mask(nodal_load.dof);
            if (mask == 0) {
                // Current solver applies translational forces only; rotational
                // dofs (rx/ry/rz) are ignored.
                continue;
            }
            NodalLoadBinding binding;
            binding.node = node_entity;
            binding.load = load_entity;
            binding.dof_mask = mask;
            binding.value = nodal_load.value;
            binding.curve = registry.valid(nodal_load.curve_entity)
                ? nodal_load.curve_entity
                : entt::null;
            bindings.push_back(binding);
        }
    }
    return bindings;
}

void LoadSystem::apply_nodal_loads(entt::registry& registry, double t) {
    // Reset external forces first
    reset_external_forces(registry);

    size_t load_count = 0;

    // 系统级消费者只使用已准备的绑定 (AGENTS.md P6): 没有计划就没有离散问题,
    // 不得在此重新解释模型的 AppliedLoadRef / NodalLoad 声明。独立求值请使用
    // 明确的下层接口 bind_nodal_loads()。
    const prepare::SolvePlan* plan = prepare::plan(registry);
    if (plan == nullptr) {
        throw std::runtime_error(
            "LoadSystem: no prepared solve plan; the discrete problem must be "
            "prepared before applying nodal loads.");
    }
    const std::vector<NodalLoadBinding>& bindings = plan->nodal_load_bindings;

    for (const NodalLoadBinding& binding : bindings) {
        auto& external_force = registry.get_or_emplace<Component::ExternalForce>(
            binding.node, 0.0, 0.0, 0.0);

        double scale_factor = 1.0;
        if (binding.curve != entt::null) {
            scale_factor = CurveSystem::evaluate_curve(registry, binding.curve, t);
        }
        const double scaled_value = binding.value * scale_factor;

        const unsigned char mask = binding.dof_mask;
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

    if (load_count > 0) {
        spdlog::debug("Applied {} nodal loads at time {:.6e}.", load_count, t);
    }
}

// ---------------------------------------------------------------------------
// Surface pressure (*DSLOAD) -> consistent nodal forces
// ---------------------------------------------------------------------------

std::vector<SurfacePressureBinding> LoadSystem::bind_surface_pressures(
    const entt::registry& registry, std::vector<std::string>& errors) {
    const auto loads = registry.view<const Component::SurfacePressureLoad>();
    if (loads.empty()) return {};

    std::unordered_map<int, entt::entity> elements;
    for (const auto [element, uid] : registry.view<const Component::ElementUid>().each()) {
        const auto [it, inserted] = elements.emplace(uid.value, element);
        if (!inserted) it->second = entt::null;
    }

    std::vector<SurfacePressureBinding> bindings;
    bindings.reserve(loads.size());
    for (const auto [load, pressure] : loads.each()) {
        const auto* id = registry.try_get<Component::LoadID>(load);
        const std::string label = id != nullptr
            ? "surface pressure load " + std::to_string(id->value)
            : "surface pressure load entity " + std::to_string(entt::to_integral(load));
        if (!std::isfinite(pressure.value)) {
            errors.push_back(label + ": pressure magnitude is not finite");
        }
        if (pressure.faces.empty()) {
            errors.push_back(label + ": no target faces");
        }
        SurfacePressureBinding binding{load, {}};
        binding.faces.reserve(pressure.faces.size());
        for (const auto& [uid, face] : pressure.faces) {
            const std::string target = label + ": element " + std::to_string(uid) +
                                       ", face " + std::to_string(face);
            const auto it = elements.find(uid);
            if (it == elements.end()) {
                errors.push_back(target + ": element does not exist");
                continue;
            }
            if (it->second == entt::null) {
                errors.push_back(target + ": element ID is ambiguous");
                continue;
            }
            const auto* connectivity = registry.try_get<Component::Connectivity>(it->second);
            const auto* type = registry.try_get<Component::ElementType>(it->second);
            const auto nodes = connectivity == nullptr ? 0 : connectivity->nodes.size();
            const bool hex8 = nodes == 8 && (type == nullptr || type->type_id == ElementTypeId::HEXA8);
            const bool hex20 = nodes == 20 && (type == nullptr || type->type_id == ElementTypeId::HEXA20);
            if (!hex8 && !hex20) {
                errors.push_back(target + ": only Hex8 and Hex20 solid faces are supported");
                continue;
            }
            if (face < 1 || face > 6) {
                errors.push_back(target + ": face number must be in [1, 6]");
                continue;
            }
            binding.faces.push_back({it->second, face});
        }
        bindings.push_back(std::move(binding));
    }
    return bindings;
}

void LoadSystem::apply_surface_pressures(entt::registry& registry, double t,
                                         const double* u_global,
                                         double ramp_endtime,
                                         std::vector<Eigen::Triplet<double>>* force_derivative) {
    const auto* plan = prepare::plan(registry);
    if (plan == nullptr) {
        throw std::runtime_error(
            "LoadSystem: no prepared solve plan; the discrete problem must be "
            "prepared before applying surface pressures.");
    }
    const auto& bindings = plan->surface_pressures;
    if (bindings.empty()) return;

    // Follower-load support: when a displacement vector is provided, face
    // geometry is evaluated on the deformed configuration (Position + u;
    // Position is the reference configuration and solvers never write it).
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
        return (d == 0) ? pos.x : (d == 1) ? pos.y : pos.z;
    };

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

    // Abaqus C3D20 face-node tables (0-based positions into Connectivity;
    // 4 corners in the same cycles as hex8_faces, then the 4 edge-midpoint
    // nodes in Serendipity order m12, m23, m34, m41 relative to that corner
    // cycle; C3D20 nodes 9..20: 9=mid(1,2), 10=mid(2,3), 11=mid(3,4),
    // 12=mid(4,1), 13=mid(5,6), 14=mid(6,7), 15=mid(7,8), 16=mid(8,5),
    // 17=mid(1,5), 18=mid(2,6), 19=mid(3,7), 20=mid(4,8)):
    //   S1: corners 1-2-3-4, S2: 5-8-7-6, S3: 1-2-6-5,
    //   S4: 2-3-7-6, S5: 3-4-8-7, S6: 4-1-5-8
    static constexpr int hex20_faces[6][8] = {
        {0, 1, 2, 3,  8,  9, 10, 11},   // S1: mid(1,2) mid(2,3) mid(3,4) mid(4,1)
        {4, 7, 6, 5, 15, 14, 13, 12},   // S2: mid(5,8) mid(8,7) mid(7,6) mid(6,5)
        {0, 1, 5, 4,  8, 17, 12, 16},   // S3: mid(1,2) mid(2,6) mid(6,5) mid(5,1)
        {1, 2, 6, 5,  9, 18, 13, 17},   // S4: mid(2,3) mid(3,7) mid(7,6) mid(6,2)
        {2, 3, 7, 6, 10, 19, 14, 18},   // S5: mid(3,4) mid(4,8) mid(8,7) mid(7,3)
        {3, 0, 4, 7, 11, 16, 15, 19},   // S6: mid(4,1) mid(1,5) mid(5,8) mid(8,4)
    };
    // 3-point Gauss on the face (quadratic shape functions)
    static constexpr double kFaceGaussP    = 0.77459666924148337704;  // √(3/5)
    static constexpr double kFaceGaussPt[3] = {-kFaceGaussP, 0.0, kFaceGaussP};
    static constexpr double kFaceGaussWt[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

    size_t applied_faces = 0;
    for (const auto& binding : bindings) {
        const auto& spl = registry.get<Component::SurfacePressureLoad>(binding.load);
        double scale = 1.0;
        if (registry.valid(spl.curve_entity)) {
            scale = CurveSystem::evaluate_curve(registry, spl.curve_entity, t);
        } else if (ramp_endtime > 0.0) {
            // Abaqus 默认幅值 RAMP: 载荷随 step 时间 0 -> value 线性上升
            scale = t / ramp_endtime;
        }
        const double p = spl.value * scale;

        for (const auto& [element, face_id] : binding.faces) {
            const auto& conn = registry.get<Component::Connectivity>(element);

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

            const bool need_derivative = force_derivative != nullptr && u_global != nullptr;

            if (conn.nodes.size() == 20) {
                // 20-node quadratic hex face (C3D20): 8-node serendipity face
                // with 3x3 Gauss. Consistent nodal forces
                //   f_a = -p * int( N_a * (dx/dxi x dx/deta) ) dxi deta
                // Same outward-orientation logic as the hex8 path (positive
                // pressure acts into the element, Abaqus P>0), with the full
                // follower-load derivative assembled for need_derivative.
                const int* face_nodes = hex20_faces[face_id - 1];
                double xc[8][3];
                double centroid[3] = {0.0, 0.0, 0.0};
                for (int k = 0; k < 20; ++k) {
                    for (int d = 0; d < 3; ++d) {
                        centroid[d] += node_coord(conn.nodes[k], d);
                    }
                }
                for (int a = 0; a < 3; ++a) centroid[a] /= 20.0;
                for (int k = 0; k < 8; ++k) {
                    for (int d = 0; d < 3; ++d) {
                        xc[k][d] = node_coord(conn.nodes[face_nodes[k]], d);
                    }
                }

                // Serendipity 8-node quad shape functions and derivatives;
                // face-node parameter coords (xi_i, eta_i) ∈ {-1,0,1} with
                // exactly one 0 per midpoint, corner cycle order c1..c4 then
                // mids m12, m23, m34, m41.
                static constexpr double kFaceXi[8]  = {-1.0,  1.0,  1.0, -1.0,  0.0,  1.0,  0.0, -1.0};
                static constexpr double kFaceEta[8] = {-1.0, -1.0,  1.0,  1.0, -1.0,  0.0,  1.0,  0.0};

                double f[8][3] = {};
                double derivative[24][24] = {};
                for (int ig = 0; ig < 3; ++ig) {
                    for (int jg = 0; jg < 3; ++jg) {
                        const double xi  = kFaceGaussPt[ig];
                        const double eta = kFaceGaussPt[jg];
                        const double w   = kFaceGaussWt[ig] * kFaceGaussWt[jg];
                        double N[8], dNdxi[8], dNdeta[8];
                        for (int a = 0; a < 8; ++a) {
                            const double fa = kFaceXi[a];
                            const double fb = kFaceEta[a];
                            if (fa != 0.0 && fb != 0.0) {
                                const double u1 = 1.0 + xi * fa;
                                const double u2 = 1.0 + eta * fb;
                                const double L = xi * fa + eta * fb - 1.0;
                                N[a]      = 0.25 * u1 * u2 * L;
                                dNdxi[a]  = 0.25 * fa * u2 * (L + u1);
                                dNdeta[a] = 0.25 * fb * u1 * (L + u2);
                            } else if (fa == 0.0) {
                                N[a]      = 0.5 * (1.0 - xi * xi) * (1.0 + eta * fb);
                                dNdxi[a]  = -xi * (1.0 + eta * fb);
                                dNdeta[a] = 0.5 * (1.0 - xi * xi) * fb;
                            } else {
                                N[a]      = 0.5 * (1.0 + xi * fa) * (1.0 - eta * eta);
                                dNdxi[a]  = 0.5 * fa * (1.0 - eta * eta);
                                dNdeta[a] = -eta * (1.0 + xi * fa);
                            }
                        }

                        double dx_dxi[3] = {0.0, 0.0, 0.0};
                        double dx_deta[3] = {0.0, 0.0, 0.0};
                        double face_center[3] = {0.0, 0.0, 0.0};
                        for (int a = 0; a < 8; ++a) {
                            for (int d = 0; d < 3; ++d) {
                                dx_dxi[d]  += dNdxi[a]  * xc[a][d];
                                dx_deta[d] += dNdeta[a] * xc[a][d];
                                face_center[d] += 0.125 * xc[a][d];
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

                        for (int a = 0; a < 8; ++a) {
                            for (int d = 0; d < 3; ++d) {
                                f[a][d] -= p * N[a] * m[d] * w;
                            }
                        }
                        if (need_derivative) {
                            for (int b = 0; b < 8; ++b) {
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
                                    for (int a = 0; a < 8; ++a) {
                                        for (int i = 0; i < 3; ++i) {
                                            derivative[3 * a + i][3 * b + j] -=
                                                p * N[a] * dm[i] * w;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for (int a = 0; a < 8; ++a) {
                    auto& ext = registry.get_or_emplace<Component::ExternalForce>(
                        conn.nodes[face_nodes[a]], 0.0, 0.0, 0.0);
                    ext.fx += f[a][0];
                    ext.fy += f[a][1];
                    ext.fz += f[a][2];
                }
                if (need_derivative) {
                    for (int a = 0; a < 8; ++a) {
                        for (int i = 0; i < 3; ++i) {
                            const int row = dof_map->get_dof_index(conn.nodes[face_nodes[a]], i);
                            if (row < 0 || row >= dof_map->num_total_dofs) continue;
                            for (int b = 0; b < 8; ++b) {
                                for (int j = 0; j < 3; ++j) {
                                    const double value = derivative[3 * a + i][3 * b + j];
                                    if (value == 0.0) continue;
                                    const int col = dof_map->get_dof_index(conn.nodes[face_nodes[b]], j);
                                    if (col >= 0 && col < dof_map->num_total_dofs) {
                                        force_derivative->emplace_back(row, col, value);
                                    }
                                }
                            }
                        }
                    }
                }
                ++applied_faces;
                continue;
            }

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
