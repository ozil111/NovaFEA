// system/output/CsvExporter.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "output/CsvExporter.h"
#include "DataContext.h"
#include "components/mesh_components.h"
#include "components/material_components.h"
#include "components/property_components.h"
#include "components/element_state_components.h"
#include "contact/ContactSystem.h"
#include "element/c3d8r/C3D8RStiffnessMatrix.h"
#include "element/c3d8/C3D8StiffnessMatrix.h"
#include "element/c3d8i/C3D8IStiffnessMatrix.h"
#include "element/tet4/Tet4StiffnessMatrix.h"
#include "element/tet10/Tet10StiffnessMatrix.h"
#include "element/hex20/Hex20StiffnessMatrix.h"
#include "element/c3d6/C3D6StiffnessMatrix.h"
#include "TopologyData.h"
#include "state/StateManager.h"
#include "../element/FormulationRegistry.h"
#include <spdlog/spdlog.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <cmath>
#include <vector>
#include <algorithm>

namespace {

/** Map internal Voigt index [XX,YY,ZZ,XY,YZ,XZ] -> Abaqus order [S11,S22,S33,S12,S13,S23] */
static constexpr int g_abaqus_order[6] = {0, 1, 2, 3, 5, 4};

/** Abaqus component names for stress and strain */
static const char* g_stress_comps[6] = {"S11","S22","S33","S12","S13","S23"};
static const char* g_strain_comps[6] = {"E11","E22","E33","E12","E13","E23"};

static constexpr const char* INSTANCE_NAME = "PART-1-1";

} // namespace

bool CsvExporter::save(const std::string& prefix, const DataContext& data_context) {
    const auto& registry = data_context.registry;
    // Element histories are read from the accepted solver state (docs/state.md),
    // never from ad-hoc registry components.
    const state::StateManager* manager = state::StateManager::find(registry);
    const state::AcceptedState* solver_state =
        manager == nullptr ? nullptr : &manager->accepted();

    // ---- Disp CSV ----
    {
        std::string path = prefix + "_disp.csv";
        std::ofstream out(path);
        if (!out.is_open()) {
            spdlog::error("CsvExporter: cannot open {}", path);
            return false;
        }
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        out << "instance,node_label,u1,u2,u3,mag\n";

        // Collect nodes with NodeID, sorted by NodeID
        auto node_view = registry.view<Component::NodeUid>();
        std::vector<std::pair<int, entt::entity>> sorted_nodes;
        sorted_nodes.reserve(node_view.size());
        for (auto e : node_view) {
            sorted_nodes.emplace_back(registry.get<Component::NodeUid>(e).value, e);
        }
        std::sort(sorted_nodes.begin(), sorted_nodes.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        for (const auto& [nid, entity] : sorted_nodes) {
            double dx = 0.0, dy = 0.0, dz = 0.0;
            if (registry.all_of<Component::Displacement>(entity)) {
                const auto& d = registry.get<Component::Displacement>(entity);
                dx = d.dx;
                dy = d.dy;
                dz = d.dz;
            }
            double mag = std::sqrt(dx * dx + dy * dy + dz * dz);
            out << INSTANCE_NAME << ',' << nid << ','
                << dx << ',' << dy << ',' << dz << ',' << mag << '\n';
        }
        spdlog::info("CsvExporter: wrote {} ({} nodes)", path, sorted_nodes.size());
    }

    // ---- Elements CSV ----
    {
        std::string path = prefix + "_elements.csv";
        std::ofstream out(path);
        if (!out.is_open()) {
            spdlog::error("CsvExporter: cannot open {}", path);
            return false;
        }
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        out << "variable,component,location,instance,element_label,node_label,integration_point,value\n";

        // Need TopologyData for D matrix lookup
        if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
            spdlog::warn("CsvExporter: TopologyData not found, skipping elements CSV");
            // Still write empty elements CSV so comparison can proceed
            return true;
        }
        auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();

        // Collect elements with ElementID, sorted
        auto elem_view = registry.view<Component::ElementUid, Component::ElementType>();
        std::vector<std::tuple<int, entt::entity, int>> sorted_elems;
        for (auto e : elem_view) {
            int eid = registry.get<Component::ElementUid>(e).value;
            int type_id = registry.get<Component::ElementType>(e).type_id;
            sorted_elems.emplace_back(eid, e, type_id);
        }
        std::sort(sorted_elems.begin(), sorted_elems.end(),
                  [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });

        // First pass: compute stress/strain for all elements
        // Output matches Abaqus ODB extraction order:
        //   All S components (element-major -> IP-major -> component-minor),
        //   then all E components, then LE / EVOL.
        // LG (NLGEOM) elements (C3D8R 308 / Tet4 304) carry a C3D8LGState
        //   history component: output S (Cauchy) and LE (log strain) from
        //   the committed state instead of the small-strain recomputation.
        //   EVOL comes from the committed state for both 308 and 304.
        // C3D8 full-integration LG (308, IntegrationPoints > 1) carries the
        //   per-integration-point history component C3D8FullLGState: 8 IPs
        //   per element (8×6 S + 8×6 LE + 1 EVOL = 97 data rows, matching
        //   the Abaqus extract).
        // Small-strain elements compute EVOL geometrically (Abaqus EVOL
        //   measure): C3D8R as detJ(中心)*WG, C3D8 as the 8-IP volume sum,
        //   Tet4 as the exact tetrahedron volume, C3D6 as the 2-IP volume sum.
        // C3D8 (full integration, IntegrationPoints > 1) elements carry the
        //   per-integration-point field: 8 IPs per element (96 data rows for
        //   a single element, matching the Abaqus extract).
        // C3D6 (306) carries 2 IPs per element (2×6 S + 2×6 E + 1 EVOL =
        //   25 data rows, matching the Abaqus extract).
        struct ElemData {
            int eid = 0; Eigen::Vector<double, 6> stress; Eigen::Vector<double, 6> strain;
            double evol = 0.0; bool valid = false; bool is_lg = false;
            int type_id = 0;
            int n_ip = 1;
            // 容量取各单元类型积分点数最大值（C3D20 全积分 27 点）；
            // 输出循环按 n_ip 截断，低积分点类型只写前 n_ip 行。
            Eigen::Matrix<double, 27, 6> stress_ip;  // row = IP (Abaqus order), col = internal Voigt
            Eigen::Matrix<double, 27, 6> strain_ip;
        };
        std::vector<ElemData> elem_data;

        for (const auto& [eid, entity, type_id] : sorted_elems) {
            if (type_id != 308 && type_id != 304 && type_id != 310 && type_id != 320 &&
                type_id != 306) continue;

            ElemData ed;
            ed.eid = eid;
            ed.type_id = type_id;

            // LG 分支: 从状态层的已接受单元历史输出 (对应 UEL SVARS 提交值)。
            // C3D8I LG: 8 IP × S/LE + EVOL (历史含累计 F̄, LE 由它得到)
            // C3D8 全积分 LG: 8 IP × S/LE + EVOL
            // (97 行/单元, 行序对齐 Abaqus 提取; LG 套件 gap#1)
            if (type_id == 308) {
                const Component::C3D8ILGState* incomp =
                    solver_state != nullptr ? solver_state->incompatible_history(eid) : nullptr;
                if (incomp != nullptr) {
                    const auto& st = *incomp;
                    ed.is_lg = true;
                    ed.valid = true;
                    ed.n_ip = 8;
                    for (int ip = 0; ip < 8; ++ip) {
                        for (int c = 0; c < 6; ++c) {
                            ed.stress_ip(ip, c) = st.stress[ip][c];
                            ed.strain_ip(ip, c) = st.le_strain[ip][c];
                        }
                    }
                    ed.evol = st.evol;
                    elem_data.push_back(ed);
                    continue;
                }
                const Component::C3D8FullLGState* full =
                    solver_state != nullptr ? solver_state->full_history(eid) : nullptr;
                if (full != nullptr) {
                    const auto& st = *full;
                    ed.is_lg = true;
                    ed.valid = true;
                    ed.n_ip = 8;
                    for (int ip = 0; ip < 8; ++ip) {
                        for (int c = 0; c < 6; ++c) {
                            ed.stress_ip(ip, c) = st.stress[ip][c];
                            ed.strain_ip(ip, c) = st.le_strain[ip][c];
                        }
                    }
                    ed.evol = st.evol;
                    elem_data.push_back(ed);
                    continue;
                }
            }

            if (type_id == 308 || type_id == 304) {
                const Component::C3D8LGState* reduced =
                    solver_state != nullptr ? solver_state->reduced_history(eid) : nullptr;
                if (reduced != nullptr) {
                    const auto& st = *reduced;
                    ed.is_lg = true;
                    ed.valid = true;
                    for (int c = 0; c < 6; ++c) {
                        ed.stress[c] = st.stress[c];
                        ed.strain[c] = st.le_strain[c];
                    }
                    ed.evol = st.evol;
                    elem_data.push_back(ed);
                    continue;
                }
            }

            if (eid < 0 || static_cast<size_t>(eid) >= topology.element_uid_to_material_map.size())
                { elem_data.push_back(ed); continue; }
            entt::entity mat_entity = topology.element_uid_to_material_map[static_cast<size_t>(eid)];
            if (mat_entity == entt::null)
                { elem_data.push_back(ed); continue; }
            if (!registry.all_of<Component::LinearElasticMatrix>(mat_entity))
                { elem_data.push_back(ed); continue; }
            const auto& mat = registry.get<Component::LinearElasticMatrix>(mat_entity);
            if (!mat.is_initialized) { elem_data.push_back(ed); continue; }

            Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> D(mat.D);

            if (type_id == 308 && formulation::element_integration_points(registry, entity) > 1) {
                // C3D8I 与 C3D8 共享 308 / 8 点拓扑，但公式不同：
                // 按公式身份分派，避免把 C3D8I 静默算成 C3D8 全积分。
                const formulation::Definition* definition =
                    formulation::resolve_element(registry, entity, nullptr, nullptr);
                const bool incompatible_modes =
                    definition != nullptr &&
                    definition->stiffness == formulation::StiffnessKernel::C3D8I;
                Eigen::Matrix<double, 8, 6> stress8;
                Eigen::Matrix<double, 8, 6> strain8;
                ed.valid = incompatible_modes
                    ? compute_c3d8i_stress_strain_ip(registry, entity, D,
                                                     stress8, strain8, ed.evol)
                    : compute_c3d8_stress_strain_ip(registry, entity, D,
                                                    stress8, strain8, ed.evol);
                if (ed.valid) {
                    ed.n_ip = 8;
                    ed.stress_ip.topRows<8>() = stress8;
                    ed.strain_ip.topRows<8>() = strain8;
                }
            } else if (type_id == 308) {
                ed.valid = compute_c3d8r_stress_strain(registry, entity, D,
                                                       ed.stress, ed.strain,
                                                       &ed.evol);
            } else if (type_id == 310) {
                // 310 Tet10 (C3D10)：4 个高斯积分点 + EVOL，
                // stress_ip/strain_ip 仅前 4 行有效（输出循环按 n_ip 截断）
                Eigen::Matrix<double, 4, 6> stress4;
                Eigen::Matrix<double, 4, 6> strain4;
                ed.valid = compute_tet10_stress_strain_ip(registry, entity, D,
                                                          stress4, strain4, ed.evol);
                if (ed.valid) {
                    ed.n_ip = 4;
                    ed.stress_ip.topRows<4>() = stress4;
                    ed.strain_ip.topRows<4>() = strain4;
                }
            } else if (type_id == 320) {
                // 320 Hex20 (C3D20)：3×3×3 = 27 个高斯积分点 + EVOL
                ed.n_ip = 27;
                ed.valid = compute_hex20_stress_strain_ip(registry, entity, D,
                                                          ed.stress_ip, ed.strain_ip, ed.evol);
            } else if (type_id == 306) {
                // 306 C3D6 (楔形)：三角形重心 × 轴向两点 Gauss，2 个积分点 + EVOL
                // （EVOL = Σ w·detJ，与 Abaqus EVOL 同定义）
                Eigen::Matrix<double, 2, 6> stress2;
                Eigen::Matrix<double, 2, 6> strain2;
                ed.valid = compute_c3d6_stress_strain_ip(registry, entity, D,
                                                         stress2, strain2, ed.evol);
                if (ed.valid) {
                    ed.n_ip = 2;
                    ed.stress_ip.topRows<2>() = stress2;
                    ed.strain_ip.topRows<2>() = strain2;
                }
            } else {
                // 304 Tet4 (constant strain, single integration point at centroid)
                ed.valid = compute_tet4_stress_strain(registry, entity, D,
                                                      ed.stress, ed.strain,
                                                      &ed.evol);
            }
            elem_data.push_back(ed);
        }

        // Second pass: output in Abaqus order (all S element-major/IP-major,
        // then all E, then LE/EVOL). Stress: all 6 components for elem1 IP1..n,
        // then elem2, ...
        for (const auto& ed : elem_data) {
            if (!ed.valid) continue;
            for (int ip = 0; ip < ed.n_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    int idx = g_abaqus_order[c];
                    double v = (ed.n_ip > 1) ? ed.stress_ip(ip, idx) : ed.stress[idx];
                    out << "S," << g_stress_comps[c] << ",element," << INSTANCE_NAME
                        << ',' << ed.eid << ",," << (ip + 1) << ',' << v << '\n';
                }
            }
        }
        // Strain output is per-element: LG (NLGEOM) elements carry LE (log
        // strain) + EVOL from their committed history state, small-strain
        // elements carry E. A mixed model emits each element's own fields,
        // mirroring Abaqus ODB element output; pure models degenerate to the
        // historical single-group layout unchanged.
        static const char* g_le_comps[6] = {"LE11","LE22","LE33","LE12","LE13","LE23"};
        for (const auto& ed : elem_data) {
            if (!ed.valid || ed.is_lg) continue;
            for (int ip = 0; ip < ed.n_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    int idx = g_abaqus_order[c];
                    double v = (ed.n_ip > 1) ? ed.strain_ip(ip, idx) : ed.strain[idx];
                    out << "E," << g_strain_comps[c] << ",element," << INSTANCE_NAME
                        << ',' << ed.eid << ",," << (ip + 1) << ',' << v << '\n';
                }
            }
        }
        for (const auto& ed : elem_data) {
            if (!ed.valid || !ed.is_lg) continue;
            // C3D8 全积分 LG: 逐 IP 输出 (n_ip=8)；单点 LG 元素 (n_ip=1)
            // 沿用单值数组
            for (int ip = 0; ip < ed.n_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    int idx = g_abaqus_order[c];
                    double v = (ed.n_ip > 1) ? ed.strain_ip(ip, idx) : ed.strain[idx];
                    out << "LE," << g_le_comps[c] << ",element," << INSTANCE_NAME
                        << ',' << ed.eid << ",," << (ip + 1) << ',' << v << '\n';
                }
            }
        }
        for (const auto& ed : elem_data) {
            if (!ed.valid) continue;
            // EVOL 行无 integration_point (Abaqus 提取格式: 空列)；
            // 与 Abaqus 基准一致，所有实体单元（LG 与小应变、hex 与 tet）都输出
            out << "EVOL,value,element," << INSTANCE_NAME
                << ',' << ed.eid << ",,," << ed.evol << '\n';
        }
        spdlog::info("CsvExporter: wrote {}", path);
    }

    return true;
}

bool CsvExporter::write_contact_csv(const std::string& path,
                                    const std::vector<ContactHistoryRow>& rows) {
    std::ofstream out(path);
    if (!out.is_open()) {
        spdlog::error("CsvExporter: cannot open {}", path);
        return false;
    }

    out << std::scientific << std::setprecision(17);

    // Header: fixed columns + per-surface force triples
    size_t surface_count = 0;
    if (!rows.empty()) {
        surface_count = rows.front().surface_force.size() / 3;
    }
    out << "time,active_pairs,max_penetration,px,py,pz,ke";
    for (size_t s = 0; s < surface_count; ++s) {
        out << ",s" << s << "_fx,s" << s << "_fy,s" << s << "_fz";
    }
    out << '\n';

    for (const ContactHistoryRow& row : rows) {
        out << row.time << ',' << row.active_pairs << ',' << row.max_penetration
            << ',' << row.px << ',' << row.py << ',' << row.pz << ',' << row.ke;
        for (double value : row.surface_force) {
            out << ',' << value;
        }
        out << '\n';
    }

    spdlog::info("CsvExporter: wrote {} ({} rows, {} surface(s))",
                 path, rows.size(), surface_count);
    return true;
}
