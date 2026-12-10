// system/output/VtkExporter.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "output/VtkExporter.h"
#include "DataContext.h"
#include "components/mesh_components.h"
#include "components/analysis_component.h"
#include "components/material_components.h"
#include "components/property_components.h"
#include "TopologyData.h"
#include "state/StateManager.h"
#include "element/tet4/Tet4StiffnessMatrix.h"
#include "element/c3d8r/C3D8RStiffnessMatrix.h"
#include "element/c3d8/C3D8StiffnessMatrix.h"
#include "element/c3d8i/C3D8IStiffnessMatrix.h"
#include "element/c3d6/C3D6StiffnessMatrix.h"
#include "components/element_state_components.h"
#include "element/stress_utils.h"
#include "../element/FormulationRegistry.h"
#include <spdlog/spdlog.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

int toVtkCellType(int type_id) {
    switch (type_id) {
        case 304: return 10;   // Tetra4  -> VTK_TETRA
        case 306: return 13;   // Penta6  -> VTK_WEDGE
        case 308: return 12;   // Hexa8   -> VTK_HEXAHEDRON
        case 310: return 24;   // Tetra10 -> VTK_QUADRATIC_TETRA
        case 320: return 25;   // Hexa20  -> VTK_QUADRATIC_HEXAHEDRON
        default:  return 12;
    }
}

int nodesPerCell(int type_id) {
    switch (type_id) {
        case 304: return 4;
        case 306: return 6;
        case 308: return 8;
        case 310: return 10;
        case 320: return 20;
        default:  return 8;
    }
}

// --- Output request resolution ---------------------------------------------
// Tokens are matched case-insensitively, no aliases. When no output
// configuration exists the historical behaviour (displacement only) applies.

bool list_contains_token(const std::vector<std::string>& list, const char* token) {
    const size_t len = std::strlen(token);
    for (const auto& s : list) {
        if (s.size() != len) continue;
        bool equal = true;
        for (size_t i = 0; i < len; ++i) {
            if (std::tolower(static_cast<unsigned char>(s[i])) != token[i]) {
                equal = false;
                break;
            }
        }
        if (equal) return true;
    }
    return false;
}

struct ElementFieldRequest {
    bool stress = false;
    bool strain = false;
    bool vonmises = false;
    bool any() const { return stress || strain || vonmises; }
};

ElementFieldRequest resolve_element_request(const entt::registry& registry, entt::entity output_entity) {
    ElementFieldRequest req;
    if (output_entity == entt::null || !registry.valid(output_entity))
        return req;
    if (registry.all_of<Component::ElementOutput>(output_entity)) {
        const auto& list = registry.get<Component::ElementOutput>(output_entity).element_output;
        req.stress   = list_contains_token(list, "stress");
        req.strain   = list_contains_token(list, "strain");
        req.vonmises = list_contains_token(list, "vonmises");
    }
    return req;
}

bool wants_displacement(const entt::registry& registry, entt::entity output_entity) {
    if (output_entity == entt::null || !registry.valid(output_entity))
        return true;
    if (registry.all_of<Component::NodeOutput>(output_entity)) {
        const auto& list = registry.get<Component::NodeOutput>(output_entity).node_output;
        return list_contains_token(list, "displacement");
    }
    return true;
}

// --- Per-cell element field computation -------------------------------------

struct ElementCellData {
    bool valid = false;
    Eigen::Vector<double, 6> stress; // Voigt: xx, yy, zz, xy, yz, xz
    Eigen::Vector<double, 6> strain;
    // Multi-integration-point cells (C3D8 full integration: 8 Gauss points,
    // C3D6: 2 Gauss points): per-integration-point field in Abaqus IP order.
    // n_ip > 1 marks such cells; stress/strain above then hold the arithmetic
    // mean over the n_ip points (cell-averaged field). Rows beyond n_ip are
    // never read.
    int n_ip = 1;
    Eigen::Matrix<double, 8, 6> stress_ip;
    Eigen::Matrix<double, 8, 6> strain_ip;
};

// Internal Voigt index -> Abaqus component name (S13 = xz, S23 = yz)
const char* stress_comp_name(int c) {
    static const char* names[6] = {"S11", "S22", "S33", "S12", "S23", "S13"};
    return names[c];
}
const char* strain_comp_name(int c) {
    static const char* names[6] = {"E11", "E22", "E33", "E12", "E23", "E13"};
    return names[c];
}

// Compute stress/strain for all cells in the same iteration order the cells
// are written. Supported: Tet4 (304), Hex8 (308) and C3D6 (306).
//   - Hex8 (308) with an accepted C3D8FullLGState (C3D8 full-integration
//     NLGEOM path): per-IP history at the 8 Gauss points; the single-value
//     arrays hold the Gauss-point mean.
//   - Hex8 (308) / Tet4 (304) with an accepted C3D8LGState (NLGEOM path):
//     output the accepted Cauchy stress / log strain (UEL svars 7:12 / 1:6
//     semantics).
//   - Hex8 (308) full integration (C3D8, IntegrationPoints > 1): per-IP
//     field at the 8 Gauss points; the single-value arrays hold the
//     Gauss-point mean.
//   - Hex8R (308) small-strain fallback: B-bar uniform-strain recovery
//     (volume-averaged gradients, uel_implicit.for stress recovery).
//   - Tet4 (304): constant-strain recovery from current-configuration B.
//   - C3D6 (306): small-strain recovery at the 2 Gauss points (triangle
//     centroid x axial t = -/+1/sqrt(3)); the single-value arrays hold the
//     mean over the 2 points.
// Element histories are read from the accepted solver state by element UID
// (docs/state.md), never from ad-hoc registry components.
// Unsupported types / lookup failures yield invalid entries (written as zeros).
std::vector<ElementCellData> compute_element_cell_data(
    const entt::registry& registry,
    const ElementFieldRequest& req)
{
    std::vector<ElementCellData> cells;
    if (!req.any())
        return cells;

    auto cell_view = registry.view<Component::Connectivity, Component::ElementType>();
    cells.reserve(cell_view.size_hint());

    const bool has_topology = registry.ctx().contains<std::unique_ptr<TopologyData>>();
    const auto* topology = has_topology
        ? registry.ctx().get<std::unique_ptr<TopologyData>>().get()
        : nullptr;

    const state::StateManager* manager = state::StateManager::find(registry);
    const state::AcceptedState* solver_state =
        manager == nullptr ? nullptr : &manager->accepted();

    for (auto cell_entity : cell_view) {
        ElementCellData cd;
        const auto& etype = cell_view.get<Component::ElementType>(cell_entity);
        const bool is_tet4  = etype.type_id == 304;
        const bool is_hex8r = etype.type_id == 308;
        const bool is_wedge = etype.type_id == 306;
        const int eid = registry.all_of<Component::ElementUid>(cell_entity)
            ? registry.get<Component::ElementUid>(cell_entity).value
            : -1;

        if (is_hex8r && solver_state != nullptr) {
            // C3D8I NLGEOM: per-IP history with the accumulated enhanced
            // deformation gradient; LE already includes the incompatible
            // modes, so it is read as stored (no recomputation).
            const Component::C3D8ILGState* incomp =
                solver_state->incompatible_history(eid);
            if (incomp != nullptr) {
                for (int ip = 0; ip < 8; ++ip) {
                    for (int c = 0; c < 6; ++c) {
                        cd.stress_ip(ip, c) = incomp->stress[ip][c];
                        cd.strain_ip(ip, c) = incomp->le_strain[ip][c];
                    }
                }
                cd.n_ip = 8;
                cd.stress = cd.stress_ip.colwise().mean().transpose();
                cd.strain = cd.strain_ip.colwise().mean().transpose();
                cd.valid = true;
                cells.push_back(cd);
                continue;
            }
            // C3D8 full-integration NLGEOM: per-IP history state; the
            // single-value arrays hold the Gauss-point mean (same
            // convention as the small-strain C3D8 per-IP field).
            const Component::C3D8FullLGState* full = solver_state->full_history(eid);
            if (full != nullptr) {
                for (int ip = 0; ip < 8; ++ip) {
                    for (int c = 0; c < 6; ++c) {
                        cd.stress_ip(ip, c) = full->stress[ip][c];
                        cd.strain_ip(ip, c) = full->le_strain[ip][c];
                    }
                }
                cd.n_ip = 8;
                cd.stress = cd.stress_ip.colwise().mean().transpose();
                cd.strain = cd.strain_ip.colwise().mean().transpose();
                cd.valid = true;
                cells.push_back(cd);
                continue;
            }
        }

        if ((is_tet4 || is_hex8r) && solver_state != nullptr) {
            // NLGEOM: stress is a history quantity (Hughes-Winget rotated
            // Cauchy stress); it cannot be recomputed from B*u, so read the
            // accepted element state directly (same as CsvExporter).
            const Component::C3D8LGState* reduced = solver_state->reduced_history(eid);
            if (reduced != nullptr) {
                for (int c = 0; c < 6; ++c) {
                    cd.stress[c] = reduced->stress[c];
                    cd.strain[c] = reduced->le_strain[c];
                }
                cd.valid = true;
                cells.push_back(cd);
                continue;
            }
        }

        if ((is_tet4 || is_hex8r || is_wedge) && topology != nullptr) {
            if (eid >= 0 && static_cast<size_t>(eid) < topology->element_uid_to_material_map.size()) {
                entt::entity mat_entity = topology->element_uid_to_material_map[static_cast<size_t>(eid)];
                if (mat_entity != entt::null && registry.all_of<Component::LinearElasticMatrix>(mat_entity)) {
                    const auto& mat = registry.get<Component::LinearElasticMatrix>(mat_entity);
                    if (mat.is_initialized) {
                        Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> D(mat.D);
                        if (is_wedge) {
                            // C3D6：2 个积分点逐点场 + 两点均值
                            Eigen::Matrix<double, 2, 6> stress2;
                            Eigen::Matrix<double, 2, 6> strain2;
                            double evol = 0.0;
                            if (compute_c3d6_stress_strain_ip(registry, cell_entity, D,
                                                              stress2, strain2, evol)) {
                                cd.stress_ip.topRows<2>() = stress2;
                                cd.strain_ip.topRows<2>() = strain2;
                                cd.n_ip = 2;
                                cd.stress = stress2.colwise().mean().transpose();
                                cd.strain = strain2.colwise().mean().transpose();
                                cd.valid = true;
                            }
                        } else if (is_hex8r && formulation::element_integration_points(registry, cell_entity) > 1) {
                            // C3D8 / C3D8I（同为 308 + 8 点，公式不同）：
                            // 逐积分点场 + 单元均值，按公式身份分派。
                            double evol = 0.0;
                            const formulation::Definition* definition =
                                formulation::resolve_element(registry, cell_entity, nullptr, nullptr);
                            const bool incompatible_modes =
                                definition != nullptr &&
                                definition->stiffness == formulation::StiffnessKernel::C3D8I;
                            const bool ok = incompatible_modes
                                ? compute_c3d8i_stress_strain_ip(registry, cell_entity, D,
                                                                 cd.stress_ip, cd.strain_ip, evol)
                                : compute_c3d8_stress_strain_ip(registry, cell_entity, D,
                                                                cd.stress_ip, cd.strain_ip, evol);
                            if (ok) {
                                cd.n_ip = 8;
                                cd.stress = cd.stress_ip.colwise().mean().transpose();
                                cd.strain = cd.strain_ip.colwise().mean().transpose();
                                cd.valid = true;
                            }
                        } else {
                            cd.valid = is_tet4
                                ? compute_tet4_stress_strain(registry, cell_entity, D, cd.stress, cd.strain)
                                : compute_c3d8r_stress_strain(registry, cell_entity, D, cd.stress, cd.strain);
                        }
                    }
                }
            }
        }
        cells.push_back(cd);
    }
    return cells;
}

// --- CellData writers (shared by legacy and XML exporters) -------------------

// Largest per-cell integration-point count among valid cells (1 when no cell
// carries per-IP data). The per-IP arrays are written for ip < this value;
// cells with fewer points fall back to their single (averaged) value.
int max_ip_count(const std::vector<ElementCellData>& cell_data) {
    int n = 1;
    for (const auto& cd : cell_data)
        if (cd.valid && cd.n_ip > n)
            n = cd.n_ip;
    return n;
}

// Value of component c at integration point ip (0-based) for a multi-point
// cell; cells without a value at that point (fewer IPs, or no per-IP data)
// fall back to their single (averaged) value so the arrays stay defined for
// every cell in mixed meshes.
double ip_value_or_single(const ElementCellData& cd,
                          const Eigen::Matrix<double, 8, 6>& ip_field,
                          int ip, int c, double single_value) {
    if (cd.valid && cd.n_ip > 1 && ip < cd.n_ip)
        return ip_field(ip, c);
    return cd.valid ? single_value : 0.0;
}

// Von Mises at integration point ip (0-based) for a multi-point cell;
// fallback to the cell value otherwise.
double ip_von_mises_or_single(const ElementCellData& cd, int ip) {
    if (!cd.valid)
        return 0.0;
    if (cd.n_ip > 1 && ip < cd.n_ip) {
        Eigen::Vector<double, 6> s = cd.stress_ip.row(ip).transpose();
        return compute_von_mises(s);
    }
    return compute_von_mises(cd.stress);
}

// Legacy: one SCALARS block per component. count must equal the CELLS count
// already written; cell_data is padded with zeros if shorter.
void write_legacy_cell_data(std::ostream& out, size_t count,
                            std::vector<ElementCellData> cell_data,
                            const ElementFieldRequest& req) {
    if (cell_data.size() < count)
        cell_data.resize(count);
    out << "\nCELL_DATA " << count << '\n';
    if (req.stress) {
        for (int c = 0; c < 6; ++c) {
            out << "SCALARS " << stress_comp_name(c) << " float 1\n";
            out << "LOOKUP_TABLE default\n";
            for (const auto& cd : cell_data)
                out << (cd.valid ? cd.stress[c] : 0.0) << '\n';
        }
    }
    if (req.vonmises) {
        out << "SCALARS VonMises float 1\n";
        out << "LOOKUP_TABLE default\n";
        for (const auto& cd : cell_data)
            out << (cd.valid ? compute_von_mises(cd.stress) : 0.0) << '\n';
    }
    if (req.strain) {
        for (int c = 0; c < 6; ++c) {
            out << "SCALARS " << strain_comp_name(c) << " float 1\n";
            out << "LOOKUP_TABLE default\n";
            for (const auto& cd : cell_data)
                out << (cd.valid ? cd.strain[c] : 0.0) << '\n';
        }
    }
    // Per-integration-point arrays for multi-point cells (C3D8: 8 points,
    // C3D6: 2 points). Cells without a value at that point repeat their
    // single (averaged) value.
    const int max_ip = max_ip_count(cell_data);
    if (max_ip > 1) {
        if (req.stress) {
            for (int ip = 0; ip < max_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    out << "SCALARS " << stress_comp_name(c) << "_IP" << (ip + 1) << " float 1\n";
                    out << "LOOKUP_TABLE default\n";
                    for (const auto& cd : cell_data)
                        out << ip_value_or_single(cd, cd.stress_ip, ip, c, cd.stress[c]) << '\n';
                }
            }
        }
        if (req.vonmises) {
            for (int ip = 0; ip < max_ip; ++ip) {
                out << "SCALARS VonMises_IP" << (ip + 1) << " float 1\n";
                out << "LOOKUP_TABLE default\n";
                for (const auto& cd : cell_data)
                    out << ip_von_mises_or_single(cd, ip) << '\n';
            }
        }
        if (req.strain) {
            for (int ip = 0; ip < max_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    out << "SCALARS " << strain_comp_name(c) << "_IP" << (ip + 1) << " float 1\n";
                    out << "LOOKUP_TABLE default\n";
                    for (const auto& cd : cell_data)
                        out << ip_value_or_single(cd, cd.strain_ip, ip, c, cd.strain[c]) << '\n';
                }
            }
        }
    }
}

void write_xml_cell_data(std::ostream& out, std::vector<ElementCellData> cell_data,
                         const ElementFieldRequest& req) {
    if (cell_data.empty())
        return;
    out << "      <CellData>\n";
    auto write_array = [&out](const char* name, const std::vector<double>& values) {
        out << "        <DataArray type=\"Float64\" Name=\"" << name
            << "\" NumberOfComponents=\"1\" format=\"ascii\">\n";
        for (double v : values)
            out << "          " << v << '\n';
        out << "        </DataArray>\n";
    };
    if (req.stress) {
        for (int c = 0; c < 6; ++c) {
            std::vector<double> vals;
            vals.reserve(cell_data.size());
            for (const auto& cd : cell_data)
                vals.push_back(cd.valid ? cd.stress[c] : 0.0);
            write_array(stress_comp_name(c), vals);
        }
    }
    if (req.vonmises) {
        std::vector<double> vals;
        vals.reserve(cell_data.size());
        for (const auto& cd : cell_data)
            vals.push_back(cd.valid ? compute_von_mises(cd.stress) : 0.0);
        write_array("VonMises", vals);
    }
    if (req.strain) {
        for (int c = 0; c < 6; ++c) {
            std::vector<double> vals;
            vals.reserve(cell_data.size());
            for (const auto& cd : cell_data)
                vals.push_back(cd.valid ? cd.strain[c] : 0.0);
            write_array(strain_comp_name(c), vals);
        }
    }
    // Per-integration-point arrays for multi-point cells (C3D8: 8 points,
    // C3D6: 2 points). Cells without a value at that point repeat their
    // single (averaged) value.
    const int max_ip = max_ip_count(cell_data);
    if (max_ip > 1) {
        if (req.stress) {
            for (int ip = 0; ip < max_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    std::vector<double> vals;
                    vals.reserve(cell_data.size());
                    for (const auto& cd : cell_data)
                        vals.push_back(ip_value_or_single(cd, cd.stress_ip, ip, c, cd.stress[c]));
                    std::string name = std::string(stress_comp_name(c)) + "_IP" + std::to_string(ip + 1);
                    write_array(name.c_str(), vals);
                }
            }
        }
        if (req.vonmises) {
            for (int ip = 0; ip < max_ip; ++ip) {
                std::vector<double> vals;
                vals.reserve(cell_data.size());
                for (const auto& cd : cell_data)
                    vals.push_back(ip_von_mises_or_single(cd, ip));
                std::string name = "VonMises_IP" + std::to_string(ip + 1);
                write_array(name.c_str(), vals);
            }
        }
        if (req.strain) {
            for (int ip = 0; ip < max_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    std::vector<double> vals;
                    vals.reserve(cell_data.size());
                    for (const auto& cd : cell_data)
                        vals.push_back(ip_value_or_single(cd, cd.strain_ip, ip, c, cd.strain[c]));
                    std::string name = std::string(strain_comp_name(c)) + "_IP" + std::to_string(ip + 1);
                    write_array(name.c_str(), vals);
                }
            }
        }
    }
    out << "      </CellData>\n";
}

} // namespace

bool VtkExporter::save(const std::string& filepath, const DataContext& data_context, entt::entity output_entity) {
    const auto& registry = data_context.registry;
    auto pos_view = registry.view<Component::Position>();
    auto cell_view = registry.view<Component::Connectivity, Component::ElementType>();

    const size_t num_points = pos_view.size();
    const size_t num_cells  = cell_view.size_hint();
    if (num_points == 0 || num_cells == 0) {
        spdlog::warn("VtkExporter: no points or no cells, skip.");
        return false;
    }

    // Build stable node ordering
    std::vector<entt::entity> node_entities;
    node_entities.reserve(num_points);
    for (auto e : pos_view)
        node_entities.push_back(e);

    std::unordered_map<entt::entity, size_t> entity_to_index;
    entity_to_index.reserve(node_entities.size());
    for (size_t i = 0; i < node_entities.size(); ++i)
        entity_to_index[node_entities[i]] = i;

    std::ofstream out(filepath);
    if (!out.is_open()) {
        spdlog::error("VtkExporter could not open file: {}", filepath);
        return false;
    }

    // Header
    out << "# vtk DataFile Version 3.0\n";
    out << "NovaFEA legacy VTK output\n";
    out << "ASCII\n";
    out << "DATASET UNSTRUCTURED_GRID\n";

    // Points
    out << "POINTS " << num_points << " float\n";
    for (entt::entity e : node_entities) {
        const auto& p = registry.get<Component::Position>(e);
        out << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }

    // Cells: connectivity + offsets + types
    // First pass: compute total connectivity size
    int conn_size = 0;
    std::vector<int> offsets;
    std::vector<int> types;
    std::stringstream conn_ss;
    for (auto cell_entity : cell_view) {
        const auto& conn = cell_view.get<Component::Connectivity>(cell_entity);
        const auto& etype = cell_view.get<Component::ElementType>(cell_entity);
        int npc = nodesPerCell(etype.type_id);
        conn_ss << npc;
        for (entt::entity node_entity : conn.nodes) {
            auto it = entity_to_index.find(node_entity);
            if (it != entity_to_index.end())
                conn_ss << ' ' << it->second;
        }
        conn_ss << '\n';
        conn_size += npc + 1;
        offsets.push_back(conn_size);
        types.push_back(toVtkCellType(etype.type_id));
    }

    out << "\nCELLS " << num_cells << ' ' << conn_size << '\n';
    out << conn_ss.str();
    out << "\nCELL_TYPES " << num_cells << '\n';
    for (size_t i = 0; i < types.size(); ++i) {
        out << types[i] << '\n';
    }

    // PointData: Displacement vector (honours node_output configuration)
    const bool want_disp = wants_displacement(registry, output_entity);
    bool has_disp = false;
    if (want_disp) {
        for (entt::entity e : node_entities) {
            if (registry.all_of<Component::Displacement>(e)) {
                has_disp = true;
                break;
            }
        }
    }
    if (has_disp) {
        out << "\nPOINT_DATA " << num_points << '\n';
        out << "VECTORS Displacement float\n";
        for (entt::entity e : node_entities) {
            if (registry.all_of<Component::Displacement>(e)) {
                const auto& d = registry.get<Component::Displacement>(e);
                out << d.dx << ' ' << d.dy << ' ' << d.dz << '\n';
            } else {
                out << "0 0 0\n";
            }
        }
    }

    // CellData: element stress / strain / von Mises (honours element_output)
    const ElementFieldRequest elem_req = resolve_element_request(registry, output_entity);
    if (elem_req.any()) {
        std::vector<ElementCellData> cell_data = compute_element_cell_data(registry, elem_req);
        write_legacy_cell_data(out, num_cells, std::move(cell_data), elem_req);
    }

    spdlog::info("VtkExporter wrote: {}", filepath);
    return true;
}

bool VtkExporter::save_xml(const std::string& filepath, const DataContext& data_context, entt::entity output_entity) {
    const auto& registry = data_context.registry;
    auto pos_view = registry.view<Component::Position>();
    auto cell_view = registry.view<Component::Connectivity, Component::ElementType>();

    const size_t num_points = pos_view.size();
    const size_t num_cells  = cell_view.size_hint();
    if (num_points == 0 || num_cells == 0) {
        spdlog::warn("VtkExporter: no points or no cells, skip.");
        return false;
    }

    // Build stable node ordering (same as legacy writer)
    std::vector<entt::entity> node_entities;
    node_entities.reserve(num_points);
    for (auto e : pos_view)
        node_entities.push_back(e);

    std::unordered_map<entt::entity, size_t> entity_to_index;
    entity_to_index.reserve(node_entities.size());
    for (size_t i = 0; i < node_entities.size(); ++i)
        entity_to_index[node_entities[i]] = i;

    std::ofstream out(filepath);
    if (!out.is_open()) {
        spdlog::error("VtkExporter could not open file: {}", filepath);
        return false;
    }

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << num_points
        << "\" NumberOfCells=\"" << num_cells << "\">\n";

    // Points
    out << "      <Points>\n";
    out << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (entt::entity e : node_entities) {
        const auto& p = registry.get<Component::Position>(e);
        out << "          " << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    // Cells: connectivity + offsets + types
    out << "      <Cells>\n";
    out << "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";
    std::vector<long long> offsets;
    std::vector<int> types;
    long long acc = 0;
    for (auto cell_entity : cell_view) {
        const auto& conn = cell_view.get<Component::Connectivity>(cell_entity);
        const auto& etype = cell_view.get<Component::ElementType>(cell_entity);
        out << "         ";
        for (entt::entity node_entity : conn.nodes) {
            auto it = entity_to_index.find(node_entity);
            if (it != entity_to_index.end())
                out << ' ' << it->second;
        }
        out << '\n';
        acc += nodesPerCell(etype.type_id);
        offsets.push_back(acc);
        types.push_back(toVtkCellType(etype.type_id));
    }
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
    for (long long off : offsets)
        out << "          " << off << '\n';
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
    for (int t : types)
        out << "          " << t << '\n';
    out << "        </DataArray>\n";
    out << "      </Cells>\n";

    // CellData: element stress / strain / von Mises (honours element_output)
    const ElementFieldRequest elem_req = resolve_element_request(registry, output_entity);
    if (elem_req.any()) {
        std::vector<ElementCellData> cell_data = compute_element_cell_data(registry, elem_req);
        write_xml_cell_data(out, std::move(cell_data), elem_req);
    }

    // PointData: Displacement vector (honours node_output configuration)
    bool has_disp = false;
    if (wants_displacement(registry, output_entity)) {
        for (entt::entity e : node_entities) {
            if (registry.all_of<Component::Displacement>(e)) {
                has_disp = true;
                break;
            }
        }
    }
    if (has_disp) {
        out << "      <PointData>\n";
        out << "        <DataArray type=\"Float64\" Name=\"Displacement\" NumberOfComponents=\"3\" format=\"ascii\">\n";
        for (entt::entity e : node_entities) {
            if (registry.all_of<Component::Displacement>(e)) {
                const auto& d = registry.get<Component::Displacement>(e);
                out << "          " << d.dx << ' ' << d.dy << ' ' << d.dz << '\n';
            } else {
                out << "          0 0 0\n";
            }
        }
        out << "        </DataArray>\n";
        out << "      </PointData>\n";
    }

    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    spdlog::info("VtkExporter wrote: {}", filepath);
    return true;
}
