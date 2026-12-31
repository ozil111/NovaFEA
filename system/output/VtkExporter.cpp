// system/output/VtkExporter.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "output/VtkExporter.h"
#include "output/ElementResults.h"
#include "DataContext.h"
#include "components/mesh_components.h"
#include "components/analysis_component.h"
#include "element/stress_utils.h"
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
    bool volume = false;
    bool logarithmic = false;
    bool any() const { return stress || strain || vonmises || volume; }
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

// --- Per-cell element fields -------------------------------------------------
// 单元结果统一由 output/ElementResults 读取与恢复（已接受历史优先，小应变走各
// 单元恢复内核）；本文件只负责按网格 cell 顺序取值并写文件。
//
// 配置驱动的 VTK/VTU 当前契约只输出 Tet4 (304)、C3D6 (306) 与 Hex8 (308) 的单元场；
// Tet10/Hex20 的 VTK 字段属于后续可单独验证的行为变更。覆盖范围外的 cell 与
// 没有可用结果的 cell 一样按缺失值（零）写出。

output::ElementCoverage vtk_element_coverage() {
    output::ElementCoverage coverage;
    coverage.tet10 = false;
    coverage.hex20 = false;
    return coverage;
}

// One entry per cell, in the same iteration order the cells are written.
// nullptr marks a cell without an element field (written as zeros).
using CellFields = std::vector<const output::ElementResult*>;

CellFields collect_cell_fields(const entt::registry& registry,
                               const ElementFieldRequest& req,
                               output::ElementResultCache& results,
                               output::ElementCoverage coverage = vtk_element_coverage()) {
    CellFields fields;
    if (!req.any())
        return fields;

    auto cell_view = registry.view<Component::Connectivity, Component::ElementType>();
    fields.reserve(cell_view.size_hint());
    for (auto cell_entity : cell_view) {
        const int type_id = cell_view.get<Component::ElementType>(cell_entity).type_id;
        fields.push_back(coverage.accepts(type_id) ? &results.get(cell_entity) : nullptr);
    }
    return fields;
}

// --- CellData writers (shared by legacy and XML exporters) -------------------

// Internal Voigt index -> Abaqus component name (S13 = xz, S23 = yz)
const char* stress_comp_name(int c) {
    static const char* names[6] = {"S11", "S22", "S33", "S12", "S23", "S13"};
    return names[c];
}
const char* strain_comp_name(int c) {
    static const char* names[6] = {"E11", "E22", "E33", "E12", "E23", "E13"};
    return names[c];
}

// Largest per-cell integration-point count among valid cells (1 when no cell
// carries per-IP data). The per-IP arrays are written for ip < this value;
// cells with fewer points fall back to their single (averaged) value.
int max_ip_count(const CellFields& fields) {
    int n = 1;
    for (const auto* result : fields)
        if (result != nullptr && result->valid && result->n_ip > n)
            n = result->n_ip;
    return n;
}

// Value of component c at integration point ip (0-based) for a multi-point
// cell; cells without a value at that point (fewer IPs, or no per-IP data)
// fall back to their single (averaged) value so the arrays stay defined for
// every cell in mixed meshes.
double ip_value_or_single(const output::ElementResult* result, bool stress, int ip, int c) {
    if (result == nullptr || !result->valid)
        return 0.0;
    if (result->n_ip > 1 && ip < result->n_ip)
        return stress ? result->ip_stress(ip, c) : result->ip_strain(ip, c);
    return stress ? result->stress[c] : result->strain[c];
}

// Von Mises at integration point ip (0-based) for a multi-point cell;
// fallback to the cell value otherwise.
double ip_von_mises_or_single(const output::ElementResult* result, int ip) {
    if (result == nullptr || !result->valid)
        return 0.0;
    if (result->n_ip > 1 && ip < result->n_ip) {
        Eigen::Vector<double, 6> s;
        for (int c = 0; c < 6; ++c)
            s[c] = result->ip_stress(ip, c);
        return compute_von_mises(s);
    }
    return compute_von_mises(result->stress);
}

// Legacy: one SCALARS block per component. count must equal the CELLS count
// already written; fields are padded with missing cells if shorter.
void write_legacy_cell_data(std::ostream& out, size_t count,
                            CellFields fields,
                            const ElementFieldRequest& req) {
    const char* strain_prefix = req.logarithmic ? "L" : "";
    if (fields.size() < count)
        fields.resize(count, nullptr);
    out << "\nCELL_DATA " << count << '\n';
    if (req.volume) {
        out << "SCALARS EVOL float 1\nLOOKUP_TABLE default\n";
        for (const auto* result : fields)
            out << result->evol << '\n';
    }
    if (req.stress) {
        for (int c = 0; c < 6; ++c) {
            out << "SCALARS " << stress_comp_name(c) << " float 1\n";
            out << "LOOKUP_TABLE default\n";
            for (const auto* result : fields)
                out << (result != nullptr && result->valid ? result->stress[c] : 0.0) << '\n';
        }
    }
    if (req.vonmises) {
        out << "SCALARS VonMises float 1\n";
        out << "LOOKUP_TABLE default\n";
        for (const auto* result : fields)
            out << (result != nullptr && result->valid ? compute_von_mises(result->stress) : 0.0) << '\n';
    }
    if (req.strain) {
        for (int c = 0; c < 6; ++c) {
            out << "SCALARS " << strain_prefix << strain_comp_name(c) << " float 1\n";
            out << "LOOKUP_TABLE default\n";
            for (const auto* result : fields)
                out << (result != nullptr && result->valid ? result->strain[c] : 0.0) << '\n';
        }
    }
    // Per-integration-point arrays for multi-point cells (C3D8: 8 points,
    // C3D6: 2 points). Cells without a value at that point repeat their
    // single (averaged) value.
    const int max_ip = max_ip_count(fields);
    if (max_ip > 1) {
        if (req.stress) {
            for (int ip = 0; ip < max_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    out << "SCALARS " << stress_comp_name(c) << "_IP" << (ip + 1) << " float 1\n";
                    out << "LOOKUP_TABLE default\n";
                    for (const auto* result : fields)
                        out << ip_value_or_single(result, true, ip, c) << '\n';
                }
            }
        }
        if (req.vonmises) {
            for (int ip = 0; ip < max_ip; ++ip) {
                out << "SCALARS VonMises_IP" << (ip + 1) << " float 1\n";
                out << "LOOKUP_TABLE default\n";
                for (const auto* result : fields)
                    out << ip_von_mises_or_single(result, ip) << '\n';
            }
        }
        if (req.strain) {
            for (int ip = 0; ip < max_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    out << "SCALARS " << strain_prefix << strain_comp_name(c) << "_IP" << (ip + 1) << " float 1\n";
                    out << "LOOKUP_TABLE default\n";
                    for (const auto* result : fields)
                        out << ip_value_or_single(result, false, ip, c) << '\n';
                }
            }
        }
    }
}

void write_xml_cell_data(std::ostream& out, CellFields fields,
                         const ElementFieldRequest& req) {
    if (fields.empty())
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
            vals.reserve(fields.size());
            for (const auto* result : fields)
                vals.push_back(result != nullptr && result->valid ? result->stress[c] : 0.0);
            write_array(stress_comp_name(c), vals);
        }
    }
    if (req.vonmises) {
        std::vector<double> vals;
        vals.reserve(fields.size());
        for (const auto* result : fields)
            vals.push_back(result != nullptr && result->valid ? compute_von_mises(result->stress) : 0.0);
        write_array("VonMises", vals);
    }
    if (req.strain) {
        for (int c = 0; c < 6; ++c) {
            std::vector<double> vals;
            vals.reserve(fields.size());
            for (const auto* result : fields)
                vals.push_back(result != nullptr && result->valid ? result->strain[c] : 0.0);
            write_array(strain_comp_name(c), vals);
        }
    }
    // Per-integration-point arrays for multi-point cells (C3D8: 8 points,
    // C3D6: 2 points). Cells without a value at that point repeat their
    // single (averaged) value.
    const int max_ip = max_ip_count(fields);
    if (max_ip > 1) {
        if (req.stress) {
            for (int ip = 0; ip < max_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    std::vector<double> vals;
                    vals.reserve(fields.size());
                    for (const auto* result : fields)
                        vals.push_back(ip_value_or_single(result, true, ip, c));
                    std::string name = std::string(stress_comp_name(c)) + "_IP" + std::to_string(ip + 1);
                    write_array(name.c_str(), vals);
                }
            }
        }
        if (req.vonmises) {
            for (int ip = 0; ip < max_ip; ++ip) {
                std::vector<double> vals;
                vals.reserve(fields.size());
                for (const auto* result : fields)
                    vals.push_back(ip_von_mises_or_single(result, ip));
                std::string name = "VonMises_IP" + std::to_string(ip + 1);
                write_array(name.c_str(), vals);
            }
        }
        if (req.strain) {
            for (int ip = 0; ip < max_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    std::vector<double> vals;
                    vals.reserve(fields.size());
                    for (const auto* result : fields)
                        vals.push_back(ip_value_or_single(result, false, ip, c));
                    std::string name = std::string(strain_comp_name(c)) + "_IP" + std::to_string(ip + 1);
                    write_array(name.c_str(), vals);
                }
            }
        }
    }
    out << "      </CellData>\n";
}

} // namespace

bool VtkExporter::save(const std::string& filepath, const DataContext& data_context,
                       entt::entity output_entity, output::ElementResultCache* element_results,
                       Fields fields) {
    const auto& registry = data_context.registry;
    auto pos_view = registry.view<Component::Position>();
    auto cell_view = registry.view<Component::Connectivity, Component::ElementType>();

    const size_t num_points = pos_view.size();
    const size_t num_cells  = cell_view.size_hint();
    if (num_points == 0 || num_cells == 0) {
        spdlog::warn("VtkExporter: no points or no cells, skip.");
        return false;
    }

    // 单元结果必须来自已准备的离散问题 (AGENTS.md P6): 先取出全部单元结果, 未绑定
    // 的单元使整次导出失败, 不写出看似有效的部分结果。
    const bool snapshot = fields != Fields::Configured;
    const auto coverage = snapshot ? output::ElementCoverage{} : vtk_element_coverage();
    output::ElementResultCache local_results(registry, coverage);
    output::ElementResultCache& results =
        element_results != nullptr ? *element_results : local_results;
    auto elem_req = snapshot ? ElementFieldRequest{true, true, true, true}
                             : resolve_element_request(registry, output_entity);
    if (elem_req.any()) {
        bool have_measure = false;
        for (auto cell_entity : cell_view) {
            const int type_id = cell_view.get<Component::ElementType>(cell_entity).type_id;
            if (!coverage.accepts(type_id)) {
                if (!snapshot) continue;
                spdlog::error("VTK snapshot: unsupported element type {}", type_id);
                return false;
            }
            const auto& result = results.get(cell_entity);
            if (snapshot) {
                const bool logarithmic = result.strain_measure == output::StrainMeasure::LogStrain;
                if (!result.valid || (have_measure && elem_req.logarithmic != logarithmic)) {
                    spdlog::error("VTK snapshot: missing or incompatible fields for element {}", result.uid);
                    return false;
                }
                elem_req.logarithmic = logarithmic;
                have_measure = true;
            }
        }
        if (results.unbound_count() > 0) {
            spdlog::error("VtkExporter: {} cell(s) are not bound in the prepared discrete "
                          "problem; result export aborted.", results.unbound_count());
            return false;
        }
    }

    // Build stable node ordering
    std::vector<entt::entity> node_entities;
    node_entities.reserve(num_points);
    for (auto e : pos_view)
        node_entities.push_back(e);

    if (snapshot) {
        for (auto node : node_entities) {
            if (!registry.all_of<Component::Displacement>(node) ||
                (fields == Fields::ExplicitSnapshot &&
                 !registry.all_of<Component::Velocity, Component::Acceleration>(node))) {
                spdlog::error("VTK snapshot: missing nodal state");
                return false;
            }
        }
    }

    std::unordered_map<entt::entity, size_t> entity_to_index;
    entity_to_index.reserve(node_entities.size());
    for (size_t i = 0; i < node_entities.size(); ++i)
        entity_to_index[node_entities[i]] = i;

    std::ofstream out(filepath);
    if (!out.is_open()) {
        spdlog::error("VtkExporter could not open file: {}", filepath);
        return false;
    }

    if (snapshot) out.precision(9);
    // Header
    out << "# vtk DataFile Version 3.0\n";
    out << "NovaFEA legacy VTK output\n";
    out << "ASCII\n";
    out << "DATASET UNSTRUCTURED_GRID\n";

    // Points: current configuration = reference Position + Displacement
    out << "POINTS " << num_points << " float\n";
    for (entt::entity e : node_entities) {
        const auto& p = registry.get<Component::Position>(e);
        double x = p.x;
        double y = p.y;
        double z = p.z;
        if (const auto* d = registry.try_get<Component::Displacement>(e)) {
            x += d->dx;
            y += d->dy;
            z += d->dz;
        }
        out << x << ' ' << y << ' ' << z << '\n';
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
    const bool want_disp = snapshot || wants_displacement(registry, output_entity);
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

    if (fields == Fields::ExplicitSnapshot) {
        out << "VECTORS Velocity float\n";
        for (auto e : node_entities) {
            const auto& v = registry.get<Component::Velocity>(e);
            out << v.vx << ' ' << v.vy << ' ' << v.vz << '\n';
        }
        out << "VECTORS Acceleration float\n";
        for (auto e : node_entities) {
            const auto& a = registry.get<Component::Acceleration>(e);
            out << a.ax << ' ' << a.ay << ' ' << a.az << '\n';
        }
    }

    // CellData: element stress / strain / von Mises (honours element_output)
    if (elem_req.any()) {
        write_legacy_cell_data(out, num_cells, collect_cell_fields(registry, elem_req, results, coverage), elem_req);
    }

    out.flush();
    if (!out) {
        spdlog::error("VtkExporter failed while writing: {}", filepath);
        return false;
    }
    spdlog::info("VtkExporter wrote: {}", filepath);
    return true;
}

bool VtkExporter::save_xml(const std::string& filepath, const DataContext& data_context,
                           entt::entity output_entity, output::ElementResultCache* element_results) {
    const auto& registry = data_context.registry;
    auto pos_view = registry.view<Component::Position>();
    auto cell_view = registry.view<Component::Connectivity, Component::ElementType>();

    const size_t num_points = pos_view.size();
    const size_t num_cells  = cell_view.size_hint();
    if (num_points == 0 || num_cells == 0) {
        spdlog::warn("VtkExporter: no points or no cells, skip.");
        return false;
    }

    // 单元结果必须来自已准备的离散问题 (AGENTS.md P6): 先取出全部单元结果, 未绑定
    // 的单元使整次导出失败, 不写出看似有效的部分结果。
    output::ElementResultCache local_results(registry, vtk_element_coverage());
    output::ElementResultCache& results =
        element_results != nullptr ? *element_results : local_results;
    const ElementFieldRequest elem_req = resolve_element_request(registry, output_entity);
    if (elem_req.any()) {
        const output::ElementCoverage coverage = vtk_element_coverage();
        for (auto cell_entity : cell_view) {
            const int type_id = cell_view.get<Component::ElementType>(cell_entity).type_id;
            if (coverage.accepts(type_id)) results.get(cell_entity);
        }
        if (results.unbound_count() > 0) {
            spdlog::error("VtkExporter: {} cell(s) are not bound in the prepared discrete "
                          "problem; result export aborted.", results.unbound_count());
            return false;
        }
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

    // Points: current configuration = reference Position + Displacement
    out << "      <Points>\n";
    out << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (entt::entity e : node_entities) {
        const auto& p = registry.get<Component::Position>(e);
        double x = p.x;
        double y = p.y;
        double z = p.z;
        if (const auto* d = registry.try_get<Component::Displacement>(e)) {
            x += d->dx;
            y += d->dy;
            z += d->dz;
        }
        out << "          " << x << ' ' << y << ' ' << z << '\n';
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
    if (elem_req.any()) {
        write_xml_cell_data(out, collect_cell_fields(registry, elem_req, results), elem_req);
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

    out.flush();
    if (!out) {
        spdlog::error("VtkExporter failed while writing: {}", filepath);
        return false;
    }
    spdlog::info("VtkExporter wrote: {}", filepath);
    return true;
}
