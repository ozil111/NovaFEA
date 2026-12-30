// AbaqusExporter.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "exporter_abaqus/AbaqusExporter.h"
#include "components/mesh_components.h"
#include "components/material_components.h"
#include "components/property_components.h"
#include "components/load_components.h"
#include "components/analysis_component.h"
#include "components/simdroid_components.h"
#include "element/FormulationRegistry.h"
#include "ModelDiagnostics.h"
#include <spdlog/spdlog.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cctype>
#include <limits>
#include <map>
#include <unordered_map>

// ============================================================================
// Anonymous namespace - internal helpers
// ============================================================================
namespace {

// ---------------------------------------------------------------------------
// Numeric type ID -> Abaqus element type string (inverse of abaqus_type_to_id)
// ---------------------------------------------------------------------------

std::string id_to_abaqus_type(int type_id) {
    switch (type_id) {
        // Solid
        case 308: return "C3D8R";
        case 304: return "C3D4";
        case 310: return "C3D10M";
        case 320: return "C3D20R";
        case 306: return "C3D6";
        // Shell
        case 204: return "S4R";
        case 208: return "S8R";
        case 203: return "S3R";
        // Truss / Beam
        case 102: return "T3D2";
        case 103: return "B31";
        default:
            spdlog::warn("Unknown element type id {}, defaulting to C3D8R", type_id);
            return "C3D8R";
    }
}

// Hexa8 (type 308) 子类型判定：IntegrationPoints > 1 为 C3D8（全积分），
// 否则 C3D8R（缩减积分）。element -> PropertyRef -> SolidProperty -> IntegrationPoints。
bool hexa8_is_full_integration(const entt::registry& registry, entt::entity element_entity) {
    if (!registry.all_of<Component::PropertyRef>(element_entity))
        return false;
    const entt::entity property_entity = registry.get<Component::PropertyRef>(element_entity).property_entity;
    if (property_entity == entt::null || !registry.valid(property_entity))
        return false;
    if (!registry.all_of<Component::SolidProperty, Component::IntegrationPoints>(property_entity))
        return false;
    return registry.get<Component::IntegrationPoints>(property_entity).value > 1;
}

// NovaFEA dof string -> Abaqus dof integer
int dof_string_to_int(const std::string& dof) {
    if (dof == "x")  return 1;
    if (dof == "y")  return 2;
    if (dof == "z")  return 3;
    if (dof == "rx") return 4;
    if (dof == "ry") return 5;
    if (dof == "rz") return 6;
    // Fallback: try numeric
    try {
        return std::stoi(dof);
    } catch (...) {
        return 1;
    }
}

// Helper: write a node ID with Abaqus-style right-justified width-10 fields
// (abaqus accepts plain comma-separated too, but fixed-width matches T01.inp)
void write_node_line(std::ostream& os, int id, double x, double y, double z) {
    os << std::right << std::setw(10) << id << ","
       << std::setw(13) << std::setprecision(6) << std::showpoint << x << ","
       << std::setw(13) << y << ","
       << std::setw(13) << z << "\n";
}

void write_int_field(std::ostream& os, int val, bool first = false) {
    if (!first) os << ",";
    os << std::right << std::setw(10) << val;
}

// Collect node IDs from a node set entity (sorted for stable output)
std::vector<int> collect_node_ids(const entt::registry& reg, entt::entity set_e) {
    std::vector<int> ids;
    if (reg.all_of<Component::NodeSetMembers>(set_e)) {
        const auto& members = reg.get<Component::NodeSetMembers>(set_e);
        for (auto node : members.members) {
            if (reg.all_of<Component::NodeUid>(node)) {
                ids.push_back(reg.get<Component::NodeUid>(node).value);
            }
        }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::vector<int> collect_element_ids(const entt::registry& reg, entt::entity set_e) {
    std::vector<int> ids;
    if (reg.all_of<Component::ElementSetMembers>(set_e)) {
        const auto& members = reg.get<Component::ElementSetMembers>(set_e);
        for (auto elem : members.members) {
            if (reg.all_of<Component::ElementUid>(elem)) {
                ids.push_back(reg.get<Component::ElementUid>(elem).value);
            }
        }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

// Find material name for a property via MaterialBinding linkage
std::string find_material_name(const entt::registry& reg, entt::entity prop_e) {
    auto view = reg.view<const Component::MaterialBinding>();
    for (auto e : view) {
        const auto& binding = reg.get<const Component::MaterialBinding>(e);
        if (binding.section == prop_e && reg.valid(binding.material)) {
            // Abaqus material is identified by NAME, not ID.
            // We synthesize "Material-<mid>" to keep it deterministic.
            if (reg.all_of<Component::MaterialID>(binding.material)) {
                int mid = reg.get<Component::MaterialID>(binding.material).value;
                return "Material-" + std::to_string(mid);
            }
        }
    }
    return "Material-1";
}

// Find material entity by name "Material-<mid>"
entt::entity find_material_by_name(const entt::registry& reg, const std::string& name) {
    // Parse "Material-<mid>"
    const std::string prefix = "Material-";
    if (name.rfind(prefix, 0) != 0) return entt::null;
    int mid;
    try {
        mid = std::stoi(name.substr(prefix.size()));
    } catch (...) {
        return entt::null;
    }
    auto view = reg.view<const Component::MaterialID>();
    for (auto e : view) {
        if (reg.get<Component::MaterialID>(e).value == mid) return e;
    }
    return entt::null;
}

// Find node set entity by name
entt::entity find_nodeset_by_name(const entt::registry& reg, const std::string& name) {
    auto view = reg.view<const Component::SetName>();
    for (auto e : view) {
        if (reg.get<Component::SetName>(e).value == name) return e;
    }
    return entt::null;
}

// Find amplitude (curve) entity by name
entt::entity find_curve_by_name(const entt::registry& reg, const std::string& name) {
    // Curve names are stored in CurveID? No — we store curve entities and reference them.
    // For export we need a name. Abaqus AMPLITUDE uses NAME; we synthesize "Amp-<cid>".
    const std::string prefix = "Amp-";
    if (name.rfind(prefix, 0) != 0) return entt::null;
    int cid;
    try {
        cid = std::stoi(name.substr(prefix.size()));
    } catch (...) {
        return entt::null;
    }
    auto view = reg.view<const Component::CurveID>();
    for (auto e : view) {
        if (reg.get<Component::CurveID>(e).value == cid) return e;
    }
    return entt::null;
}

/// 以可无损往返的精度写出一个控制参数 (解析器用 std::stod 读回)。
void write_control_value(std::ofstream& out, double value) {
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << std::noshowpoint << value;
}

/**
 * @brief 写出静力步的分析控制, 并诊断无法在 .inp 中表示的设置
 * @details 导入/导出必须保留已承诺支持的求解语义 (docs/design.md P1)。
 *          这里写出的形式与 AbaqusParser 读回的形式一一对应:
 *            - 平衡迭代收敛判据 -> *CONTROLS, PARAMETERS=FIELD 数据行
 *              第 1..8 项 (R_n, C_n, q_0, q_u, R_p, eps, C_eps, R_l), 其中
 *              第 5 项 R_p 本解析器不消费, 写空位;
 *            - 外推步长比 D_E -> *CONTROLS, PARAMETERS=TIME INCREMENTATION
 *              第三行第 6 项。
 *          无法表示的设置写诊断而不是静默丢弃:
 *            - zero_flux_residual 在 FIELD 数据行没有对应项;
 *            - 未声明收敛判据的模型依赖求解器原有紧容差判据, 而 *STATIC
 *              导入时总会声明 Abaqus 判据, 往返后会改变判据。
 */
void write_static_analysis_controls(const entt::registry& registry,
                                    entt::entity analysis, std::ofstream& out,
                                    entt::registry& diagnostics_registry,
                                    const std::string& filepath) {
    const std::string where = "AbaqusExporter (" + filepath + ")";
    const Component::ConvergenceControl defaults{};

    if (registry.all_of<Component::ConvergenceControl>(analysis)) {
        const auto& cc = registry.get<Component::ConvergenceControl>(analysis);
        out << "*CONTROLS, PARAMETERS=FIELD\n";
        write_control_value(out, cc.residual_ratio);
        out << ",";
        write_control_value(out, cc.correction_ratio);
        out << ",";
        write_control_value(out, cc.initial_avg_flux);
        out << ",";
        write_control_value(out, cc.user_avg_flux);
        out << ",,";  // 第 5 项 R_p: 本解析器不消费
        write_control_value(out, cc.flux_epsilon);
        out << ",";
        write_control_value(out, cc.zero_flux_correction);
        out << ",";
        write_control_value(out, cc.linear_residual_ratio);
        out << "\n";

        if (cc.zero_flux_residual != defaults.zero_flux_residual) {
            const std::string message =
                "zero_flux_residual has no *CONTROLS, PARAMETERS=FIELD item; "
                "re-importing this deck restores the default " +
                std::to_string(defaults.zero_flux_residual) +
                " and changes the zero-flux convergence criterion";
            spdlog::error("{}: {}", where, message);
            model::diagnostics(diagnostics_registry)
                .add(model::Severity::Error, where, "analysis control", message);
        }
    } else {
        const std::string message =
            "the model declares no convergence criteria (the solver keeps its "
            "built-in tight tolerances), but importing a *STATIC step always "
            "declares the Abaqus criteria; re-importing this deck changes the "
            "convergence criteria";
        spdlog::error("{}: {}", where, message);
        model::diagnostics(diagnostics_registry)
            .add(model::Severity::Error, where, "analysis control", message);
    }

    if (registry.all_of<Component::ExtrapolationControl>(analysis)) {
        const auto& ec = registry.get<Component::ExtrapolationControl>(analysis);
        out << "*CONTROLS, PARAMETERS=TIME INCREMENTATION\n";
        out << ",,,,,\n";  // 第一行: 本解析器不消费
        out << ",,,\n";    // 第二行: 本解析器不消费
        out << ",,,,,";    // 第三行第 6 项: D_E
        write_control_value(out, ec.min_increment_ratio);
        out << "\n";
    }
}

} // anonymous namespace

// ============================================================================
// AbaqusExporter::save - public entry point
// ============================================================================

bool AbaqusExporter::save(const std::string& filepath, DataContext& data_context) {
    const auto& registry = data_context.registry;
    std::ofstream out(filepath);
    if (!out.is_open()) {
        spdlog::error("AbaqusExporter could not open file: {}", filepath);
        return false;
    }

    spdlog::info("AbaqusExporter started for file: {}", filepath);

    // Header
    out << "**\n";
    out << "** ABAQUS Input Deck - Exported by NovaFEA AbaqusExporter\n";
    out << "**\n";
    out << "*HEADING\n";
    out << "NovaFEA exported model\n";
    out << "**\n";

    // -----------------------------------------------------------------------
    // *NODE
    // -----------------------------------------------------------------------
    out << "*NODE\n";
    {
        auto view = registry.view<const Component::NodeUid, const Component::Position>();
        // Sort by node ID for deterministic output
        std::vector<std::pair<int, std::tuple<double, double, double>>> nodes;
        for (auto e : view) {
            int id = view.get<const Component::NodeUid>(e).value;
            const auto& pos = view.get<const Component::Position>(e);
            nodes.emplace_back(id, std::make_tuple(pos.x, pos.y, pos.z));
        }
        std::sort(nodes.begin(), nodes.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [id, coords] : nodes) {
            write_node_line(out, id, std::get<0>(coords), std::get<1>(coords), std::get<2>(coords));
        }
    }

    // -----------------------------------------------------------------------
    // *ELEMENT
    // -----------------------------------------------------------------------
    {
        // Group elements by exported type string. The formulation identity
        // (Component::ElementFormulation) is the authority: it round-trips
        // C3D8R vs C3D8 vs C3D8I and preserves names that have no kernel
        // (C3D8H, ...) instead of degrading them to a neighbouring formula. Registries built
        // without the identity (legacy helpers) fall back to the historical
        // integration-point interpretation.
        std::map<std::pair<int, std::string>, std::vector<entt::entity>> by_type;
        auto view = registry.view<const Component::ElementUid, const Component::ElementType>();
        for (auto e : view) {
            const int tid = view.get<const Component::ElementType>(e).type_id;
            std::string type_str;
            if (registry.all_of<Component::ElementFormulation>(e)) {
                const std::string& name =
                    registry.get<Component::ElementFormulation>(e).name;
                const formulation::Definition* definition = formulation::find(name);
                type_str = definition != nullptr ? definition->abaqus_type : name;
            } else {
                const bool full = (tid == 308) && hexa8_is_full_integration(registry, e);
                type_str = (tid == 308 && full) ? "C3D8" : id_to_abaqus_type(tid);
            }
            by_type[{tid, type_str}].push_back(e);
        }

        for (const auto& [key, entities] : by_type) {
            const std::string& type_str = key.second;
            out << "*ELEMENT, TYPE=" << type_str << "\n";

            // Sort by element ID
            std::vector<std::pair<int, entt::entity>> elems;
            for (auto e : entities) {
                int eid = registry.get<Component::ElementUid>(e).value;
                elems.emplace_back(eid, e);
            }
            std::sort(elems.begin(), elems.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            for (const auto& [eid, e] : elems) {
                write_int_field(out, eid, true);
                if (registry.all_of<Component::Connectivity>(e)) {
                    const auto& conn = registry.get<Component::Connectivity>(e);
                    for (auto node : conn.nodes) {
                        if (registry.all_of<Component::NodeUid>(node)) {
                            write_int_field(out, registry.get<Component::NodeUid>(node).value);
                        }
                    }
                }
                out << "\n";
            }
        }
    }

    // -----------------------------------------------------------------------
    // *ELSET / *SOLID SECTION (for each property/part)
    // -----------------------------------------------------------------------
    {
        // Build property -> element_set mapping from Part + MaterialBinding
        auto part_view = registry.view<const Component::Part, const Component::MaterialBinding>();
        for (auto e : part_view) {
            const auto& part = registry.get<const Component::Part>(e);
            const auto& binding = registry.get<const Component::MaterialBinding>(e);
            if (!registry.valid(binding.section) || !registry.valid(part.element_set)) continue;

            // Generate a unique elset name for this section
            std::string elset_name = "ELSET_PROP_";
            if (registry.all_of<Component::PropertyID>(binding.section)) {
                elset_name += std::to_string(registry.get<Component::PropertyID>(binding.section).value);
            } else {
                elset_name += "1";
            }

            // Emit *ELSET
            out << "*ELSET, ELSET=" << elset_name << "\n";
            auto elem_ids = collect_element_ids(registry, part.element_set);
            // Abaqus limits 16 integers per continuation line; use simple one-per-line for safety
            for (size_t i = 0; i < elem_ids.size(); ++i) {
                out << std::right << std::setw(10) << elem_ids[i];
                if (i + 1 < elem_ids.size()) out << ",";
                out << "\n";
            }

            // Emit *SECTION CONTROLS (if the property has HourglassScaleFactors,
            // indicating it was parsed from an Abaqus input with CONTROLS)
            std::string controls_name;
            if (registry.all_of<Component::HourglassScaleFactors>(binding.section)) {
                int pid = 1;
                if (registry.all_of<Component::PropertyID>(binding.section)) {
                    pid = registry.get<Component::PropertyID>(binding.section).value;
                }
                controls_name = "EC-" + std::to_string(pid);

                out << "*SECTION CONTROLS, NAME=" << controls_name;

                // Hourglass control
                if (registry.all_of<Component::HourglassControl>(binding.section)) {
                    std::string hg = registry.get<Component::HourglassControl>(binding.section).value;
                    if (!hg.empty()) {
                        // Uppercase for Abaqus convention (parser lowercases it)
                        for (auto& c : hg) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                        out << ", HOURGLASS=" << hg;
                    }
                }

                // Distortion control
                bool distortion = registry.all_of<Component::DistortionControl>(binding.section);
                out << ", DISTORTION CONTROL=" << (distortion ? "YES" : "NO");

                // Element deletion
                bool elem_del = false;
                if (registry.all_of<Component::ElementDeletion>(binding.section)) {
                    elem_del = registry.get<Component::ElementDeletion>(binding.section).value;
                }
                out << ", ELEMENT DELETION=" << (elem_del ? "YES" : "NO");

                // Element conversion
                bool elem_conv = false;
                if (registry.all_of<Component::ElementConversion>(binding.section)) {
                    elem_conv = registry.get<Component::ElementConversion>(binding.section).value;
                }
                out << ", ELEMENT CONVERSION=" << (elem_conv ? "YES" : "NO");

                out << "\n";

                // Data line: display scale, rot scale, zero-display scale,
                //            linear viscosity scale, quadratic viscosity scale
                const auto& hsf = registry.get<Component::HourglassScaleFactors>(binding.section);
                out << std::setprecision(6) << std::showpoint << hsf.display_scale << ","
                    << std::setprecision(6) << std::showpoint << hsf.rot_scale << ","
                    << std::setprecision(6) << std::showpoint << hsf.zero_display_scale << ","
                    << std::setprecision(6) << std::showpoint << hsf.linear_visc_scale << ","
                    << std::setprecision(6) << std::showpoint << hsf.quad_visc_scale << "\n";
            }

            // Emit *SOLID SECTION
            std::string mat_name = find_material_name(registry, binding.section);
            out << "*SOLID SECTION, ELSET=" << elset_name;
            if (!controls_name.empty()) {
                out << ", CONTROLS=" << controls_name;
            }
            out << ", MATERIAL=" << mat_name << "\n";
            out << ",\n"; // data line (empty for solid)
        }
    }

    // -----------------------------------------------------------------------
    // *NSET and *ELSET (user-defined sets, excluding section-related ones)
    // -----------------------------------------------------------------------
    {
        // Node sets
        auto ns_view = registry.view<const Component::SetName, const Component::NodeSetMembers>();
        for (auto e : ns_view) {
            const auto& name = registry.get<Component::SetName>(e).value;
            // Skip the internally-generated set if any; export all user sets
            out << "*NSET, NSET=" << name << "\n";
            auto ids = collect_node_ids(registry, e);
            for (size_t i = 0; i < ids.size(); ++i) {
                out << std::right << std::setw(10) << ids[i];
                if (i + 1 < ids.size()) out << ",";
                out << "\n";
            }
        }
    }

    // -----------------------------------------------------------------------
    // Explicit kinematic_formulation preference (JSONC only): Abaqus input
    // cannot express it, so record a model diagnostic instead of dropping it.
    // -----------------------------------------------------------------------
    {
        const std::string where = "AbaqusExporter (" + filepath + ")";
        auto kin_view = registry.view<Component::SolidKinematicFormulation>();
        for (auto e : kin_view) {
            const auto& kin = registry.get<Component::SolidKinematicFormulation>(e);
            std::string label = "property";
            if (registry.all_of<Component::PropertyID>(e)) {
                label += " " + std::to_string(registry.get<Component::PropertyID>(e).value);
            }
            const std::string message =
                label + " declares kinematic_formulation '" + kin.value +
                "', which cannot be expressed in Abaqus input; re-importing "
                "this deck loses the explicit preference";
            spdlog::error("{}: {}", where, message);
            model::diagnostics(data_context.registry)
                .add(model::Severity::Error, where, "kinematic formulation", message);
        }
    }

    // -----------------------------------------------------------------------
    // *MATERIAL
    // -----------------------------------------------------------------------
    {
        auto mat_view = registry.view<const Component::MaterialID>();
        for (auto e : mat_view) {
            int mid = registry.get<Component::MaterialID>(e).value;
            std::string mat_name = "Material-" + std::to_string(mid);
            out << "*MATERIAL, NAME=" << mat_name << "\n";

            if (registry.all_of<Component::HyperfoamParams>(e)) {
                const auto& p = registry.get<Component::HyperfoamParams>(e);
                out << "*DENSITY\n";
                out << std::setprecision(16) << p.rho << ",0.0\n";
                const size_t n = p.terms.size();
                out << "*HYPERFOAM";
                if (n != 1) out << ", N=" << n;
                out << "\n";
                for (size_t i = 0; i < n; ++i) {
                    out << std::setprecision(16) << p.terms[i].mu << ","
                        << std::setprecision(16) << p.terms[i].alpha << ",";
                }
                for (size_t i = 0; i < n; ++i) {
                    out << std::setprecision(16) << p.terms[i].nu;
                    if (i + 1 < n) out << ",";
                }
                out << "\n";
            } else if (registry.all_of<Component::ReducedPolynomialParams>(e)) {
                const auto& p = registry.get<Component::ReducedPolynomialParams>(e);
                out << "*DENSITY\n";
                out << std::setprecision(16) << p.rho << ",0.0\n";
                const int order = static_cast<int>(p.c_i0.size());
                out << "*HYPERELASTIC, REDUCED POLYNOMIAL";
                if (order > 1) {
                    out << ", N=" << order;
                }
                out << "\n";
                // Single data line: all C_i0 first, then all D_i
                for (size_t i = 0; i < p.c_i0.size(); ++i) {
                    out << std::setprecision(16) << p.c_i0[i] << ",";
                }
                for (size_t i = 0; i < p.d_i.size(); ++i) {
                    out << std::setprecision(16) << p.d_i[i];
                    if (i + 1 < p.d_i.size()) out << ",";
                }
                out << ",\n";
            } else if (registry.all_of<Component::LinearElasticParams>(e)) {
                const auto& p = registry.get<Component::LinearElasticParams>(e);
                out << "*DENSITY\n";
                out << std::setprecision(6) << std::showpoint << p.rho << ",0.0\n";
                out << "*ELASTIC, TYPE=ISOTROPIC\n";
                out << std::setprecision(6) << std::showpoint << p.E << ","
                    << std::setprecision(6) << std::showpoint << p.nu << ",0.0\n";
            }
        }
    }

    // -----------------------------------------------------------------------
    // *AMPLITUDE
    // -----------------------------------------------------------------------
    {
        auto curve_view = registry.view<const Component::CurveID, const Component::Curve>();
        for (auto e : curve_view) {
            int cid = registry.get<Component::CurveID>(e).value;
            std::string amp_name = "Amp-" + std::to_string(cid);
            const auto& c = registry.get<Component::Curve>(e);
            if (c.type == "periodic") {
                // Abaqus periodic layout: line 1 = N, omega, t0, A0;
                // following lines = A1, B1, A2, B2, ...
                out << "*AMPLITUDE, NAME=" << amp_name << ", DEFINITION=PERIODIC\n";
                out << std::setprecision(16)
                    << c.x[0] << "," << c.x[1] << "," << c.x[2] << "," << c.x[3] << "\n";
                for (size_t i = 4; i < c.x.size(); i += 2) {
                    out << c.x[i] << "," << c.x[i + 1];
                    if (i + 2 < c.x.size()) out << ",";
                    out << "\n";
                }
                continue;
            }
            out << "*AMPLITUDE, NAME=" << amp_name << "\n";
            for (size_t i = 0; i < c.x.size(); ++i) {
                out << std::setprecision(6) << std::showpoint << c.x[i] << ","
                    << std::setprecision(6) << std::showpoint << c.y[i];
                if (i + 1 < c.x.size()) out << ",";
                out << "\n";
            }
        }
    }

    // -----------------------------------------------------------------------
    // *STEP
    // -----------------------------------------------------------------------
    {
        if (data_context.analysis_entity != entt::null &&
            registry.valid(data_context.analysis_entity)) {

            auto a = data_context.analysis_entity;

            bool nlgeom = false;
            if (registry.all_of<Component::Nlgeom>(a)) {
                nlgeom = registry.get<Component::Nlgeom>(a).value;
            }

            // Analysis type
            std::string step_type = "DynamicExplicit";
            if (registry.all_of<Component::AnalysisType>(a)) {
                step_type = registry.get<Component::AnalysisType>(a).value;
            }
            // 解析器写入 "static" (小写); 大小写都接受, 否则静力步会被写成
            // *DYNAMIC, 往返后变成显式分析。
            const bool is_static = (step_type == "static" || step_type == "Static");

            out << "*STEP, NLGEOM=" << (nlgeom ? "YES" : "NO");
            if (is_static) {
                // 增量初值外推必须显式写出: 组件缺省时 prepare 采用"不外推",
                // 而 *STEP 缺省 EXTRAPOLATION 时解析器采用线性外推, 两者不同。
                const bool extrapolate =
                    registry.all_of<Component::ExtrapolationControl>(a) &&
                    registry.get<Component::ExtrapolationControl>(a).enabled;
                out << ", EXTRAPOLATION=" << (extrapolate ? "LINEAR" : "NO");
            }
            // *STEP, UNSYMM 只在显式 NO/YES 时写出; Auto 缺省不写, 保持往返一致。
            if (registry.all_of<Component::UnsymmControl>(a)) {
                const auto mode = registry.get<Component::UnsymmControl>(a).mode;
                if (mode == Component::UnsymmMode::Unsymmetric) {
                    out << ", UNSYMM=YES";
                } else if (mode == Component::UnsymmMode::Symmetric) {
                    out << ", UNSYMM=NO";
                }
            }
            out << "\n";

            if (is_static) {
                out << "*STATIC";
                if (registry.all_of<Component::DirectIncrement>(a) &&
                    registry.get<Component::DirectIncrement>(a).value) {
                    out << ", DIRECT";
                }
                out << "\n";
            } else if (step_type == "DynamicExplicit" || step_type == "DynamicImplicit") {
                out << "*DYNAMIC, EXPLICIT, DIRECT USER CONTROL\n";
            } else {
                out << "*DYNAMIC, EXPLICIT\n";
            }

            double dt = 0.001, end_time = 1.0;
            if (registry.all_of<Component::FixedTimeStep>(a)) {
                dt = registry.get<Component::FixedTimeStep>(a).value;
            }
            if (registry.all_of<Component::EndTime>(a)) {
                end_time = registry.get<Component::EndTime>(a).value;
            }
            out << std::setprecision(6) << std::showpoint << dt << ","
                << std::setprecision(6) << std::showpoint << end_time;
            if (is_static) {
                // *STATIC 数据行第 3、4 项: 最小/最大增量。缺省时保留空位,
                // 使解析器按位置读回同一组上下限。
                const bool has_min = registry.all_of<Component::MinTimeStep>(a);
                const bool has_max = registry.all_of<Component::MaxTimeStep>(a);
                if (has_min || has_max) {
                    out << ",";
                    if (has_min) {
                        out << std::setprecision(6) << std::showpoint
                            << registry.get<Component::MinTimeStep>(a).value;
                    }
                    if (has_max) {
                        out << "," << std::setprecision(6) << std::showpoint
                            << registry.get<Component::MaxTimeStep>(a).value;
                    }
                }
            }
            out << "\n";

            if (is_static) {
                write_static_analysis_controls(registry, a, out,
                                               data_context.registry, filepath);
            }

            // *BOUNDARY
            {
                // Gather boundary entities, find which node set they apply to
                auto b_view = registry.view<const Component::BoundarySPC>();
                // Build reverse map: node -> boundary entities
                // But BoundarySPC is the definition; we need to know which nodeset it applies to.
                // In AbaqusParser, we attached AppliedBoundaryRef to nodes.
                // To invert: for each BoundarySPC entity, find the nodeset that references it.
                // Simpler: iterate nodes, find AppliedBoundaryRef, collect unique boundary entities
                // and the node IDs they apply to. Then group by boundary entity.
                std::map<entt::entity, std::vector<int>> b_to_nodes;
                auto node_view = registry.view<const Component::NodeUid, const Component::AppliedBoundaryRef>();
                for (auto n : node_view) {
                    int nid = node_view.get<const Component::NodeUid>(n).value;
                    const auto& ref = node_view.get<const Component::AppliedBoundaryRef>(n);
                    for (auto b : ref.boundary_entities) {
                        b_to_nodes[b].push_back(nid);
                    }
                }

                // For each unique boundary definition, emit a *BOUNDARY block
                // However, Abaqus *BOUNDARY references a node set, not individual nodes.
                // Strategy: create an internal node set per boundary entity.
                int bset_counter = 0;
                for (const auto& [b_ent, nids] : b_to_nodes) {
                    if (!registry.all_of<Component::BoundarySPC>(b_ent)) continue;
                    const auto& spc = registry.get<Component::BoundarySPC>(b_ent);
                    int dof = dof_string_to_int(spc.dof);

                    std::string bset_name = "BCSET_" + std::to_string(++bset_counter);
                    out << "*NSET, NSET=" << bset_name << "\n";
                    for (size_t i = 0; i < nids.size(); ++i) {
                        out << std::right << std::setw(10) << nids[i];
                        if (i + 1 < nids.size()) out << ",";
                        out << "\n";
                    }

                    out << "*BOUNDARY";
                    if (spc.curve_entity != entt::null &&
                        registry.all_of<Component::CurveID>(spc.curve_entity)) {
                        int cid = registry.get<Component::CurveID>(spc.curve_entity).value;
                        out << ", AMPLITUDE=Amp-" << cid;
                    }
                    out << "\n";
                    out << bset_name << "," << dof << ", ,"
                        << std::setprecision(6) << std::showpoint << spc.value << "\n";
                }
            }

            // *CLOAD
            {
                std::map<entt::entity, std::vector<int>> l_to_nodes;
                auto node_view = registry.view<const Component::NodeUid, const Component::AppliedLoadRef>();
                for (auto n : node_view) {
                    int nid = node_view.get<const Component::NodeUid>(n).value;
                    const auto& ref = node_view.get<const Component::AppliedLoadRef>(n);
                    for (auto l : ref.load_entities) {
                        l_to_nodes[l].push_back(nid);
                    }
                }

                int lset_counter = 0;
                for (const auto& [l_ent, nids] : l_to_nodes) {
                    if (!registry.all_of<Component::NodalLoad>(l_ent)) continue;
                    const auto& load = registry.get<Component::NodalLoad>(l_ent);
                    int dof = dof_string_to_int(load.dof);

                    std::string lset_name = "LDSET_" + std::to_string(++lset_counter);
                    out << "*NSET, NSET=" << lset_name << "\n";
                    for (size_t i = 0; i < nids.size(); ++i) {
                        out << std::right << std::setw(10) << nids[i];
                        if (i + 1 < nids.size()) out << ",";
                        out << "\n";
                    }

                    out << "*CLOAD";
                    if (load.curve_entity != entt::null &&
                        registry.all_of<Component::CurveID>(load.curve_entity)) {
                        int cid = registry.get<Component::CurveID>(load.curve_entity).value;
                        out << ", AMPLITUDE=Amp-" << std::to_string(cid);
                    }
                    out << "\n";
                    out << lset_name << "," << dof << ","
                        << std::setprecision(6) << std::showpoint << load.value << "\n";
                }
            }

            // Output controls
            // 精确输出时刻要求随模型往返: 每个请求间隔写一条 *OUTPUT, FIELD;
            // 没有该要求时保持原有的单条 FIELD 请求。
            std::vector<double> output_intervals;
            if (registry.all_of<Component::ExactOutputTimes>(a)) {
                output_intervals =
                    registry.get<Component::ExactOutputTimes>(a).intervals;
            }
            if (output_intervals.empty()) {
                out << "*OUTPUT, FIELD, VARIABLE=PRESELECT\n";
            }
            for (double interval : output_intervals) {
                out << "*OUTPUT, FIELD, VARIABLE=PRESELECT, TIME INTERVAL="
                    << std::setprecision(6) << std::showpoint << interval << "\n";
            }
            out << "*OUTPUT, HISTORY, VARIABLE=PRESELECT\n";
            out << "*END STEP\n";
        }
    }

    out.close();
    spdlog::info("AbaqusExporter finished: {}", filepath);
    return true;
}
