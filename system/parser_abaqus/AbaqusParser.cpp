// AbaqusParser.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "parser_abaqus/AbaqusParser.h"
#include "components/mesh_components.h"
#include "components/material_components.h"
#include "components/property_components.h"
#include "components/load_components.h"
#include "components/analysis_component.h"
#include "components/simdroid_components.h"
#include "components/contact_components.h"
#include "ModelDiagnostics.h"
#include "element/FormulationRegistry.h"
#include <spdlog/spdlog.h>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

// ============================================================================
// Anonymous namespace - internal helpers
// ============================================================================
namespace {

// ---------------------------------------------------------------------------
// String utilities
// ---------------------------------------------------------------------------

inline void trim(std::string& s) {
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](unsigned char ch) {
        return !std::isspace(ch);
    }));
    s.erase(std::find_if(s.rbegin(), s.rend(), [](unsigned char ch) {
        return !std::isspace(ch);
    }).base(), s.end());
}

inline std::string trim_copy(std::string s) {
    trim(s);
    return s;
}

inline std::string to_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return std::toupper(c);
    });
    return s;
}

/// Split a line by comma, no trimming (caller trims as needed).
inline std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> result;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
        result.push_back(item);
    }
    return result;
}

/// Convert Abaqus DOF integer (1/2/3) to NovaFEA dof string ("x"/"y"/"z").
inline std::string dof_int_to_string(int dof) {
    switch (dof) {
        case 1:  return "x";
        case 2:  return "y";
        case 3:  return "z";
        case 4:  return "rx";
        case 5:  return "ry";
        case 6:  return "rz";
        default: return std::to_string(dof);
    }
}

// ---------------------------------------------------------------------------
// Abaqus element type string -> NovaFEA numeric type ID + formulation identity
// ---------------------------------------------------------------------------

struct AbaqusElementType {
    int type_id = 0;          // topology id; 0 = not a known topology
    std::string name;         // upper-case exact *ELEMENT,TYPE string
    bool known = false;       // topology recognised
    bool supported = false;   // formulation registry has a kernel for it
};

AbaqusElementType abaqus_element_type(const std::string& type) {
    AbaqusElementType result;
    result.name = to_upper(trim_copy(type));

    // Solid
    if (result.name == "C3D8R" || result.name == "C3D8" || result.name == "C3D8I" || result.name == "C3D8H")  result.type_id = 308;
    else if (result.name == "C3D4")                                             result.type_id = 304;
    else if (result.name == "C3D10" || result.name == "C3D10M" || result.name == "C3D10H" || result.name == "C3D10I") result.type_id = 310;
    else if (result.name == "C3D20" || result.name == "C3D20R" || result.name == "C3D20H")  result.type_id = 320;
    else if (result.name == "C3D6" || result.name == "C3D6R")                   result.type_id = 306;
    // Shell
    else if (result.name == "S4R" || result.name == "S4" || result.name == "S4R5" || result.name == "QUAD4")  result.type_id = 204;
    else if (result.name == "S8R" || result.name == "S8R5" || result.name == "S8")  result.type_id = 208;
    else if (result.name == "S3" || result.name == "S3R" || result.name == "STRI3") result.type_id = 203;
    // Beam / Truss
    else if (result.name == "T3D2" || result.name == "T3D2H")                   result.type_id = 102;
    else if (result.name == "B31" || result.name == "B31H" || result.name == "T3D3") result.type_id = 103;
    else if (result.name == "B32" || result.name == "B32H")                     result.type_id = 103;

    result.known = result.type_id != 0;
    result.supported = formulation::find_by_abaqus_type(result.name) != nullptr;
    return result;
}

// ---------------------------------------------------------------------------
// AbaqusBlock: a keyword line + its data lines
// ---------------------------------------------------------------------------

struct AbaqusBlock {
    std::string keyword;                                   // upper-case, e.g. "ELEMENT"
    std::map<std::string, std::string> params;             // upper-case key -> value
    std::vector<std::string> data_lines;                   // raw data lines (untrimmed)
    int line = 0;                                          // source line (1-based) of the keyword
};

/// Parse a keyword line like "*ELEMENT,TYPE=C3D8R" into an AbaqusBlock.
AbaqusBlock parse_keyword_line(const std::string& line) {
    AbaqusBlock block;
    std::string content = line.substr(1); // strip leading '*'
    auto parts = split_csv(content);

    if (!parts.empty()) {
        block.keyword = to_upper(trim_copy(parts[0]));
    }
    for (size_t i = 1; i < parts.size(); ++i) {
        std::string p = trim_copy(parts[i]);
        if (p.empty()) continue;
        auto eq = p.find('=');
        if (eq != std::string::npos) {
            std::string key = to_upper(trim_copy(p.substr(0, eq)));
            std::string val = trim_copy(p.substr(eq + 1));
            block.params[key] = val;
        } else {
            block.params[to_upper(p)] = ""; // flag-style parameter, e.g. GENERATE
        }
    }
    return block;
}

/// Read the entire file into a list of AbaqusBlock.
std::vector<AbaqusBlock> read_blocks(std::ifstream& file) {
    std::vector<AbaqusBlock> blocks;
    std::string line;
    int line_number = 0;

    while (std::getline(file, line)) {
        ++line_number;
        // Strip carriage return (Windows line endings)
        if (!line.empty() && line.back() == '\r') line.pop_back();

        // Abaqus comment: lines starting with '**'
        if (line.size() >= 2 && line[0] == '*' && line[1] == '*') continue;

        std::string trimmed = trim_copy(line);
        if (trimmed.empty()) continue;

        if (trimmed[0] == '*') {
            blocks.push_back(parse_keyword_line(trimmed));
            blocks.back().line = line_number;
        } else {
            // Data line belongs to the most recent keyword block
            if (!blocks.empty()) {
                blocks.back().data_lines.push_back(trimmed);
            }
        }
    }
    return blocks;
}

/// Keywords that are sub-options of *MATERIAL (consumed as part of material block).
bool is_material_option(const std::string& kw) {
    static const std::set<std::string> opts = {
        "DENSITY", "ELASTIC", "PLASTIC", "HYPERELASTIC", "HYPERFOAM", "VISCOELASTIC",
        "DAMPING", "EXPANSION", "CONDUCTIVITY", "SPECIFIC HEAT",
        "RATE DEPENDENT", "CREEP", "USER MATERIAL",
        "DAMAGE INITIATION", "DAMAGE EVOLUTION", "FAIL STRESS",
        "SHEAR FAILURE", "TENSILE FAILURE"
    };
    return opts.count(kw) > 0;
}

// ---------------------------------------------------------------------------
// Parsed *SECTION CONTROLS data (keyed by NAME)
// ---------------------------------------------------------------------------

struct SectionControlData {
    std::string hourglass;            // "enhanced", "relax_stiffness", etc.
    bool distortion_control = false;
    bool element_deletion = false;
    bool element_conversion = false;
    double display_scale = 1.0;       // data line field 1
    double rot_scale = 1.0;           // data line field 2
    double zero_display_scale = 1.0;  // data line field 3
    double linear_visc_scale = 1.0;   // data line field 4
    double quad_visc_scale = 1.0;     // data line field 5
};

/// Normalise hourglass string: lowercase, spaces → underscores
inline std::string normalize_hourglass(std::string s) {
    for (auto& c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) c = '_';
        else c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

// ---------------------------------------------------------------------------
// Parse-context bundle
// ---------------------------------------------------------------------------

/// One *SURFACE data line: the first field is either an ELSET name or a bare
/// element label, plus the Abaqus face id. A single surface may mix both forms
/// and may name several ELSETs, so each line keeps its own reference.
struct SurfaceFaceRef {
    bool by_element = false;
    std::string elset_name;    // valid when !by_element
    int element_label = 0;     // valid when by_element
    int face_id = 0;
};

struct ParseCtx {
    entt::registry& registry;
    std::unordered_map<int, entt::entity> node_id_map;
    std::unordered_map<int, entt::entity> element_id_map;
    std::unordered_map<std::string, entt::entity> nodeset_name_map;
    std::unordered_map<std::string, entt::entity> elset_name_map;
    std::unordered_map<std::string, entt::entity> material_name_map;
    std::unordered_map<std::string, entt::entity> curve_name_map;
    // *Surface definitions: NAME -> data lines (ELSET name or element label,
    // Abaqus face id 1..6). Kept parse-context-only; consumed by *TIE and
    // *DSLOAD.
    std::unordered_map<std::string, std::vector<SurfaceFaceRef>> surface_name_map;
    // *SURFACE, TYPE=NODE definitions: NAME -> node set names / bare node
    // labels. Consumed by *TIE (node-to-surface secondary side) only.
    std::unordered_map<std::string, std::vector<std::string>> node_surface_name_map;
    // Implicit union EleSets materialised for surfaces that name more than one
    // ELSET and/or bare element labels, keyed by surface name so repeated
    // references (several *TIE / *DSLOAD blocks) reuse one entity.
    std::unordered_map<std::string, entt::entity> surface_union_elsets;
    std::unordered_map<std::string, SectionControlData> section_controls;  // NAME -> controls
    std::unordered_map<entt::entity, std::string> element_abaqus_type;     // element entity -> Abaqus type string

    int material_id_counter  = 1;
    int property_id_counter  = 1;
    int curve_id_counter     = 1;
    int analysis_id_counter  = 1;
    int boundary_id_counter  = 1;
    int load_id_counter      = 1;
    int nodeset_id_counter   = 1;
    int eleset_id_counter    = 1;
    int contact_id_counter   = 1;
};

/// Resolve an Abaqus node reference. The first data field of BOUNDARY/CLOAD
/// style keywords is either a node-set name or a bare node label
/// (e.g. "1, 1, 1, 0.005"). A bare label additionally materialises an
/// implicit single-node set (reused across references), so the reference
/// flows through the nodeset-based export model unchanged. Returns an
/// empty vector when the reference matches neither; malformed numeric
/// labels parse to empty instead of throwing.
inline std::vector<entt::entity> resolve_nodes_by_name_or_label(
    ParseCtx& ctx, const std::string& name_or_label) {
    std::vector<entt::entity> nodes;
    if (name_or_label.empty()) return nodes;

    // Pure digits: bare node label.
    if (name_or_label.find_first_not_of("0123456789") == std::string::npos) {
        int label = 0;
        const char* begin = name_or_label.data();
        const char* end = begin + name_or_label.size();
        const auto [ptr, ec] = std::from_chars(begin, end, label);
        if (ec == std::errc() && ptr == end) {
            auto it = ctx.node_id_map.find(label);
            if (it == ctx.node_id_map.end()) return nodes;
            // Materialise (or reuse) an implicit single-node set named
            // "_label_<N>"; JsonExporter only emits loads/boundaries that
            // fully cover some node set.
            const std::string implicit_name = "_label_" + name_or_label;
            if (ctx.nodeset_name_map.find(implicit_name) == ctx.nodeset_name_map.end()) {
                auto set_e = ctx.registry.create();
                ctx.registry.emplace<Component::SetName>(set_e, implicit_name);
                ctx.registry.emplace<Component::NodeSetID>(set_e, ctx.nodeset_id_counter++);
                auto& members = ctx.registry.emplace<Component::NodeSetMembers>(set_e);
                members.members.push_back(it->second);
                ctx.nodeset_name_map[implicit_name] = set_e;
            }
            nodes.push_back(it->second);
        }
        return nodes;
    }

    // Otherwise: node-set name lookup.
    auto sit = ctx.nodeset_name_map.find(name_or_label);
    if (sit != ctx.nodeset_name_map.end()) {
        const auto& members = ctx.registry.get<Component::NodeSetMembers>(sit->second);
        nodes.assign(members.members.begin(), members.members.end());
    }
    return nodes;
}

// ---------------------------------------------------------------------------
// Block processors
// ---------------------------------------------------------------------------

void process_nodes(const AbaqusBlock& block, ParseCtx& ctx) {
    for (const auto& line : block.data_lines) {
        auto f = split_csv(line);
        if (f.size() < 4) continue;
        int id = std::stoi(trim_copy(f[0]));
        double x = std::stod(trim_copy(f[1]));
        double y = std::stod(trim_copy(f[2]));
        double z = std::stod(trim_copy(f[3]));

        auto e = ctx.registry.create();
        ctx.registry.emplace<Component::NodeUid>(e, id);
        ctx.registry.emplace<Component::OriginalID>(e, id);
        ctx.registry.emplace<Component::Position>(e, x, y, z);
        // 输入坐标快照: 准备阶段的参考几何修正 (如 Tie ADJUST) 不会改写它。
        ctx.registry.emplace<Component::InputPosition>(e, x, y, z);
        ctx.node_id_map[id] = e;
    }
}

void process_elements(const AbaqusBlock& block, ParseCtx& ctx) {
    // *ELEMENT without TYPE keeps the historical C3D8 default.
    AbaqusElementType element_type;
    element_type.name = "C3D8";
    element_type.type_id = 308;
    element_type.known = true;
    element_type.supported = true;
    bool explicit_type = false;
    auto it = block.params.find("TYPE");
    if (it != block.params.end()) {
        explicit_type = true;
        element_type = abaqus_element_type(it->second);
    }
    const int type_id = element_type.type_id;

    // An unknown *ELEMENT,TYPE string has no topology and therefore no
    // connectivity interpretation. Record it as a model error (preparation
    // refuses the analysis) instead of falling back to Hexa8.
    if (!element_type.known) {
        model::diagnostics(ctx.registry).add(
            model::Severity::Error,
            "*ELEMENT,TYPE=" + element_type.name + " (line " + std::to_string(block.line) + ")",
            "element block",
            "unknown element type; no topology is defined for it. Supported solid "
            "types: C3D8, C3D8I, C3D8R, C3D4, C3D10, C3D20.");
        return;
    }

    // Formulation identity is preserved even when no kernel exists for it
    // (e.g. C3D8H): preparation then rejects the request by name instead of
    // silently substituting C3D8 full integration.
    const int default_npts =
        Component::abaqus_solid_element_lookup(element_type.name).first;
    const std::string formulation_source =
        explicit_type
            ? "*ELEMENT,TYPE=" + element_type.name + " (line " + std::to_string(block.line) + ")"
            : std::string("*ELEMENT (default C3D8)");

    // Abaqus 数据行最多 16 项，20 节点单元（C3D20 系列）的连接表跨行时
    // 续行不重复单元号。按类型推断每单元期望节点数以支持续行；未知类型
    // 保持旧行为（每行一个单元）。
    int expected_nodes = 0;
    switch (type_id) {
        case 304: expected_nodes = 4;  break;
        case 306: expected_nodes = 6;  break;
        case 308: expected_nodes = 8;  break;
        case 310: expected_nodes = 10; break;
        case 320: expected_nodes = 20; break;
        default:  expected_nodes = 0;  break;
    }

    int pending_eid = 0;
    std::vector<entt::entity> pending_nodes;
    auto append_node = [&](int eid, const std::string& raw) {
        std::string s = trim_copy(raw);
        if (s.empty()) return;
        int nid = std::stoi(s);
        auto nit = ctx.node_id_map.find(nid);
        if (nit != ctx.node_id_map.end()) {
            pending_nodes.push_back(nit->second);
        } else {
            spdlog::warn("Element {} references undefined node {}", eid, nid);
        }
    };
    auto finalize_element = [&]() {
        if (pending_eid == 0) return;
        auto e = ctx.registry.create();
        ctx.registry.emplace<Component::ElementUid>(e, pending_eid);
        ctx.registry.emplace<Component::OriginalID>(e, pending_eid);
        ctx.registry.emplace<Component::ElementType>(e, type_id);
        ctx.element_abaqus_type[e] = element_type.name;
        Component::ElementFormulation formulation;
        formulation.name = element_type.name;
        formulation.integration_points = default_npts;
        formulation.source = formulation_source;
        formulation.derived_legacy = !explicit_type;
        ctx.registry.emplace<Component::ElementFormulation>(e, std::move(formulation));
        Component::Connectivity conn;
        conn.nodes = std::move(pending_nodes);
        ctx.registry.emplace<Component::Connectivity>(e, std::move(conn));
        ctx.element_id_map[pending_eid] = e;
        pending_eid = 0;
        pending_nodes.clear();
    };

    for (const auto& line : block.data_lines) {
        auto f = split_csv(line);
        if (f.size() < 2 && pending_eid == 0) continue;

        if (pending_eid == 0) {
            int eid = std::stoi(trim_copy(f[0]));
            if (ctx.element_id_map.count(eid)) {
                spdlog::warn("Duplicate element ID {}, skipping", eid);
                continue;
            }
            pending_eid = eid;
            pending_nodes.clear();
            for (size_t i = 1; i < f.size(); ++i) {
                append_node(eid, f[i]);
            }
        } else {
            // 续行：仅含剩余节点号，不重复单元号
            for (size_t i = 0; i < f.size(); ++i) {
                append_node(pending_eid, f[i]);
            }
        }

        if (expected_nodes > 0) {
            if (static_cast<int>(pending_nodes.size()) >= expected_nodes) {
                finalize_element();
            }
        } else {
            finalize_element();
        }
    }
    finalize_element();
}

void process_nset(const AbaqusBlock& block, ParseCtx& ctx) {
    auto nit = block.params.find("NSET");
    if (nit == block.params.end()) {
        spdlog::warn("*NSET without NSET name, skipping");
        return;
    }
    std::string name = nit->second;
    bool generate = block.params.count("GENERATE") > 0;

    entt::entity set_e;
    auto sit = ctx.nodeset_name_map.find(name);
    if (sit != ctx.nodeset_name_map.end()) {
        set_e = sit->second;
    } else {
        set_e = ctx.registry.create();
        ctx.registry.emplace<Component::SetName>(set_e, name);
        ctx.registry.emplace<Component::NodeSetID>(set_e, ctx.nodeset_id_counter++);
        ctx.registry.emplace<Component::NodeSetMembers>(set_e);
        ctx.nodeset_name_map[name] = set_e;
    }
    auto& members = ctx.registry.get<Component::NodeSetMembers>(set_e);

    if (generate) {
        for (const auto& line : block.data_lines) {
            auto f = split_csv(line);
            if (f.size() < 2) continue;
            int start = std::stoi(trim_copy(f[0]));
            int end   = std::stoi(trim_copy(f[1]));
            int step  = (f.size() > 2 && !trim_copy(f[2]).empty())
                        ? std::stoi(trim_copy(f[2])) : 1;
            for (int id = start; id <= end; id += step) {
                auto it = ctx.node_id_map.find(id);
                if (it != ctx.node_id_map.end()) {
                    members.members.push_back(it->second);
                }
            }
        }
    } else {
        for (const auto& line : block.data_lines) {
            auto f = split_csv(line);
            for (auto& field : f) {
                std::string s = trim_copy(field);
                if (s.empty()) continue;
                // Try integer (node ID)
                bool is_int = true;
                for (char c : s) {
                    if (!std::isdigit(static_cast<unsigned char>(c))) {
                        is_int = false;
                        break;
                    }
                }
                if (is_int) {
                    int id = std::stoi(s);
                    auto it = ctx.node_id_map.find(id);
                    if (it != ctx.node_id_map.end()) {
                        members.members.push_back(it->second);
                    } else {
                        spdlog::warn("NSET '{}' references undefined node {}", name, id);
                    }
                } else {
                    // Reference to another node set by name
                    auto ref = ctx.nodeset_name_map.find(s);
                    if (ref != ctx.nodeset_name_map.end()) {
                        auto& ref_members = ctx.registry.get<Component::NodeSetMembers>(ref->second);
                        members.members.insert(members.members.end(),
                                               ref_members.members.begin(),
                                               ref_members.members.end());
                    } else {
                        spdlog::warn("NSET '{}' references unknown set '{}'", name, s);
                    }
                }
            }
        }
    }

    // Set-reference semantics are a union: deduplicate members (preserving
    // order) so repeated references do not inflate the member count. The
    // load/boundary export matches sets against applied-node counts and a
    // duplicated member list would break that match.
    {
        std::set<entt::entity> seen;
        members.members.erase(
            std::remove_if(members.members.begin(), members.members.end(),
                           [&](entt::entity e) { return !seen.insert(e).second; }),
            members.members.end());
    }
}

void process_elset(const AbaqusBlock& block, ParseCtx& ctx) {
    auto nit = block.params.find("ELSET");
    if (nit == block.params.end()) {
        spdlog::warn("*ELSET without ELSET name, skipping");
        return;
    }
    std::string name = nit->second;
    bool generate = block.params.count("GENERATE") > 0;

    entt::entity set_e;
    auto sit = ctx.elset_name_map.find(name);
    if (sit != ctx.elset_name_map.end()) {
        set_e = sit->second;
    } else {
        set_e = ctx.registry.create();
        ctx.registry.emplace<Component::SetName>(set_e, name);
        ctx.registry.emplace<Component::EleSetID>(set_e, ctx.eleset_id_counter++);
        ctx.registry.emplace<Component::ElementSetMembers>(set_e);
        ctx.elset_name_map[name] = set_e;
    }
    auto& members = ctx.registry.get<Component::ElementSetMembers>(set_e);

    if (generate) {
        for (const auto& line : block.data_lines) {
            auto f = split_csv(line);
            if (f.size() < 2) continue;
            int start = std::stoi(trim_copy(f[0]));
            int end   = std::stoi(trim_copy(f[1]));
            int step  = (f.size() > 2 && !trim_copy(f[2]).empty())
                        ? std::stoi(trim_copy(f[2])) : 1;
            for (int id = start; id <= end; id += step) {
                auto it = ctx.element_id_map.find(id);
                if (it != ctx.element_id_map.end()) {
                    members.members.push_back(it->second);
                }
            }
        }
    } else {
        for (const auto& line : block.data_lines) {
            auto f = split_csv(line);
            for (auto& field : f) {
                std::string s = trim_copy(field);
                if (s.empty()) continue;
                bool is_int = true;
                for (char c : s) {
                    if (!std::isdigit(static_cast<unsigned char>(c))) {
                        is_int = false;
                        break;
                    }
                }
                if (is_int) {
                    int id = std::stoi(s);
                    auto it = ctx.element_id_map.find(id);
                    if (it != ctx.element_id_map.end()) {
                        members.members.push_back(it->second);
                    } else {
                        spdlog::warn("ELSET '{}' references undefined element {}", name, id);
                    }
                } else {
                    auto ref = ctx.elset_name_map.find(s);
                    if (ref != ctx.elset_name_map.end()) {
                        auto& ref_members = ctx.registry.get<Component::ElementSetMembers>(ref->second);
                        members.members.insert(members.members.end(),
                                               ref_members.members.begin(),
                                               ref_members.members.end());
                    } else {
                        spdlog::warn("ELSET '{}' references unknown set '{}'", name, s);
                    }
                }
            }
        }
    }
}

void process_material(const AbaqusBlock& block,
                      const std::vector<AbaqusBlock>& sub_blocks,
                      ParseCtx& ctx) {
    auto nit = block.params.find("NAME");
    if (nit == block.params.end()) {
        spdlog::warn("*MATERIAL without NAME, skipping");
        return;
    }
    std::string name = nit->second;

    auto e = ctx.registry.create();
    ctx.registry.emplace<Component::MaterialID>(e, ctx.material_id_counter++);
    ctx.registry.emplace<Component::MaterialName>(e, Component::MaterialName{name});
    ctx.registry.emplace<Component::MaterialModel>(e, "IsotropicElastic");
    ctx.material_name_map[name] = e;

    // Density does not select a constitutive law. Resolve it after all cards.
    double density = 0.0;
    for (const auto& sub : sub_blocks) {
        if (sub.keyword == "DENSITY") {
            if (!sub.data_lines.empty()) {
                auto f = split_csv(sub.data_lines[0]);
                if (!f.empty() && !trim_copy(f[0]).empty()) {
                    density = std::stod(trim_copy(f[0]));
                }
            }
        } else if (sub.keyword == "ELASTIC") {
            if (!sub.data_lines.empty()) {
                auto f = split_csv(sub.data_lines[0]);
                if (f.size() >= 2) {
                    double E  = std::stod(trim_copy(f[0]));
                    double nu = std::stod(trim_copy(f[1]));
                    auto& p = ctx.registry.get_or_emplace<Component::LinearElasticParams>(e);
                    p.E  = E;
                    p.nu = nu;
                }
            }
        } else if (sub.keyword == "HYPERELASTIC") {
            // REDUCED POLYNOMIAL N=1..3 and NEO HOOKE map to NovaFEA typeid 102.
            // Keyword line forms: *HYPERELASTIC, REDUCED POLYNOMIAL[, N=<order>]
            //                 or  *HYPERELASTIC, TYPE=REDUCED POLYNOMIAL[, N=<order>]
            //                 or  *HYPERELASTIC, NEO HOOKE (incl. TYPE=NEO HOOKE)
            // Data line (single): C10[, C20[, C30]][, D1[, D2[, D3]]]
            // (all C_i0 first, then all D_i — 2*N values, trailing commas ignored)
            // Abaqus NEO HOOKE stores C10, D1 — identical to reduced polynomial
            // N=1, so it is mapped as the N=1 alias.
            const auto type_param_it = sub.params.find("TYPE");
            const std::string type_param = (type_param_it != sub.params.end())
                ? to_upper(trim_copy(type_param_it->second)) : "";
            bool reduced = sub.params.count("REDUCED POLYNOMIAL") > 0
                || type_param == "REDUCED POLYNOMIAL";
            const bool neo_hooke = sub.params.count("NEO HOOKE") > 0
                || type_param == "NEO HOOKE";
            if (!reduced && !neo_hooke) {
                spdlog::warn("MATERIAL '{}': unsupported *HYPERELASTIC law "
                             "(only REDUCED POLYNOMIAL and NEO HOOKE are supported), skipping", name);
                continue;
            }
            int order = 1;
            auto oit = sub.params.find("N");
            if (!neo_hooke && oit != sub.params.end()) {
                try { order = std::stoi(trim_copy(oit->second)); }
                catch (const std::exception&) { order = 1; }
            }
            if (order < 1 || order > 3) {
                spdlog::warn("MATERIAL '{}': reduced polynomial order N={} out of range [1,3], skipping", name, order);
                continue;
            }
            if (sub.data_lines.empty()) {
                spdlog::warn("MATERIAL '{}': *HYPERELASTIC without data line, skipping", name);
                continue;
            }
            std::vector<double> vals;
            try {
                for (const auto& s : split_csv(sub.data_lines[0])) {
                    std::string t = trim_copy(s);
                    if (!t.empty()) vals.push_back(std::stod(t));
                }
            } catch (const std::exception&) {
                spdlog::warn("MATERIAL '{}': *HYPERELASTIC data line parse failure, skipping", name);
                continue;
            }
            if (vals.size() != static_cast<size_t>(2 * order)) {
                spdlog::warn("MATERIAL '{}': expected {} reduced-polynomial coefficients, got {}, skipping",
                             name, 2 * order, vals.size());
                continue;
            }
            auto& p = ctx.registry.get_or_emplace<Component::ReducedPolynomialParams>(e);
            p.c_i0.assign(vals.begin(), vals.begin() + order);
            p.d_i.assign(vals.begin() + order, vals.end());
            ctx.registry.get<Component::MaterialModel>(e).value = "ReducedPolynomial";
            spdlog::debug("  MATERIAL '{}': ReducedPolynomial N={}, C10={}, D1={}",
                          name, order, p.c_i0.front(), p.d_i.front());
        } else if (sub.keyword == "HYPERFOAM") {
            const std::string where = "*HYPERFOAM (line " + std::to_string(sub.line) + ")";
            const std::string subject = "material '" + name + "'";
            auto& diagnostics = model::diagnostics(ctx.registry);
            auto fail = [&](const std::string& message) {
                diagnostics.add(model::Severity::Error, where, subject, message);
                spdlog::error("MATERIAL '{}': {}", name, message);
            };
            bool option_ok = true;
            for (const auto& [key, value] : sub.params) {
                if (key == "N") continue;
                option_ok = false;
                fail("unsupported *HYPERFOAM option '" + key +
                     (value.empty() ? "" : "=" + value) +
                     "'; only direct coefficients with N=1/2 are supported");
            }
            if (!option_ok) continue;
            int order = 1;
            auto oit = sub.params.find("N");
            if (oit != sub.params.end()) {
                const std::string raw = trim_copy(oit->second);
                size_t used = 0;
                try {
                    order = std::stoi(raw, &used);
                } catch (const std::exception&) {
                    used = 0;
                }
                if (used != raw.size()) {
                    fail("invalid *HYPERFOAM order N='" + raw + "'; expected an integer");
                    continue;
                }
            }
            if (order < 1 || order > 2) {
                fail("*HYPERFOAM order N=" + std::to_string(order) +
                     " is out of supported range [1,2]");
                continue;
            }
            if (sub.data_lines.size() > 1) {
                fail("*HYPERFOAM has " + std::to_string(sub.data_lines.size()) +
                     " data line(s); test data / temperature or continuation lines are not supported");
                continue;
            }
            if (sub.data_lines.empty()) {
                fail("*HYPERFOAM without direct coefficient data line");
                continue;
            }
            std::vector<double> vals;
            bool parse_ok = true;
            try {
                for (const auto& s : split_csv(sub.data_lines[0])) {
                    const std::string t = trim_copy(s);
                    if (!t.empty()) vals.push_back(std::stod(t));
                }
            } catch (const std::exception&) {
                parse_ok = false;
            }
            const size_t n = static_cast<size_t>(order);
            // Direct coefficients: mu_1, alpha_1, ..., mu_N, alpha_N[, nu_1, ..., nu_N].
            // Omitted nu entries default to 0.
            if (!parse_ok || (vals.size() != 2u * n && vals.size() != 3u * n)) {
                fail("*HYPERFOAM N=" + std::to_string(order) + " expects " +
                     std::to_string(2 * n) + " coefficients (mu/alpha) or " +
                     std::to_string(3 * n) + " coefficients (mu/alpha/nu), got " +
                     std::to_string(vals.size()));
                continue;
            }
            Component::HyperfoamParams hp;
            hp.terms.resize(n);
            for (size_t i = 0; i < n; ++i) {
                hp.terms[i].mu = vals[2 * i];
                hp.terms[i].alpha = vals[2 * i + 1];
                hp.terms[i].nu = (vals.size() == 3u * n) ? vals[2u * n + i] : 0.0;
            }
            ctx.registry.get_or_emplace<Component::HyperfoamParams>(e) = hp;
            ctx.registry.get<Component::MaterialModel>(e).value = "Hyperfoam";
            spdlog::debug("  MATERIAL '{}': Hyperfoam N={}, mu1={}, alpha1={}, nu1={}",
                          name, order, hp.terms[0].mu, hp.terms[0].alpha, hp.terms[0].nu);
        }
    }
    if (auto* le = ctx.registry.try_get<Component::LinearElasticParams>(e)) le->rho = density;
    if (auto* he = ctx.registry.try_get<Component::ReducedPolynomialParams>(e)) he->rho = density;
    if (auto* hf = ctx.registry.try_get<Component::HyperfoamParams>(e)) hf->rho = density;
}

void process_section_controls(const AbaqusBlock& block, ParseCtx& ctx) {
    auto nit = block.params.find("NAME");
    if (nit == block.params.end()) {
        spdlog::warn("*SECTION CONTROLS without NAME, skipping");
        return;
    }
    std::string name = nit->second;

    SectionControlData scd;

    auto hit = block.params.find("HOURGLASS");
    if (hit != block.params.end()) {
        scd.hourglass = normalize_hourglass(trim_copy(hit->second));
    }

    auto dit = block.params.find("DISTORTION CONTROL");
    if (dit != block.params.end()) {
        std::string v = to_upper(trim_copy(dit->second));
        scd.distortion_control = (v == "YES" || v == "ON" || v == "TRUE" || v == "1");
    }

    auto delit = block.params.find("ELEMENT DELETION");
    if (delit != block.params.end()) {
        std::string v = to_upper(trim_copy(delit->second));
        scd.element_deletion = (v == "YES" || v == "ON" || v == "TRUE" || v == "1");
    }

    auto convit = block.params.find("ELEMENT CONVERSION");
    if (convit != block.params.end()) {
        std::string v = to_upper(trim_copy(convit->second));
        scd.element_conversion = (v == "YES" || v == "ON" || v == "TRUE" || v == "1");
    }

    // Data line: display scale, rot scale, zero-display scale,
    //            linear viscosity scale, quadratic viscosity scale
    if (!block.data_lines.empty()) {
        auto f = split_csv(block.data_lines[0]);
        if (f.size() >= 1) { std::string s = trim_copy(f[0]); if (!s.empty()) scd.display_scale = std::stod(s); }
        if (f.size() >= 2) { std::string s = trim_copy(f[1]); if (!s.empty()) scd.rot_scale = std::stod(s); }
        if (f.size() >= 3) { std::string s = trim_copy(f[2]); if (!s.empty()) scd.zero_display_scale = std::stod(s); }
        if (f.size() >= 4) { std::string s = trim_copy(f[3]); if (!s.empty()) scd.linear_visc_scale = std::stod(s); }
        if (f.size() >= 5) { std::string s = trim_copy(f[4]); if (!s.empty()) scd.quad_visc_scale = std::stod(s); }
    }

    ctx.section_controls[name] = scd;
    spdlog::debug("  Parsed SECTION CONTROLS '{}': hourglass={}, distortion={}",
                  name, scd.hourglass, scd.distortion_control);
}

void process_solid_section(const AbaqusBlock& block, ParseCtx& ctx) {
    auto eit = block.params.find("ELSET");
    if (eit == block.params.end()) {
        spdlog::warn("*SOLID SECTION without ELSET, skipping");
        return;
    }
    std::string elset_name = eit->second;

    auto esit = ctx.elset_name_map.find(elset_name);
    if (esit == ctx.elset_name_map.end()) {
        spdlog::warn("SOLID SECTION references unknown ELSET '{}'", elset_name);
        model::diagnostics(ctx.registry).add(
            model::Severity::Error,
            "*SOLID SECTION,ELSET=" + elset_name + " (line " +
                std::to_string(block.line) + ")",
            "ELSET " + elset_name,
            "unknown element set; the section (material, integration rule) cannot "
            "be bound to any element");
        return;
    }
    entt::entity elset_e = esit->second;

    // Group the ELSET members by element subtype. One *SOLID SECTION may
    // cover an ELSET mixing element formulations (e.g. C3D8 + C3D8R), while
    // NovaFEA dispatches the Hexa8 formulation per element from
    // IntegrationPoints on the referenced property. Deriving the whole
    // section from the first member would silently change the integration
    // scheme of the other members, so one property is created per distinct
    // subtype and every element references the property matching its own
    // *ELEMENT TYPE. Homogeneous sections get exactly one property and
    // keep the previous single-property structure.
    std::vector<entt::entity> members;
    if (ctx.registry.all_of<Component::ElementSetMembers>(elset_e)) {
        members = ctx.registry.get<Component::ElementSetMembers>(elset_e).members;
    }

    // Subtype key: (integration points, default hourglass control). Keys
    // are kept in first-appearance order so the primary property preserves
    // the former "first member" semantics.
    using SubtypeKey = std::pair<int, std::string>;
    std::map<SubtypeKey, std::vector<entt::entity>> subtype_groups;
    std::vector<SubtypeKey> subtype_order;
    if (members.empty()) {
        // Empty ELSET: keep the legacy single property with C3D8 defaults.
        subtype_order.push_back(Component::abaqus_solid_element_lookup("C3D8"));
    } else {
        for (auto elem : members) {
            std::string elem_type_str = "C3D8";
            auto tit = ctx.element_abaqus_type.find(elem);
            if (tit != ctx.element_abaqus_type.end()) {
                elem_type_str = tit->second;
            }
            SubtypeKey key = Component::abaqus_solid_element_lookup(elem_type_str);
            if (subtype_groups.find(key) == subtype_groups.end()) {
                subtype_order.push_back(key);
            }
            subtype_groups[key].push_back(elem);
        }
    }
    if (subtype_order.size() > 1) {
        spdlog::warn("SOLID SECTION '{}': ELSET mixes element formulations, "
                     "creating {} section properties (one per subtype)",
                     elset_name, subtype_order.size());
    }

    // Resolve material (may not exist yet at single-pass; handled by multi-pass)
    entt::entity mat_e = entt::null;
    auto mit = block.params.find("MATERIAL");
    if (mit != block.params.end()) {
        auto mref = ctx.material_name_map.find(mit->second);
        if (mref != ctx.material_name_map.end()) {
            mat_e = mref->second;
        } else {
            spdlog::warn("SOLID SECTION references unknown material '{}'", mit->second);
            model::diagnostics(ctx.registry).add(
                model::Severity::Error,
                "*SOLID SECTION,MATERIAL=" + mit->second + " (line " +
                    std::to_string(block.line) + ")",
                "ELSET " + elset_name,
                "unknown material; elements of this section would have no "
                "constitutive response");
        }
    }

    // Create one property per subtype. The first (primary) property backs
    // the Part / MaterialBinding exactly as before; elements reach their
    // own subtype through PropertyRef.
    entt::entity primary_prop_e = entt::null;
    for (const auto& key : subtype_order) {
        auto [npts, hg] = key;

        // Create property entity
        auto prop_e = ctx.registry.create();
        ctx.registry.emplace<Component::PropertyID>(prop_e, ctx.property_id_counter++);
        ctx.registry.emplace<Component::SolidProperty>(prop_e, 1);  // typeid 1 = 固体单元属性
        ctx.registry.emplace<Component::IntegrationPoints>(prop_e, npts);

        // Apply SECTION CONTROLS if referenced
        auto cit = block.params.find("CONTROLS");
        if (cit != block.params.end()) {
            std::string controls_name = cit->second;
            auto scit = ctx.section_controls.find(controls_name);
            if (scit != ctx.section_controls.end()) {
                const auto& scd = scit->second;
                if (!scd.hourglass.empty()) hg = scd.hourglass;
                ctx.registry.emplace<Component::HourglassControl>(prop_e, hg);

                Component::HourglassScaleFactors hsf;
                hsf.display_scale      = scd.display_scale;
                hsf.rot_scale          = scd.rot_scale;
                hsf.zero_display_scale = scd.zero_display_scale;
                hsf.linear_visc_scale  = scd.linear_visc_scale;
                hsf.quad_visc_scale    = scd.quad_visc_scale;
                ctx.registry.emplace<Component::HourglassScaleFactors>(prop_e, hsf);

                if (scd.distortion_control) {
                    ctx.registry.emplace<Component::DistortionControl>(prop_e);
                }
                ctx.registry.emplace<Component::ElementDeletion>(prop_e, scd.element_deletion);
                ctx.registry.emplace<Component::ElementConversion>(prop_e, scd.element_conversion);
            } else {
                spdlog::warn("SOLID SECTION references unknown SECTION CONTROLS '{}'", controls_name);
                ctx.registry.emplace<Component::HourglassControl>(prop_e, hg);
            }
        } else {
            ctx.registry.emplace<Component::HourglassControl>(prop_e, hg);
        }

        // Attach PropertyRef to every element of this subtype
        auto git = subtype_groups.find(key);
        if (git != subtype_groups.end()) {
            for (auto elem : git->second) {
                ctx.registry.emplace_or_replace<Component::PropertyRef>(elem, prop_e);

                // The section's integration rule is the authority for the
                // formulation's discrete approximation (Abaqus derives C3D8 vs
                // C3D8R from the element type, not from the section); record it
                // on the identity together with where it came from.
                if (ctx.registry.all_of<Component::ElementFormulation>(elem)) {
                    auto& formulation =
                        ctx.registry.get<Component::ElementFormulation>(elem);
                    formulation.integration_points = npts;
                    const std::string section_source =
                        "*SOLID SECTION,ELSET=" + elset_name + " (line " +
                        std::to_string(block.line) + ")";
                    if (formulation.source.find("*SOLID SECTION") == std::string::npos) {
                        formulation.source += "; " + section_source;
                    }
                }
            }
        }

        if (primary_prop_e == entt::null) {
            primary_prop_e = prop_e;
        }
    }

    // Create Part binding element-set + material + section (primary property)
    auto part_e = ctx.registry.create();
    Component::Part part;
    part.name        = elset_name;
    part.element_set = elset_e;
    ctx.registry.emplace<Component::Part>(part_e, std::move(part));
    Component::MaterialBinding binding;
    binding.material = mat_e;
    binding.section  = primary_prop_e;
    ctx.registry.emplace<Component::MaterialBinding>(part_e, std::move(binding));
}

void process_amplitude(const AbaqusBlock& block, ParseCtx& ctx) {
    auto nit = block.params.find("NAME");
    if (nit == block.params.end()) {
        spdlog::warn("*AMPLITUDE without NAME, skipping");
        return;
    }
    std::string name = nit->second;

    auto e = ctx.registry.create();
    ctx.registry.emplace<Component::CurveID>(e, ctx.curve_id_counter++);
    auto& curve = ctx.registry.emplace<Component::Curve>(e);
    curve.type = "linear";

    // DEFINITION=PERIODIC ("PERIODIC" also appears as a flag-style param):
    //   data line 1: N, omega, t0, A0
    //   line 2..:    A1, B1, A2, B2, ...
    // amp(t) = A0 + sum_n [ An*cos(n*w*(t-t0)) + Bn*sin(n*w*(t-t0)) ]
    const bool periodic = block.params.count("PERIODIC") > 0
        || (block.params.count("DEFINITION")
            && to_upper(trim_copy(block.params.at("DEFINITION"))) == "PERIODIC");
    if (periodic) {
        curve.type = "periodic";
        for (const auto& line : block.data_lines) {
            for (const auto& field : split_csv(line)) {
                std::string s = trim_copy(field);
                if (s.empty()) continue;
                try { curve.x.push_back(std::stod(s)); }
                catch (const std::exception&) {
                    spdlog::warn("AMPLITUDE '{}': non-numeric periodic parameter '{}', skipping",
                                 name, s);
                    ctx.registry.destroy(e);
                    return;
                }
            }
        }
        if (curve.x.size() < 4 || (curve.x.size() - 4) % 2 != 0) {
            spdlog::warn("AMPLITUDE '{}': malformed periodic parameters, skipping", name);
            ctx.registry.destroy(e);
            return;
        }
        ctx.curve_name_map[name] = e;
        return;
    }

    for (const auto& line : block.data_lines) {
        auto f = split_csv(line);
        for (size_t i = 0; i + 1 < f.size(); i += 2) {
            std::string sx = trim_copy(f[i]);
            std::string sy = trim_copy(f[i + 1]);
            if (sx.empty() || sy.empty()) continue;
            curve.x.push_back(std::stod(sx));
            curve.y.push_back(std::stod(sy));
        }
    }
    ctx.curve_name_map[name] = e;
}

/// Abaqus solid face label ("S1".."S6" or "FACE1".."FACE6") -> face id 1..6.
/// Returns 0 for unknown labels.
int face_label_to_id(const std::string& label_raw) {
    std::string label = to_upper(trim_copy(label_raw));
    if (label.rfind("S", 0) == 0 && label.size() == 2 &&
        label[1] >= '1' && label[1] <= '6') {
        return label[1] - '0';
    }
    if (label.rfind("FACE", 0) == 0 && label.size() == 5 &&
        label[4] >= '1' && label[4] <= '6') {
        return label[4] - '0';
    }
    return 0;
}

void process_surface(const AbaqusBlock& block, ParseCtx& ctx) {
    auto nit = block.params.find("NAME");
    if (nit == block.params.end()) {
        spdlog::warn("*SURFACE without NAME, skipping");
        return;
    }
    std::string name = nit->second;

    // TYPE defaults to ELEMENT in Abaqus. A node-based surface is only
    // consumed by *TIE (node-to-surface secondary side); the surface-pressure
    // load path keeps using element-based surfaces.
    auto tit = block.params.find("TYPE");
    if (tit != block.params.end()) {
        std::string type = to_upper(trim_copy(tit->second));
        if (type == "NODE") {
            auto& refs = ctx.node_surface_name_map[name];
            for (const auto& line : block.data_lines) {
                auto f = split_csv(line);
                if (f.empty()) continue;
                const std::string ref = trim_copy(f[0]);
                if (ref.empty()) {
                    spdlog::warn("SURFACE '{}': malformed node data line '{}', skipping",
                                 name, line);
                    continue;
                }
                refs.push_back(ref);
            }
            spdlog::debug("  SURFACE '{}': {} node reference(s)", name, refs.size());
            return;
        }
        if (type != "ELEMENT") {
            spdlog::warn("SURFACE '{}': unsupported TYPE '{}', skipping", name, type);
            return;
        }
    }

    auto& faces = ctx.surface_name_map[name];
    for (const auto& line : block.data_lines) {
        auto f = split_csv(line);
        if (f.size() < 2) continue;
        std::string ref = trim_copy(f[0]);
        int face_id = face_label_to_id(f[1]);
        if (ref.empty() || face_id == 0) {
            spdlog::warn("SURFACE '{}': malformed data line '{}' (expected 'elset|element, S<1-6>'), skipping",
                         name, line);
            continue;
        }
        SurfaceFaceRef entry;
        entry.face_id = face_id;
        // Pure digits: bare element label (Abaqus allows an element number in
        // place of an ELSET name). Anything else is an ELSET name.
        if (ref.find_first_not_of("0123456789") == std::string::npos) {
            int label = 0;
            const char* begin = ref.data();
            const char* end = begin + ref.size();
            const auto [ptr, ec] = std::from_chars(begin, end, label);
            if (ec != std::errc() || ptr != end) {
                spdlog::warn("SURFACE '{}': unparsable element label '{}', skipping line",
                             name, ref);
                continue;
            }
            if (ctx.element_id_map.find(label) == ctx.element_id_map.end()) {
                spdlog::warn("SURFACE '{}' references unknown element {}, skipping line",
                             name, label);
                continue;
            }
            entry.by_element = true;
            entry.element_label = label;
        } else {
            if (ctx.elset_name_map.find(ref) == ctx.elset_name_map.end()) {
                spdlog::warn("SURFACE '{}' references unknown ELSET '{}', skipping line", name, ref);
                continue;
            }
            entry.elset_name = ref;
        }
        faces.push_back(std::move(entry));
    }
    spdlog::debug("  SURFACE '{}': {} element-face group(s)", name, faces.size());
}

/// Materialise (or reuse) an implicit EleSet holding exactly `elements`, so a
/// surface that names several ELSETs and/or bare element labels still resolves
/// to the single EleSet entity the ContactTie contract requires. The exact
/// per-element faces stay in ContactTie::slave_faces / master_faces.
entt::entity surface_union_eleset(ParseCtx& ctx, const std::string& surface_name,
                                  const std::vector<entt::entity>& elements) {
    auto it = ctx.surface_union_elsets.find(surface_name);
    if (it != ctx.surface_union_elsets.end()) {
        return it->second;
    }
    auto set_e = ctx.registry.create();
    ctx.registry.emplace<Component::SetName>(set_e, "_surface_" + surface_name);
    ctx.registry.emplace<Component::EleSetID>(set_e, ctx.eleset_id_counter++);
    auto& members = ctx.registry.emplace<Component::ElementSetMembers>(set_e);
    members.members = elements;
    ctx.surface_union_elsets[surface_name] = set_e;
    return set_e;
}

/// *TIE: retain the exact element/face selection, rather than replacing a
/// named surface with every exterior face of its ELSET. TYPE distinguishes
/// the constraint type (surface-to-surface dual mortar weights vs
/// node-to-surface projection weights); both are imposed by exact DOF
/// elimination. ADJUST=YES (the Abaqus default) lets the elimination paths
/// relocate tied slave nodes onto the main surface before any
/// geometry-dependent computation.
/// A tie that cannot be resolved is reported as an Error diagnostic: a
/// silently dropped tie would leave the two bodies unbonded.
void process_tie(const AbaqusBlock& block, ParseCtx& ctx) {
    const std::string where = "*TIE (line " + std::to_string(block.line) + ")";
    auto fail = [&](const std::string& subject, const std::string& message) {
        spdlog::error("{}: {}", where, message);
        model::diagnostics(ctx.registry).add(model::Severity::Error, where,
                                             subject, message);
    };
    if (block.data_lines.empty()) {
        fail("tie definition", "*TIE without a data line; the constraint would be missing");
        return;
    }
    auto f = split_csv(block.data_lines[0]);
    if (f.size() < 2) {
        fail("tie definition",
             "*TIE data line must be '<secondary surface>, <main surface>'");
        return;
    }
    const std::string slave_surface = trim_copy(f[0]);
    const std::string master_surface = trim_copy(f[1]);

    bool node_to_surface = false;
    auto tit = block.params.find("TYPE");
    if (tit != block.params.end()) {
        const std::string type = to_upper(trim_copy(tit->second));
        if (type == "NODE TO SURFACE") {
            node_to_surface = true;
        } else if (type != "SURFACE TO SURFACE") {
            spdlog::warn("*TIE: unknown TYPE '{}'; using SURFACE TO SURFACE.", type);
        }
    }

    auto resolve_surface = [&](const std::string& surface, const char* role,
                               std::vector<std::pair<entt::entity, int>>& faces)
                               -> entt::entity {
        auto sit = ctx.surface_name_map.find(surface);
        if (sit == ctx.surface_name_map.end() || sit->second.empty()) {
            fail(std::string(role) + " surface " + surface,
                 std::string("*TIE ") + role + " surface '" + surface +
                     "' is undefined or has no element faces");
            return entt::null;
        }
        // Expand every data line into exact (element, face id) pairs. A surface
        // may name several ELSETs and/or bare element labels; the per-element
        // selection below is what the preprocessors consume, and the union
        // EleSet only supplies the container the ContactTie contract requires.
        std::vector<entt::entity> union_members;
        std::unordered_map<entt::entity, bool> seen_members;
        for (const auto& ref : sit->second) {
            std::vector<entt::entity> line_elements;
            if (ref.by_element) {
                auto eit = ctx.element_id_map.find(ref.element_label);
                if (eit == ctx.element_id_map.end()) {
                    fail(std::string(role) + " surface " + surface,
                         std::string("*TIE ") + role + " surface '" + surface +
                             "' references unknown element " +
                             std::to_string(ref.element_label));
                    return entt::null;
                }
                line_elements.push_back(eit->second);
            } else {
                auto esit = ctx.elset_name_map.find(ref.elset_name);
                if (esit == ctx.elset_name_map.end()) {
                    fail(std::string(role) + " surface " + surface,
                         std::string("*TIE ") + role + " surface '" + surface +
                             "' references unknown ELSET '" + ref.elset_name + "'");
                    return entt::null;
                }
                const auto& members =
                    ctx.registry.get<Component::ElementSetMembers>(esit->second).members;
                line_elements.assign(members.begin(), members.end());
            }
            for (auto element : line_elements) {
                const int type = ctx.registry.get<Component::ElementType>(element).type_id;
                const int count = (type == 308 || type == 320) ? 6 :
                                  (type == 304 || type == 310) ? 4 :
                                  type == 306 ? 5 : 0;
                if (ref.face_id < 1 || ref.face_id > count) {
                    fail(std::string(role) + " surface " + surface,
                         std::string("*TIE ") + role + " surface '" + surface +
                             "' has an unsupported element/face");
                    return entt::null;
                }
                const auto face = std::make_pair(element, ref.face_id);
                if (std::find(faces.begin(), faces.end(), face) == faces.end()) {
                    faces.push_back(face);
                }
                if (seen_members.emplace(element, true).second) {
                    union_members.push_back(element);
                }
            }
        }
        if (faces.empty()) {
            fail(std::string(role) + " surface " + surface,
                 std::string("*TIE ") + role + " surface '" + surface +
                     "' resolved to no element faces");
            return entt::null;
        }
        // Single-ELSET surfaces keep referring to the declared EleSet; mixed or
        // element-label surfaces get an implicit union EleSet.
        const bool single_elset =
            sit->second.size() == 1 && !sit->second.front().by_element;
        if (single_elset) {
            return ctx.elset_name_map.at(sit->second.front().elset_name);
        }
        return surface_union_eleset(ctx, surface, union_members);
    };

    Component::ContactTie tie;
    tie.type = node_to_surface ? Component::TieType::NodeToSurface
                               : Component::TieType::SurfaceToSurface;
    tie.method = Component::TieMethod::Elimination;
    tie.tie_integration = "equal_weight";

    // Secondary side: a node-based surface (TYPE=NODE) names its nodes
    // directly; an element-based surface keeps the exact face selection.
    const auto node_sit = ctx.node_surface_name_map.find(slave_surface);
    if (node_sit != ctx.node_surface_name_map.end() && !node_sit->second.empty()) {
        if (!node_to_surface) {
            fail("secondary surface " + slave_surface,
                 "*TIE secondary surface '" + slave_surface +
                     "' is node-based; use TYPE=NODE TO SURFACE");
            return;
        }
        std::unordered_set<entt::entity> seen;
        for (const auto& ref : node_sit->second) {
            const std::vector<entt::entity> nodes =
                resolve_nodes_by_name_or_label(ctx, ref);
            if (nodes.empty()) {
                fail("secondary surface " + slave_surface,
                     "*TIE secondary surface '" + slave_surface +
                         "' references unknown node set or label '" + ref + "'");
                return;
            }
            for (entt::entity node : nodes) {
                if (seen.insert(node).second) {
                    tie.slave_nodes.push_back(node);
                }
            }
        }
    } else {
        tie.slave_eleset = resolve_surface(slave_surface, "secondary", tie.slave_faces);
        if (tie.slave_eleset == entt::null || tie.slave_faces.empty()) {
            return;
        }
    }

    if (ctx.node_surface_name_map.count(master_surface) != 0) {
        fail("main surface " + master_surface,
             "*TIE main surface '" + master_surface +
                 "' is node-based; the main surface must be element-based");
        return;
    }
    tie.master_eleset = resolve_surface(master_surface, "main", tie.master_faces);
    if (tie.master_eleset == entt::null || tie.master_faces.empty()) {
        return;
    }
    for (const auto& face : tie.slave_faces) {
        if (std::find(tie.master_faces.begin(), tie.master_faces.end(), face) !=
            tie.master_faces.end()) {
            fail("tie definition", "*TIE secondary and main surfaces share a face");
            return;
        }
    }

    auto ptit = block.params.find("POSITION TOLERANCE");
    if (ptit != block.params.end()) {
        try {
            tie.position_tolerance = std::stod(trim_copy(ptit->second));
        } catch (const std::exception&) {
            spdlog::warn("*TIE: invalid POSITION TOLERANCE '{}'; using solver default",
                         ptit->second);
        }
    }
    auto ait = block.params.find("ADJUST");
    if (ait != block.params.end()) {
        const std::string adjust = to_upper(trim_copy(ait->second));
        if (adjust == "NO") {
            tie.adjust = false;
        } else if (adjust != "YES" && !adjust.empty()) {
            spdlog::warn("*TIE: invalid ADJUST '{}'; using YES.", ait->second);
        }
    }
    entt::entity e = ctx.registry.create();
    ctx.registry.emplace<Component::ContactID>(e, ctx.contact_id_counter++);
    ctx.registry.emplace<Component::ContactTie>(e, tie);
    spdlog::debug("  TIE: secondary='{}' main='{}' type={} method={} "
                  "position_tolerance={} adjust={}",
                  slave_surface, master_surface,
                  node_to_surface ? "node_to_surface" : "surface_to_surface",
                  "elimination", tie.position_tolerance,
                  tie.adjust ? "YES" : "NO");
}

/// *BOUNDARY 数据行处理: set(或节点号), dof_start, dof_end(可选), value(可选)。
/// STEP 内外共用 (Abaqus 允许模型级 *BOUNDARY, T07 等工程模型即此写法)。
void apply_boundary_block(const AbaqusBlock& sub, ParseCtx& ctx) {
    for (const auto& line : sub.data_lines) {
        auto f = split_csv(line);
        if (f.size() < 2) continue;
        std::string set_name = trim_copy(f[0]);
        std::string dof_s    = trim_copy(f[1]);
        if (dof_s.empty()) continue;
        int dof_start = std::stoi(dof_s);

        // Format: set, dof_start, dof_end(optional), value(optional)
        // If dof_end is empty or missing, only constrain dof_start
        int dof_end = dof_start;
        if (f.size() >= 3 && !trim_copy(f[2]).empty()) {
            dof_end = std::stoi(trim_copy(f[2]));
        }

        double value = 0.0;
        if (f.size() >= 4 && !trim_copy(f[3]).empty()) {
            value = std::stod(trim_copy(f[3]));
        }

        // First field: node-set name or bare node label.
        const std::vector<entt::entity> target_nodes =
            resolve_nodes_by_name_or_label(ctx, set_name);
        if (target_nodes.empty()) {
            spdlog::warn("BOUNDARY references unknown node set or label '{}'", set_name);
            continue;
        }

        // Optional amplitude (*BOUNDARY, AMPLITUDE=...)
        entt::entity bnd_curve_e = entt::null;
        auto bit = sub.params.find("AMPLITUDE");
        if (bit != sub.params.end()) {
            auto cit = ctx.curve_name_map.find(bit->second);
            if (cit != ctx.curve_name_map.end()) {
                bnd_curve_e = cit->second;
            } else {
                spdlog::warn("BOUNDARY references unknown amplitude '{}'", bit->second);
            }
        }

        // Create a constraint for each DOF in the range
        for (int dof = dof_start; dof <= dof_end; ++dof) {
            auto b_e = ctx.registry.create();
            ctx.registry.emplace<Component::BoundaryID>(b_e, ctx.boundary_id_counter++);
            const std::string dof_str = dof_int_to_string(dof);
            auto& spc = ctx.registry.emplace<Component::BoundarySPC>(b_e, 1,
                dof_str, Component::parse_dof_mask(dof_str), value);
            spc.curve_entity = bnd_curve_e;

            for (auto node : target_nodes) {
                auto& ref = ctx.registry.get_or_emplace<Component::AppliedBoundaryRef>(node);
                ref.boundary_entities.push_back(b_e);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// *OUTPUT 的时间参数
//
// TIME INTERVAL (TIME MARKS=YES, Abaqus/Standard 默认) 请求在步内该间隔的整数
// 倍时刻精确写出输出; Abaqus/Standard 会调整自动时间增量以命中这些时刻, 因此
// 它属于影响求解路径的模型声明, 必须传给求解流程。TIME MARKS=NO 只在时刻之后
// 的第一个增量写出, 不调整增量。NUMBER INTERVAL / TIME POINTS 同样会改变增量
// 路径, 本实现未支持, 按诊断契约拒绝而不是静默丢弃。
// ---------------------------------------------------------------------------
void apply_output_time_request(const AbaqusBlock& block, entt::entity analysis_e,
                               ParseCtx& ctx) {
    const std::string where = "*OUTPUT (line " + std::to_string(block.line) + ")";
    auto& diagnostics = model::diagnostics(ctx.registry);

    for (const char* key : {"NUMBER INTERVAL", "TIME POINTS"}) {
        if (block.params.count(key) == 0) continue;
        diagnostics.add(model::Severity::Error, where, "output request",
                        std::string("*OUTPUT, ") + key +
                            " is not implemented; Abaqus/Standard adjusts the time "
                            "increments to write output at exact times, so the "
                            "increment path would not represent the declared model");
        return;
    }

    const auto interval_it = block.params.find("TIME INTERVAL");
    if (interval_it == block.params.end()) {
        return;  // FREQUENCY 或每增量输出: 不产生精确输出时刻
    }

    const auto marks_it = block.params.find("TIME MARKS");
    if (marks_it != block.params.end() && to_upper(marks_it->second) == "NO") {
        spdlog::info("  *OUTPUT: TIME MARKS=NO; output time points do not adjust "
                     "the time increments");
        return;
    }

    double interval = 0.0;
    try {
        interval = std::stod(interval_it->second);
    } catch (const std::exception&) {
        diagnostics.add(model::Severity::Error, where, "output request",
                        "*OUTPUT, TIME INTERVAL '" + interval_it->second +
                            "' is not a number");
        return;
    }
    if (!(interval > 0.0)) {
        diagnostics.add(model::Severity::Error, where, "output request",
                        "*OUTPUT, TIME INTERVAL must be positive");
        return;
    }

    auto& times = ctx.registry.get_or_emplace<Component::ExactOutputTimes>(analysis_e);
    if (std::find(times.intervals.begin(), times.intervals.end(), interval) ==
        times.intervals.end()) {
        times.intervals.push_back(interval);
    }
    spdlog::info("  *OUTPUT: exact output time points every {}", interval);
}

void process_step(const AbaqusBlock& block,
                  const std::vector<AbaqusBlock>& sub_blocks,
                  ParseCtx& ctx, DataContext& data_context) {
    auto nit = block.params.find("NAME");
    std::string name = (nit != block.params.end()) ? nit->second : "Step";

    auto analysis_e = ctx.registry.create();
    ctx.registry.emplace<Component::AnalysisID>(analysis_e, ctx.analysis_id_counter++);
    data_context.analysis_entity = analysis_e;

    // Parse NLGEOM (Abaqus default: NO for Standard)
    bool nlgeom = false;
    auto ngit = block.params.find("NLGEOM");
    if (ngit != block.params.end()) {
        std::string val = to_upper(ngit->second);
        nlgeom = (val == "YES" || val == "ON" || val == "TRUE");
    }
    ctx.registry.emplace_or_replace<Component::Nlgeom>(analysis_e, nlgeom);

    // EXTRAPOLATION: LINEAR (默认, 100% 线性外推) / NO 关闭。
    // PARABOLIC 与 VELOCITY PARABOLIC 未实现: 降级为线性会改变模型声明的
    // 增量初值语义, 因此记录 Error 由准备阶段拒绝, 不再静默采用线性外推。
    Component::ExtrapolationControl extrapolation;
    {
        const std::string step_where = "*STEP (line " + std::to_string(block.line) + ")";
        auto exit = block.params.find("EXTRAPOLATION");
        if (exit != block.params.end()) {
            const std::string val = to_upper(exit->second);
            if (val == "NO" || val == "OFF" || val == "FALSE") {
                extrapolation.enabled = false;
            } else if (!val.empty() && val != "LINEAR") {
                model::diagnostics(ctx.registry).add(
                    model::Severity::Error, step_where, "step " + name,
                    "*STEP, EXTRAPOLATION=" + exit->second +
                        " is not implemented; only LINEAR and NO are supported");
            }
        }
        // *CONTROLS, PARAMETERS=TIME INCREMENTATION 第三行第 6 项: D_E
        // (建议步长/上次成功步长的最小比值, 低于它放弃外推; 默认 0.1)
        for (const auto& ctl : sub_blocks) {
            if (ctl.keyword != "CONTROLS") continue;
            auto pit = ctl.params.find("PARAMETERS");
            if (pit == ctl.params.end() ||
                to_upper(pit->second) != "TIME INCREMENTATION") {
                continue;
            }
            if (ctl.data_lines.size() < 3) continue;
            auto f = split_csv(ctl.data_lines[2]);
            if (f.size() < 6) continue;
            const std::string v = trim_copy(f[5]);
            if (v.empty()) continue;
            try {
                extrapolation.min_increment_ratio = std::stod(v);
            } catch (const std::exception&) {
                model::diagnostics(ctx.registry).add(
                    model::Severity::Error,
                    "*CONTROLS (line " + std::to_string(ctl.line) + ")",
                    "step " + name,
                    "*CONTROLS, PARAMETERS=TIME INCREMENTATION: D_E '" + v +
                        "' is not a number");
            }
        }
    }
    ctx.registry.emplace_or_replace<Component::ExtrapolationControl>(
        analysis_e, extrapolation);

    // UNSYMM: 缺省 Auto / NO (对称) / YES (非对称) 三态; 显式非法值报错。
    Component::UnsymmControl unsymm;
    {
        auto uit = block.params.find("UNSYMM");
        if (uit != block.params.end()) {
            const std::string val = to_upper(uit->second);
            if (val == "YES" || val == "ON" || val == "TRUE") {
                unsymm.mode = Component::UnsymmMode::Unsymmetric;
            } else if (val == "NO" || val == "OFF" || val == "FALSE") {
                unsymm.mode = Component::UnsymmMode::Symmetric;
            } else {
                model::diagnostics(ctx.registry).add(
                    model::Severity::Error,
                    "*STEP (line " + std::to_string(block.line) + ")",
                    "step " + name,
                    "*STEP, UNSYMM=" + uit->second +
                        " is not valid; expected YES or NO");
            }
        }
    }
    ctx.registry.emplace_or_replace<Component::UnsymmControl>(analysis_e, unsymm);

    for (const auto& sub : sub_blocks) {
        if (sub.keyword == "DYNAMIC") {
            // Check for EXPLICIT flag
            bool is_explicit = false;
            for (const auto& [k, v] : sub.params) {
                if (k == "EXPLICIT") is_explicit = true;
            }
            // DYNAMIC, EXPLICIT — "EXPLICIT" appears as a positional (value-only) param
            // parse_keyword_line stores value-only params with empty value, key=upper(token)
            // So "EXPLICIT" would be in params with key "EXPLICIT", value ""
            // Already covered above.

            ctx.registry.emplace_or_replace<Component::AnalysisType>(
                analysis_e, is_explicit ? "DynamicExplicit" : "DynamicImplicit");

            // Do not substitute runner defaults for automatic time incrementation.
            if (is_explicit) {
                const auto fields = sub.data_lines.empty() ? std::vector<std::string>{}
                                                           : split_csv(sub.data_lines.front());
                if (!sub.params.count("DIRECT USER CONTROL") || fields.size() < 2 ||
                    trim_copy(fields[0]).empty() || trim_copy(fields[1]).empty()) {
                    model::diagnostics(ctx.registry).add(
                        model::Severity::Error, "DYNAMIC (line " + std::to_string(sub.line) + ")",
                        "analysis", "explicit dynamics requires DIRECT USER CONTROL, time step and duration");
                }
            }
            if (!sub.data_lines.empty()) {
                auto f = split_csv(sub.data_lines[0]);
                if (f.size() >= 1 && !trim_copy(f[0]).empty()) {
                    double dt = std::stod(trim_copy(f[0]));
                    ctx.registry.emplace_or_replace<Component::FixedTimeStep>(analysis_e, dt);
                }
                if (f.size() >= 2 && !trim_copy(f[1]).empty()) {
                    double end_time = std::stod(trim_copy(f[1]));
                    ctx.registry.emplace_or_replace<Component::EndTime>(analysis_e, end_time);
                }
            }
        } else if (sub.keyword == "STATIC") {
            ctx.registry.emplace_or_replace<Component::AnalysisType>(
                analysis_e, "static");

            // 平衡迭代收敛判据: inp 未给 *CONTROLS, PARAMETERS=FIELD 时直接
            // 填 Abaqus/Standard 默认值 (力残差比 5e-3, 位移修正比 1e-2,
            // 时间平均力初值 1e-2, 零通量阈值 1e-5, 零通量修正比 1e-3,
            // 线性增量残差比 1e-8)。
            // 数据行第 1..8 项依次为 R_n, C_n, q_0, q_u, R_p, eps, C_eps, R_l;
            // 本实现只消费其中影响已实现判据的项。
            Component::ConvergenceControl cc;
            for (const auto& ctl : sub_blocks) {
                if (ctl.keyword != "CONTROLS") continue;
                auto pit = ctl.params.find("PARAMETERS");
                if (pit == ctl.params.end() || to_upper(pit->second) != "FIELD") {
                    continue;
                }
                if (ctl.data_lines.empty()) continue;
                auto f = split_csv(ctl.data_lines[0]);
                const auto item = [&](size_t idx, double& target) {
                    if (idx >= f.size()) return;
                    const std::string v = trim_copy(f[idx]);
                    if (v.empty()) return;
                    try {
                        target = std::stod(v);
                    } catch (const std::exception&) {
                        // 声明了却无法解析的判据项不得静默保留默认值。
                        model::diagnostics(ctx.registry).add(
                            model::Severity::Error,
                            "*CONTROLS (line " + std::to_string(ctl.line) + ")",
                            "step " + name,
                            "*CONTROLS, PARAMETERS=FIELD: item " +
                                std::to_string(idx + 1) + " '" + v +
                                "' is not a number");
                    }
                };
                item(0, cc.residual_ratio);
                item(1, cc.correction_ratio);
                item(2, cc.initial_avg_flux);
                item(3, cc.user_avg_flux);
                item(5, cc.flux_epsilon);
                item(6, cc.zero_flux_correction);
                item(7, cc.linear_residual_ratio);
            }
            ctx.registry.emplace_or_replace<Component::ConvergenceControl>(
                analysis_e, cc);
            spdlog::info("  *STATIC: convergence criteria R_n={}, C_n={}, q_0={}",
                         cc.residual_ratio, cc.correction_ratio,
                         cc.initial_avg_flux);

            // DIRECT: 固定增量、无自动 cutback (Abaqus direct user control
            // 语义); flag 形式 (无值) 或 =YES/ON/TRUE 均生效。
            auto dit = sub.params.find("DIRECT");
            if (dit != sub.params.end()) {
                const std::string val = to_upper(dit->second);
                const bool direct =
                    val.empty() || val == "YES" || val == "ON" || val == "TRUE";
                ctx.registry.emplace_or_replace<Component::DirectIncrement>(
                    analysis_e, direct);
                if (direct) {
                    spdlog::info("  *STATIC: DIRECT fixed incrementation");
                }
            }

            if (!sub.data_lines.empty()) {
                auto f = split_csv(sub.data_lines[0]);
                if (f.size() >= 1 && !trim_copy(f[0]).empty()) {
                    double dt = std::stod(trim_copy(f[0]));
                    ctx.registry.emplace_or_replace<Component::FixedTimeStep>(analysis_e, dt);
                }
                if (f.size() >= 2 && !trim_copy(f[1]).empty()) {
                    double end_time = std::stod(trim_copy(f[1]));
                    ctx.registry.emplace_or_replace<Component::EndTime>(analysis_e, end_time);
                }
                if (f.size() >= 3 && !trim_copy(f[2]).empty()) {
                    double dt_min = std::stod(trim_copy(f[2]));
                    ctx.registry.emplace_or_replace<Component::MinTimeStep>(analysis_e, dt_min);
                }
                if (f.size() >= 4 && !trim_copy(f[3]).empty()) {
                    double dt_max = std::stod(trim_copy(f[3]));
                    ctx.registry.emplace_or_replace<Component::MaxTimeStep>(analysis_e, dt_max);
                }
            }
        } else if (sub.keyword == "FREQUENCY") {
            // Linear perturbation modal extraction (Lanczos in Abaqus).
            // Data line: number of eigenvalues to extract (eigenvalue
            // limit/cutoffs beyond column 1 are not used by the runner).
            ctx.registry.emplace_or_replace<Component::AnalysisType>(
                analysis_e, "modal");
            if (!sub.data_lines.empty()) {
                auto f = split_csv(sub.data_lines[0]);
                if (!f.empty() && !trim_copy(f[0]).empty()) {
                    try {
                        ctx.registry.emplace_or_replace<Component::NumEigenvalues>(
                            analysis_e, std::stoi(trim_copy(f[0])));
                    } catch (const std::exception&) {
                        spdlog::warn("*FREQUENCY: unparsable eigenvalue count '{}'; "
                                     "defaulting to 6", trim_copy(f[0]));
                        ctx.registry.emplace_or_replace<Component::NumEigenvalues>(
                            analysis_e, 6);
                    }
                }
            }
        } else if (sub.keyword == "BOUNDARY") {
            apply_boundary_block(sub, ctx);
        } else if (sub.keyword == "CLOAD") {
            entt::entity curve_e = entt::null;
            auto ait = sub.params.find("AMPLITUDE");
            if (ait != sub.params.end()) {
                auto cit = ctx.curve_name_map.find(ait->second);
                if (cit != ctx.curve_name_map.end()) {
                    curve_e = cit->second;
                } else {
                    spdlog::warn("CLOAD references unknown amplitude '{}'", ait->second);
                }
            }

            for (const auto& line : sub.data_lines) {
                auto f = split_csv(line);
                if (f.size() < 3) continue;
                std::string set_name = trim_copy(f[0]);
                int dof   = std::stoi(trim_copy(f[1]));
                double value = std::stod(trim_copy(f[2]));

                // First field: node-set name or bare node label.
                const std::vector<entt::entity> target_nodes =
                    resolve_nodes_by_name_or_label(ctx, set_name);
                if (target_nodes.empty()) {
                    model::diagnostics(ctx.registry).add(
                        model::Severity::Error, "*CLOAD", set_name,
                        "unknown or empty node set or label");
                    continue;
                }

                auto l_e = ctx.registry.create();
                ctx.registry.emplace<Component::LoadID>(l_e, ctx.load_id_counter++);
                const std::string load_dof_str = dof_int_to_string(dof);
                ctx.registry.emplace<Component::NodalLoad>(l_e, 1,
                    load_dof_str, Component::parse_dof_mask(load_dof_str), value, curve_e);

                for (auto node : target_nodes) {
                    auto& ref = ctx.registry.get_or_emplace<Component::AppliedLoadRef>(node);
                    ref.load_entities.push_back(l_e);
                }
            }
        } else if (sub.keyword == "DSLOAD") {
            // Element-based surface pressure: SURFACE_NAME, P, magnitude.
            // Only the uniform pressure type "P" is supported (v1); other
            // DSLOAD load types (Pn per-face on element sets, TRVEC, ...) are
            // warned and skipped. Applied as a SurfacePressureLoad keeping the
            // raw (element, face) definition; solvers integrate consistent
            // nodal forces on the reference configuration.
            entt::entity curve_e = entt::null;
            auto ait = sub.params.find("AMPLITUDE");
            if (ait != sub.params.end()) {
                auto cit = ctx.curve_name_map.find(ait->second);
                if (cit != ctx.curve_name_map.end()) {
                    curve_e = cit->second;
                } else {
                    spdlog::warn("DSLOAD references unknown amplitude '{}'", ait->second);
                }
            }

            for (const auto& line : sub.data_lines) {
                auto f = split_csv(line);
                if (f.size() < 3) continue;
                const std::string surface_name = trim_copy(f[0]);
                const std::string load_type = to_upper(trim_copy(f[1]));
                double value = 0.0;
                try { value = std::stod(trim_copy(f[2])); }
                catch (const std::exception&) {
                    spdlog::warn("DSLOAD '{}': non-numeric magnitude '{}', skipping",
                                 surface_name, f[2]);
                    continue;
                }

                if (load_type != "P") {
                    spdlog::warn("DSLOAD '{}': unsupported load type '{}' (only P), skipping",
                                 surface_name, load_type);
                    continue;
                }
                auto sit = ctx.surface_name_map.find(surface_name);
                if (sit == ctx.surface_name_map.end() || sit->second.empty()) {
                    spdlog::warn("DSLOAD references unknown or empty surface '{}', skipping",
                                 surface_name);
                    continue;
                }

                // Expand surface definition into (element_uid, face_id) pairs.
                Component::SurfacePressureLoad spl;
                spl.type_id = 2;
                spl.value = value;
                spl.curve_entity = curve_e;
                for (const auto& ref : sit->second) {
                    std::vector<entt::entity> line_elements;
                    if (ref.by_element) {
                        auto eit = ctx.element_id_map.find(ref.element_label);
                        if (eit == ctx.element_id_map.end()) continue;
                        line_elements.push_back(eit->second);
                    } else {
                        auto eit = ctx.elset_name_map.find(ref.elset_name);
                        if (eit == ctx.elset_name_map.end()) continue;
                        const auto& members =
                            ctx.registry.get<Component::ElementSetMembers>(eit->second).members;
                        line_elements.assign(members.begin(), members.end());
                    }
                    for (auto elem : line_elements) {
                        auto uid = ctx.registry.get<Component::ElementUid>(elem).value;
                        spl.faces.emplace_back(uid, ref.face_id);
                    }
                }
                if (spl.faces.empty()) {
                    spdlog::warn("DSLOAD '{}': surface resolved to no elements, skipping",
                                 surface_name);
                    continue;
                }

                auto l_e = ctx.registry.create();
                ctx.registry.emplace<Component::LoadID>(l_e, ctx.load_id_counter++);
                const size_t face_count = spl.faces.size();
                ctx.registry.emplace<Component::SurfacePressureLoad>(l_e, std::move(spl));
                spdlog::debug("  DSLOAD '{}': P={} on {} element face(s)",
                              surface_name, value, face_count);
            }
        } else if (sub.keyword == "OUTPUT") {
            apply_output_time_request(sub, analysis_e, ctx);
        }
        // Other step sub-keywords (RESTART, BULK VISCOSITY) are
        // classified once the whole deck is read (classify_unhandled_keywords).
    }
}

// ---------------------------------------------------------------------------
// Keyword diagnostics: every declaration is either honoured, explicitly
// declared inapplicable (report/structure), or reported. Silently dropping a
// declaration that changes the physics is what allowed a *DLOAD GRAV to leave
// results unchanged; it is now a preparation-time rejection.
// ---------------------------------------------------------------------------
void classify_unhandled_keywords(const std::vector<AbaqusBlock>& blocks,
                                 const std::vector<bool>& in_step,
                                 ParseCtx& ctx) {
    // Keywords consumed by the parser (top-level or step/material sub-option).
    static const std::set<std::string> kHandled = {
        "NODE", "ELEMENT", "NSET", "ELSET", "AMPLITUDE", "SECTION CONTROLS",
        "MATERIAL", "SOLID SECTION", "SURFACE", "BOUNDARY", "TIE", "STEP",
        "END STEP", "STATIC", "DYNAMIC", "FREQUENCY", "CLOAD", "DSLOAD",
        "DENSITY", "ELASTIC", "HYPERELASTIC", "HYPERFOAM",
    };

    // Report/structure keywords with no effect on the answer.
    static const std::set<std::string> kSilent = {
        "HEADING", "PREPRINT", "PRINT", "OUTPUT", "EL FILE", "NODE FILE",
        "CONTACT FILE", "ENERGY FILE", "FILE FORMAT", "ELEMENT OUTPUT",
        "NODE OUTPUT", "CONTACT OUTPUT", "ENERGY OUTPUT", "MATRIX OUTPUT",
        "MATRIX GENERATE", "PART", "END PART", "INSTANCE", "END INSTANCE",
        "ASSEMBLY", "END ASSEMBLY",
    };

    // Recognised declarations that do not take effect in this implementation.
    static const std::set<std::string> kUnapplied = {
        "BULK VISCOSITY", "USER ELEMENT", "UEL PROPERTY",
        "SURFACE SECTION", "DESIGN VARIABLES",
    };

    // Declarations that would change the physics but have no implementation.
    static const std::set<std::string> kPhysicsChanging = {
        "DLOAD", "CFLOW", "DFLOW", "DSFLOW", "DECHARGE", "INITIAL CONDITIONS",
        "TEMPERATURE",
    };

    // Material sub-options that would change the constitutive response; only
    // DENSITY/ELASTIC/HYPERELASTIC/HYPERFOAM are implemented.
    static const std::set<std::string> kMaterialUnimplemented = {
        "PLASTIC", "VISCOELASTIC", "CREEP", "EXPANSION", "CONDUCTIVITY",
        "SPECIFIC HEAT", "RATE DEPENDENT", "USER MATERIAL", "DAMPING",
        "DAMAGE INITIATION", "DAMAGE EVOLUTION", "FAIL STRESS",
        "SHEAR FAILURE", "TENSILE FAILURE",
    };

    std::set<std::string> unknown_reported;

    for (size_t i = 0; i < blocks.size(); ++i) {
        const AbaqusBlock& block = blocks[i];
        const std::string where =
            block.keyword + " (line " + std::to_string(block.line) + ")";
        auto& diagnostics = model::diagnostics(ctx.registry);

        // *RESTART, READ would continue a previous analysis: reject it; a
        // write request only produces output and can be ignored.
        if (block.keyword == "RESTART") {
            if (block.params.count("READ")) {
                diagnostics.add(model::Severity::Error, where, "analysis",
                                "restart continuation (*RESTART, READ) is not "
                                "implemented; the model would be solved from t=0");
            } else {
                diagnostics.add(model::Severity::Info, where, "analysis",
                                "restart file output is not written");
            }
            continue;
        }

        if (kHandled.count(block.keyword)) {
            if (block.keyword == "TIE" && in_step[i]) {
                diagnostics.add(model::Severity::Error, where, "tie definition",
                                "step-level *TIE is ignored by this parser; move "
                                "the tie to model level or the constraint would "
                                "be silently missing");
            }
            continue;
        }
        if (kSilent.count(block.keyword)) continue;

        // *CONTROLS: 只有 FIELD 的收敛判据与 TIME INCREMENTATION 的 D_E 生效。
        if (block.keyword == "CONTROLS") {
            const auto pit = block.params.find("PARAMETERS");
            const std::string parameters =
                (pit != block.params.end()) ? to_upper(pit->second) : "";
            if (parameters == "FIELD" && in_step[i]) {
                continue;  // 收敛判据已在 process_step 中应用
            }
            if (parameters == "TIME INCREMENTATION" && in_step[i]) {
                diagnostics.add(model::Severity::Warning, where, "analysis control",
                                "*CONTROLS, PARAMETERS=TIME INCREMENTATION: only the "
                                "extrapolation ratio D_E (third data line, item 6) "
                                "is applied; the remaining parameters keep their "
                                "solver defaults");
                continue;
            }
            diagnostics.add(model::Severity::Warning, where, "analysis control",
                            "*CONTROLS is recognised but not applied");
            continue;
        }

        if (kPhysicsChanging.count(block.keyword)) {
            std::string detail;
            if (block.keyword == "DLOAD") {
                std::set<std::string> load_types;
                for (const auto& data : block.data_lines) {
                    auto fields = split_csv(data);
                    if (fields.size() >= 2) {
                        load_types.insert(to_upper(trim_copy(fields[1])));
                    }
                }
                detail = "load type";
                for (const auto& type : load_types) detail += " '" + type + "'";
                if (load_types.empty()) detail = "declaration";
            }
            diagnostics.add(model::Severity::Error, where, "load definition",
                            "*" + block.keyword + " " + detail +
                                " is not implemented; the load would be silently "
                                "dropped and the results would not represent the "
                                "declared model");
            continue;
        }

        if (kMaterialUnimplemented.count(block.keyword)) {
            diagnostics.add(model::Severity::Error, where, "material",
                            "*" + block.keyword + " is not implemented; the "
                            "constitutive response would silently fall back to "
                            "linear elasticity");
            continue;
        }

        if (kUnapplied.count(block.keyword)) {
            diagnostics.add(model::Severity::Warning, where, "analysis control",
                            "*" + block.keyword + " is recognised but not applied");
            continue;
        }

        if (unknown_reported.insert(block.keyword).second) {
            diagnostics.add(model::Severity::Warning, where, "unknown keyword",
                            "*" + block.keyword + " is not supported and is "
                            "ignored; verify that it does not change the solved "
                            "physics");
        }
    }
}

} // anonymous namespace

// ============================================================================
// AbaqusParser::parse - public entry point
// ============================================================================

bool AbaqusParser::parse(const std::string& filepath, DataContext& data_context) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        spdlog::error("AbaqusParser could not open file: {}", filepath);
        return false;
    }

    spdlog::info("AbaqusParser started for file: {}", filepath);
    data_context.clear();
    model::clear_diagnostics(data_context.registry);

    // Phase 1: pre-scan into keyword blocks
    auto blocks = read_blocks(file);
    file.close();
    spdlog::debug("AbaqusParser: read {} keyword blocks", blocks.size());

    ParseCtx ctx{data_context.registry};

    // Phase 2a: nodes, elements, sets, amplitudes (no cross-entity dependencies)
    for (const auto& block : blocks) {
        if (block.keyword == "NODE") {
            process_nodes(block, ctx);
        } else if (block.keyword == "ELEMENT") {
            process_elements(block, ctx);
        } else if (block.keyword == "NSET") {
            process_nset(block, ctx);
        } else if (block.keyword == "ELSET") {
            process_elset(block, ctx);
        } else if (block.keyword == "AMPLITUDE") {
            process_amplitude(block, ctx);
        } else if (block.keyword == "SECTION CONTROLS") {
            process_section_controls(block, ctx);
        }
    }

    // Phase 2b: materials (compound blocks with sub-options)
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i].keyword == "MATERIAL") {
            std::vector<AbaqusBlock> sub_blocks;
            size_t j = i + 1;
            while (j < blocks.size() && is_material_option(blocks[j].keyword)) {
                sub_blocks.push_back(blocks[j]);
                ++j;
            }
            process_material(blocks[i], sub_blocks, ctx);
            i = j - 1; // loop will increment to j
        }
    }

    // 标记 STEP..END STEP 范围内的块: read_blocks 把所有块平级存放,
    // STEP 内子块既是数组元素又是 process_step 的 sub_blocks。
    // 模型级处理 (Phase 2c) 必须跳过它们, 否则 STEP 内定义会被应用两遍。
    std::vector<bool> in_step(blocks.size(), false);
    {
        bool inside = false;
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (blocks[i].keyword == "STEP") {
                inside = true;
                in_step[i] = true;
                continue;
            }
            if (blocks[i].keyword == "END STEP") {
                in_step[i] = true;
                inside = false;
                continue;
            }
            if (inside) in_step[i] = true;
        }
    }

    // Phase 2c: solid sections and surfaces (depend on elsets and materials)
    // 模型级 *BOUNDARY (STEP 外) 也在该阶段处理: 依赖 Phase 2a 的 nodesets,
    // 且先于 Phase 2d 的 steps (STEP 内同名/后续定义可在其上叠加)。
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& block = blocks[i];
        if (block.keyword == "SOLID SECTION") {
            process_solid_section(block, ctx);
        } else if (block.keyword == "SURFACE") {
            process_surface(block, ctx);
        } else if (block.keyword == "BOUNDARY" && !in_step[i]) {
            apply_boundary_block(block, ctx);
        }
    }

    // Phase 2e: model-level *TIE (depends on Phase 2c surfaces).
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i].keyword == "TIE" && !in_step[i]) {
            process_tie(blocks[i], ctx);
        }
    }

    // Phase 2d: steps (depend on nodesets, curves)
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i].keyword == "STEP") {
            std::vector<AbaqusBlock> sub_blocks;
            size_t j = i + 1;
            while (j < blocks.size() && blocks[j].keyword != "END STEP") {
                sub_blocks.push_back(blocks[j]);
                ++j;
            }
            // j points to END STEP (or end of blocks)
            process_step(blocks[i], sub_blocks, ctx, data_context);
            i = j; // skip past END STEP
        }
    }

    // Phase 2f: classify every keyword that the parser did not consume, so a
    // declaration that changes the physics cannot be dropped silently.
    classify_unhandled_keywords(blocks, in_step, ctx);

    // Summary
    auto node_count    = data_context.registry.view<Component::Position>().size();
    auto element_count = data_context.registry.view<Component::Connectivity>().size();
    auto set_count     = data_context.registry.view<Component::SetName>().size();
    spdlog::info("AbaqusParser finished. Nodes: {}, Elements: {}, Sets: {}",
                 node_count, element_count, set_count);
    return true;
}
