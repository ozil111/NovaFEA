// system/parser_json/JsonParser.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "parser_json/JsonParser.h"
#include "components/mesh_components.h"
#include "components/material_components.h"
#include "components/property_components.h"
#include "components/simdroid_components.h"
#include "components/load_components.h"
#include "components/contact_components.h"
#include "components/analysis_component.h"
#include "ModelDiagnostics.h"
#include "prepare/PrepareAnalysis.h"
#include "element/FormulationRegistry.h"
#include "nlohmann/json.hpp"
#include <spdlog/spdlog.h>
#include <fmt/ranges.h>
#include <material/fitting/ReducedPolynomialFitter.h>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include "JsonParser.h"

using json = nlohmann::json;

namespace {

void fill_id_maps_from_registry(
    entt::registry& registry,
    std::unordered_map<int, entt::entity>& material_id_map,
    std::unordered_map<int, entt::entity>& property_id_map,
    std::unordered_map<int, entt::entity>& property_id_to_material,
    std::unordered_map<int, entt::entity>& node_id_map,
    std::unordered_map<int, entt::entity>& element_id_map,
    std::unordered_map<int, entt::entity>& nodeset_id_map,
    std::unordered_map<int, entt::entity>& eleset_id_map,
    std::unordered_map<int, entt::entity>& load_id_map,
    std::unordered_map<int, entt::entity>& boundary_id_map,
    std::unordered_map<int, entt::entity>& curve_id_map,
    std::unordered_map<int, entt::entity>& analysis_id_map
) {
    for (auto e : registry.view<Component::MaterialID>()) {
        material_id_map[registry.get<Component::MaterialID>(e).value] = e;
    }
    for (auto e : registry.view<Component::PropertyID>()) {
        property_id_map[registry.get<Component::PropertyID>(e).value] = e;
    }
    // Rebuild only parts owned by the JSON importer.
    for (auto e : registry.view<Component::Part, Component::JsonDerived>()) {
        if (!registry.all_of<Component::MaterialBinding>(e)) {
            continue;
        }
        const auto& binding = registry.get<Component::MaterialBinding>(e);
        if (!registry.valid(binding.section) || !registry.all_of<Component::PropertyID>(binding.section)) {
            continue;
        }
        int pid = registry.get<Component::PropertyID>(binding.section).value;
        if (registry.valid(binding.material)) {
            property_id_to_material[pid] = binding.material;
        }
    }
    for (auto e : registry.view<Component::NodeUid>()) {
        node_id_map[registry.get<Component::NodeUid>(e).value] = e;
    }
    for (auto e : registry.view<Component::ElementUid>()) {
        element_id_map[registry.get<Component::ElementUid>(e).value] = e;
    }
    for (auto e : registry.view<Component::NodeSetID>()) {
        nodeset_id_map[registry.get<Component::NodeSetID>(e).value] = e;
    }
    for (auto e : registry.view<Component::EleSetID>()) {
        eleset_id_map[registry.get<Component::EleSetID>(e).value] = e;
    }
    for (auto e : registry.view<Component::LoadID>()) {
        load_id_map[registry.get<Component::LoadID>(e).value] = e;
    }
    for (auto e : registry.view<Component::BoundaryID>()) {
        boundary_id_map[registry.get<Component::BoundaryID>(e).value] = e;
    }
    for (auto e : registry.view<Component::CurveID>()) {
        curve_id_map[registry.get<Component::CurveID>(e).value] = e;
    }
    for (auto e : registry.view<Component::AnalysisID>()) {
        analysis_id_map[registry.get<Component::AnalysisID>(e).value] = e;
    }
}

void destroy_json_derived_simdroid_parts(entt::registry& registry) {
    // Ownership of JsonParser-derived entities is tracked by the JsonDerived
    // tag component (not by the "Part_pid_" name prefix). Both the derived
    // Part entities and their auto-created element sets carry the tag.
    // Entities created by other parsers (e.g. AbaqusParser) never carry the
    // tag and are therefore never destroyed here.
    std::vector<entt::entity> set_entities;
    std::vector<entt::entity> part_entities;
    for (auto e : registry.view<Component::JsonDerived>()) {
        if (registry.all_of<Component::Part>(e)) {
            part_entities.push_back(e);
        } else {
            set_entities.push_back(e);
        }
    }
    for (auto set_e : set_entities) {
        registry.destroy(set_e);
    }
    for (auto part_e : part_entities) {
        registry.destroy(part_e);
    }
}

bool load_json_document(const std::string& filepath, json& out_j) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        spdlog::error("JsonParser could not open file: {}", filepath);
        return false;
    }
    try {
        out_j = json::parse(file, nullptr, true, true);
    } catch (const json::exception& e) {
        spdlog::error("JSON parsing error: {}", e.what());
        return false;
    }
    return true;
}

} // namespace

bool JsonParser::run_parse_pipeline(const json& j, DataContext& data_context, bool replace_context) {
    if (replace_context) {
        data_context.clear();
        // A full import replaces the model: previous model issues and the
        // prepared solve plan no longer describe it.
        model::clear_diagnostics(data_context.registry);
    } else {
        // Even a partially applied fragment invalidates the previous discrete problem.
        prepare::invalidate_model(data_context.registry);
    }

    auto& registry = data_context.registry;

    std::unordered_map<int, entt::entity> material_id_map;
    std::unordered_map<int, entt::entity> property_id_map;
    std::unordered_map<int, entt::entity> node_id_map;
    std::unordered_map<int, entt::entity> element_id_map;
    std::unordered_map<int, entt::entity> nodeset_id_map;
    std::unordered_map<int, entt::entity> eleset_id_map;
    std::unordered_map<int, entt::entity> load_id_map;
    std::unordered_map<int, entt::entity> boundary_id_map;
    std::unordered_map<int, entt::entity> curve_id_map;
    std::unordered_map<int, entt::entity> analysis_id_map;
    std::unordered_map<int, entt::entity> output_id_map;

    std::unordered_map<int, entt::entity> property_id_to_material;
    if (!replace_context) {
        fill_id_maps_from_registry(
            registry,
            material_id_map,
            property_id_map,
            property_id_to_material,
            node_id_map,
            element_id_map,
            nodeset_id_map,
            eleset_id_map,
            load_id_map,
            boundary_id_map,
            curve_id_map,
            analysis_id_map
        );
    }

    try {
        // Step 0: Curve (no dependencies; parsed first because material typeid 102
        // "fit" mode references test-data curves by cid)
        if (j.contains("curve")) {
            parse_curves(j, registry, curve_id_map);
        }

        // Step 1: Material (typeid 102 fit mode depends on Curve)
        if (j.contains("material")) {
            parse_materials(j, registry, material_id_map, curve_id_map);
        }

        // Step 2: Property (depends on Material)
        if (j.contains("property")) {
            parse_properties(j, registry, material_id_map, property_id_map, property_id_to_material);
        }

        // Step 3: Node (no dependencies)
        if (j.contains("mesh") && j["mesh"].contains("nodes")) {
            parse_nodes(j, registry, node_id_map);
        }

        // Step 4: Element (depends on Node, Property)
        if (j.contains("mesh") && j["mesh"].contains("elements")) {
            parse_elements(j, registry, node_id_map, property_id_map, element_id_map);
        }

        // Step 4.5: Build Part and element sets from Property (materials bound through MaterialBinding)
        if (j.contains("mesh") && j["mesh"].contains("elements")) {
            if (!replace_context) {
                destroy_json_derived_simdroid_parts(registry);
            }
            build_parts_from_properties(registry, property_id_map, property_id_to_material, element_id_map);
        }

        // Step 5: NodeSet (depends on Node)
        if (j.contains("nodeset")) {
            parse_nodesets(j, registry, node_id_map, nodeset_id_map);
        }

        // Step 6: EleSet (depends on Element)
        if (j.contains("eleset")) {
            parse_elesets(j, registry, element_id_map, eleset_id_map);
        }

        // Step 6.7: Contact (depends on EleSet)
        if (j.contains("contact")) {
            parse_contacts(j, registry, eleset_id_map);
        }

        // Step 7: Load (depends on Curve)
        if (j.contains("load")) {
            parse_loads(j, registry, load_id_map, curve_id_map);
        }

        // Step 8: Boundary (depends on Curve for optional amplitude reference)
        if (j.contains("boundary")) {
            parse_boundaries(j, registry, boundary_id_map, curve_id_map);
        }

        // Step 9: Apply Load (depends on Load, NodeSet)
        if (j.contains("load")) {
            apply_loads(j, registry, load_id_map, nodeset_id_map);
        }

        // Step 10: Apply Boundary (depends on Boundary, NodeSet)
        if (j.contains("boundary")) {
            apply_boundaries(j, registry, boundary_id_map, nodeset_id_map);
        }

        // Step 11: Parse Analysis (no dependencies, but should be parsed last)
        if (j.contains("analysis") && j["analysis"].is_array() && !j["analysis"].empty()) {
            parse_analysis(j, registry, analysis_id_map);
            // 取第一个分析配置对应的 entity 同步到DataContext
            const auto& analysis_config = j["analysis"][0];
            if (analysis_config.contains("aid") && analysis_config["aid"].is_number_integer()) {
                int first_aid = analysis_config["aid"].get<int>();
                auto it = analysis_id_map.find(first_aid);
                if (it != analysis_id_map.end()) {
                    data_context.analysis_entity = it->second;
                    spdlog::info("Analysis entity set (aid={}).", first_aid);
                }
            }
        } else {
            spdlog::debug("No 'analysis' field found, defaulting to 'static' analysis");
        }

        // Step 12: Parse Output (no dependencies, but should be parsed last)
        if (j.contains("output")) {
            parse_output(j, registry, output_id_map);
            auto it = output_id_map.find(0);
            if (it != output_id_map.end()) {
                data_context.output_entity = it->second;
                spdlog::info("Output entity set.");
            }
        }

    } catch (const std::exception& e) {
        spdlog::error("A critical parsing error occurred: {}", e.what());
        return false;
    }

    // 5. 统计并报告
    auto node_count = registry.view<Component::Position>().size();
    auto element_count = registry.view<Component::Connectivity>().size();
    spdlog::info("JsonParser {}. Materials: {}, Properties: {}, Nodes: {}, Elements: {}",
                 replace_context ? "finished (full import)" : "merge finished",
                 material_id_map.size(), property_id_map.size(), node_count, element_count);

    return true;
}

// ============================================================================
// Main JSON parse entry (full replace)
// ============================================================================
bool JsonParser::parse(const std::string& filepath, DataContext& data_context) {
    spdlog::debug("JsonParser started for file: {}", filepath);

    json j;
    if (!load_json_document(filepath, j)) {
        return false;
    }

    return run_parse_pipeline(j, data_context, true);
}

bool JsonParser::apply_fragment(const std::string& filepath, DataContext& data_context) {
    spdlog::debug("JsonParser::apply_fragment for file: {}", filepath);

    json j;
    if (!load_json_document(filepath, j)) {
        return false;
    }

    return run_parse_pipeline(j, data_context, false);
}

// ============================================================================
// Step 1: Parse Material
// ============================================================================
void JsonParser::parse_materials(
    const json& j,
    entt::registry& registry,
    std::unordered_map<int, entt::entity>& material_id_map,
    const std::unordered_map<int, entt::entity>& curve_id_map
) {
    spdlog::debug("--> Parsing Materials...");
    
    for (const auto& mat : j["material"]) {
        int mid = mat["mid"];
        int type_id = mat["typeid"];

        // 检查重重复ID
        if (material_id_map.count(mid)) {
            spdlog::warn("Duplicate material ID {}. Skipping.", mid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::MaterialID>(e, mid);
        registry.emplace<Component::MaterialName>(
            e, Component::MaterialName{"Material-" + std::to_string(mid)});

        // 根据 type_id 附加不同的参数组件
        switch (type_id) {
            case 1: { // 线弹性材料
                Component::LinearElasticParams params;
                params.rho = mat["rho"];
                params.E = mat["E"];
                params.nu = mat["nu"];
                registry.emplace<Component::LinearElasticParams>(e, params);
                registry.emplace<Component::MaterialModel>(e, Component::MaterialModel{Component::material_model_from_typeid(type_id)});
                spdlog::debug("  Created LinearElastic Material {}: E={}, nu={}", mid, params.E, params.nu);
                break;
            }
            case 104: { // Hyperfoam 直接系数 (N=1/2)
                Component::HyperfoamParams params;
                if (mat.contains("rho") && !mat["rho"].is_null()) {
                    params.rho = mat["rho"].get<double>();
                }
                std::vector<double> mu, alpha, nu;
                if (mat.contains("mu") && mat["mu"].is_array()) {
                    for (const auto& v : mat["mu"]) mu.push_back(v.get<double>());
                }
                if (mat.contains("alpha") && mat["alpha"].is_array()) {
                    for (const auto& v : mat["alpha"]) alpha.push_back(v.get<double>());
                }
                const bool has_nu = mat.contains("nu");
                if (has_nu) {
                    if (!mat["nu"].is_array()) {
                        spdlog::error("Material {}: hyperfoam nu must be an array matching mu/alpha.", mid);
                        throw std::runtime_error("Invalid hyperfoam material parameters");
                    }
                    for (const auto& v : mat["nu"]) nu.push_back(v.get<double>());
                }
                const size_t n = mu.size();
                if (n == 0 || n > 2 || alpha.size() != n ||
                    (has_nu && nu.size() != n)) {
                    spdlog::error("Material {}: hyperfoam requires matching mu/alpha arrays with N in [1,2] and optional matching nu.", mid);
                    throw std::runtime_error("Invalid hyperfoam material parameters");
                }
                params.terms.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    params.terms[i].mu = mu[i];
                    params.terms[i].alpha = alpha[i];
                    params.terms[i].nu = nu.empty() ? 0.0 : nu[i];
                }
                registry.emplace<Component::HyperfoamParams>(e, params);
                registry.emplace<Component::MaterialModel>(e, Component::MaterialModel{Component::material_model_from_typeid(type_id)});
                spdlog::debug("  Created Hyperfoam Material {}: N={}, mu1={}, alpha1={}, nu1={}",
                              mid, n, params.terms[0].mu, params.terms[0].alpha, params.terms[0].nu);
                break;
            }
            case 102: { // 减缩多项式超弹材料 (Reduced Polynomial N=1..3)
                // 拟合模式: 提供 "fit" 段时, 通过 curve cid 引用试验数据并自动拟合 C_i0/D_i
                if (mat.contains("fit") && !mat["fit"].is_null()) {
                    parse_reduced_polynomial_fit(mat, mid, registry, e, curve_id_map);
                    break;
                }
                Component::ReducedPolynomialParams params;
                if (mat.contains("rho") && !mat["rho"].is_null()) {
                    params.rho = mat["rho"].get<double>();
                }
                if (mat.contains("c_i0") && mat["c_i0"].is_array()) {
                    for (const auto& v : mat["c_i0"]) {
                        params.c_i0.push_back(v.get<double>());
                    }
                }
                if (mat.contains("d_i") && mat["d_i"].is_array()) {
                    for (const auto& v : mat["d_i"]) {
                        params.d_i.push_back(v.get<double>());
                    }
                }
                // 可选的沙漏尺度回退模量（UEL props(10:11)）
                if (mat.contains("E") && !mat["E"].is_null()) {
                    params.e_hg = mat["E"].get<double>();
                }
                if (mat.contains("nu") && !mat["nu"].is_null()) {
                    params.nu_hg = mat["nu"].get<double>();
                }
                if (params.c_i0.empty() || params.d_i.empty()
                    || params.c_i0.size() != params.d_i.size()
                    || params.c_i0.size() > 3) {
                    spdlog::error("Material {}: reduced polynomial requires matching non-empty c_i0/d_i arrays with N <= 3.", mid);
                    throw std::runtime_error("Invalid reduced polynomial material parameters");
                }
                registry.emplace<Component::ReducedPolynomialParams>(e, params);
                registry.emplace<Component::MaterialModel>(e, Component::MaterialModel{Component::material_model_from_typeid(type_id)});
                spdlog::debug("  Created ReducedPolynomial Material {}: N={}, C10={}, D1={}",
                              mid, params.c_i0.size(), params.c_i0.front(), params.d_i.front());
                break;
            }
            // 未来可以添加其他材料类型
            // case 101: { /* Polynomial */ break; }
            // case 103: { /* Ogden */ break; }
            default:
                spdlog::error("Unknown material typeid: {}. Aborting parse.", type_id);
                throw std::runtime_error("Unknown material typeid");
                break;
        }

        material_id_map[mid] = e;
    }

    spdlog::debug("<-- Materials parsed: {} entities created.", material_id_map.size());
}

// ============================================================================
// Step 1.5: Reduced Polynomial "fit" mode (typeid 102 + "fit" block)
// ============================================================================
void JsonParser::parse_reduced_polynomial_fit(
    const json& mat,
    int mid,
    entt::registry& registry,
    entt::entity material_entity,
    const std::unordered_map<int, entt::entity>& curve_id_map
) {
    spdlog::debug("--> Parsing ReducedPolynomial fit (material {})...", mid);

    const json& fit_cfg = mat.at("fit");
    const int order = fit_cfg.at("order").get<int>();
    if (order < 1 || order > 3) {
        spdlog::error("Material {}: fit order must be 1..3, got {}.", mid, order);
        throw std::runtime_error("Invalid reduced polynomial fit order");
    }

    Component::HyperelasticMode mode;
    mode.order = order;
    mode.fit_from_data = true;
    mode.nu = fit_cfg.value("nu", 0.495);

    // 解析各试验类型引用的 curve cid (接受单个整数或整数数组)
    mat102_fit::TestData data;
    struct Spec { const char* key; std::vector<entt::entity>* funcs; };
    const Spec specs[] = {
        {"uniaxial",   &mode.uniaxial_funcs},
        {"biaxial",    &mode.biaxial_funcs},
        {"planar",     &mode.planar_funcs},
        {"volumetric", &mode.volumetric_funcs},
    };

    for (const auto& spec : specs) {
        if (!fit_cfg.contains(spec.key) || fit_cfg[spec.key].is_null()) {
            continue;
        }
        std::vector<int> cids;
        if (fit_cfg[spec.key].is_number_integer()) {
            cids.push_back(fit_cfg[spec.key].get<int>());
        } else if (fit_cfg[spec.key].is_array()) {
            for (const auto& v : fit_cfg[spec.key]) {
                if (!v.is_number_integer()) {
                    spdlog::error("Material {}: fit.{} entries must be curve cids.", mid, spec.key);
                    throw std::runtime_error("Invalid reduced polynomial fit curve reference");
                }
                cids.push_back(v.get<int>());
            }
        } else {
            spdlog::error("Material {}: fit.{} must be a curve cid or cid array.", mid, spec.key);
            throw std::runtime_error("Invalid reduced polynomial fit curve reference");
        }

        for (int cid : cids) {
            auto it = curve_id_map.find(cid);
            if (it == curve_id_map.end()) {
                spdlog::error("Material {} fit.{} references undefined Curve ID {}.", mid, spec.key, cid);
                throw std::runtime_error("Reduced polynomial fit references undefined curve");
            }
            const auto& curve = registry.get<Component::Curve>(it->second);
            spec.funcs->push_back(it->second);
            if (std::strcmp(spec.key, "volumetric") == 0) {
                data.volumetric_j.insert(data.volumetric_j.end(), curve.x.begin(), curve.x.end());
                data.volumetric_pressure.insert(data.volumetric_pressure.end(),
                                                curve.y.begin(), curve.y.end());
            } else {
                auto& xs = std::strcmp(spec.key, "uniaxial") == 0 ? data.uniaxial_strain
                         : std::strcmp(spec.key, "biaxial") == 0  ? data.biaxial_strain
                                                                  : data.planar_strain;
                auto& ys = std::strcmp(spec.key, "uniaxial") == 0 ? data.uniaxial_stress
                         : std::strcmp(spec.key, "biaxial") == 0  ? data.biaxial_stress
                                                                  : data.planar_stress;
                xs.insert(xs.end(), curve.x.begin(), curve.x.end());
                ys.insert(ys.end(), curve.y.begin(), curve.y.end());
            }
        }
    }

    data.nu = mode.nu;

    mat102_fit::FitResult fit = mat102_fit::fit_reduced_polynomial(order, data);
    if (!fit.success) {
        spdlog::error("Material {}: reduced polynomial fit failed: {}", mid, fit.error);
        throw std::runtime_error("Reduced polynomial fit failed: " + fit.error);
    }
    if (!fit.warning.empty()) {
        spdlog::warn("Material {}: {}", mid, fit.warning);
    }

    Component::ReducedPolynomialParams params;
    params.c_i0 = fit.c_i0;
    params.d_i = fit.d_i;
    if (mat.contains("rho") && !mat["rho"].is_null()) {
        params.rho = mat["rho"].get<double>();
    }

    registry.emplace<Component::ReducedPolynomialParams>(material_entity, params);
    registry.emplace<Component::MaterialModel>(
        material_entity, Component::MaterialModel{Component::material_model_from_typeid(102)});
    registry.emplace<Component::HyperelasticMode>(material_entity, std::move(mode));

    spdlog::info("Material {}: fitted Reduced Polynomial N={}, C_i0=[{}], D_i=[{}], RMS rel. error={:.3e}",
                 mid, order,
                 fmt::join(params.c_i0, ", "), fmt::join(params.d_i, ", "),
                 fit.rms_relative_error);
}

// ============================================================================
// Step 2: Parse Property
// ============================================================================
void JsonParser::parse_properties(
    const json& j,
    entt::registry& registry,
    const std::unordered_map<int, entt::entity>& material_id_map,
    std::unordered_map<int, entt::entity>& property_id_map,
    std::unordered_map<int, entt::entity>& property_id_to_material
) {
    spdlog::debug("--> Parsing Properties...");

    for (const auto& prop : j["property"]) {
        int pid = prop["pid"];
        int mid = prop["mid"];
        int type_id = prop["typeid"];

        // 检查重重复ID
        if (property_id_map.count(pid)) {
            spdlog::warn("Duplicate property ID {}. Skipping.", pid);
            continue;
        }

        // 检查引用的 Material 是否存在
        auto mat_it = material_id_map.find(mid);
        if (mat_it == material_id_map.end()) {
            spdlog::error("Property {} references undefined Material ID {}. Skipping.", pid, mid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::PropertyID>(e, pid);

        // 根据 type_id 附加不同的属性组件
        switch (type_id) {
            case 1: { // 固体单元属性
                registry.emplace<Component::SolidProperty>(e, type_id);
                int npts = prop.value("integration_network", 1);
                registry.emplace<Component::IntegrationPoints>(e, npts);
                std::string hg = prop.value("hourglass_control", "");
                registry.emplace<Component::HourglassControl>(e, hg);

                // The reduced Hex8 kernels always use the enhanced assumed
                // strain (EAS) stabilisation. Other requested modes are stored
                // for export but have no effect on the solution: say so
                // instead of letting the declaration look honoured.
                std::string hg_key = hg;
                std::transform(hg_key.begin(), hg_key.end(), hg_key.begin(),
                               [](unsigned char c) { return std::tolower(c); });
                if (!hg_key.empty() && hg_key != "null" && hg_key != "enhanced" &&
                    hg_key != "eas") {
                    model::diagnostics(registry).add(
                        model::Severity::Warning,
                        "jsonc:property.pid=" + std::to_string(pid) + ".hourglass_control",
                        "property " + std::to_string(pid),
                        "hourglass mode '" + hg +
                            "' is recognised but not applied; the C3D8R kernel "
                            "uses enhanced assumed strain");
                }

                // Optional explicit formulation identity. When absent, the
                // element keeps the legacy interpretation derived from
                // integration_network (C3D8R for 1 point, C3D8 otherwise).
                if (prop.contains("formulation") && prop["formulation"].is_string()) {
                    const std::string raw = prop["formulation"].get<std::string>();
                    const std::string source =
                        "jsonc:property.pid=" + std::to_string(pid) + ".formulation";
                    std::string canonical;
                    std::string unsupported_reason;
                    if (const auto* def = formulation::find_by_abaqus_type(raw)) {
                        canonical = def->name;
                        if (!formulation::integration_rule_compatible(*def, npts)) {
                            model::diagnostics(registry).add(
                                model::Severity::Error, source, "property " + std::to_string(pid),
                                "formulation '" + raw + "' declares a different "
                                "integration rule than integration_network=" +
                                    std::to_string(npts));
                        }
                    } else if (const auto* def =
                                   formulation::find_by_simdroid_formulation(raw)) {
                        canonical = def->name;
                        if (!formulation::integration_rule_compatible(*def, npts)) {
                            model::diagnostics(registry).add(
                                model::Severity::Error, source, "property " + std::to_string(pid),
                                "formulation '" + raw + "' declares a different "
                                "integration rule than integration_network=" +
                                    std::to_string(npts));
                        }
                    } else if (formulation::recognized_unsupported(raw, &unsupported_reason)) {
                        // Keep the identity so preparation can reject it by name
                        // instead of substituting a neighbouring formulation.
                        canonical = raw;
                        std::transform(canonical.begin(), canonical.end(), canonical.begin(),
                                       [](unsigned char c) { return std::toupper(c); });
                    } else {
                        model::diagnostics(registry).add(
                            model::Severity::Error, source, "property " + std::to_string(pid),
                            "unknown formulation '" + raw +
                                "'; supported solid formulations: C3D8, C3D8I, C3D8R, "
                                "C3D4, C3D10, C3D20");
                        canonical = raw;
                    }
                    Component::SolidFormulation solid_formulation;
                    solid_formulation.name = canonical;
                    solid_formulation.source = source;
                    registry.emplace<Component::SolidFormulation>(
                        e, std::move(solid_formulation));
                }

                // Optional large-deformation kinematic preference. It follows
                // the property (a material can be referenced by several
                // properties) and is resolved by preparation with the formula,
                // analysis and bound material. Absent means Auto; an explicit
                // value is preserved for JSON round-trip even when it equals
                // the runtime default.
                if (prop.contains("kinematic_formulation")) {
                    const std::string source =
                        "jsonc:property.pid=" + std::to_string(pid) +
                        ".kinematic_formulation";
                    std::string raw;
                    if (!prop["kinematic_formulation"].is_string()) {
                        model::diagnostics(registry).add(
                            model::Severity::Error, source,
                            "property " + std::to_string(pid),
                            "kinematic_formulation must be a string "
                            "(Auto, UL or TL)");
                    } else {
                        raw = prop["kinematic_formulation"].get<std::string>();
                        formulation::KinematicFormulation value =
                            formulation::KinematicFormulation::Auto;
                        Component::SolidKinematicFormulation declared;
                        declared.source = source;
                        if (formulation::parse_kinematic_formulation(raw, &value)) {
                            declared.value =
                                formulation::kinematic_formulation_name(value);
                        } else {
                            declared.value = raw;
                            model::diagnostics(registry).add(
                                model::Severity::Error, source,
                                "property " + std::to_string(pid),
                                "unknown kinematic_formulation '" + raw +
                                    "'; supported values: Auto, UL, TL");
                        }
                        registry.emplace<Component::SolidKinematicFormulation>(
                            e, std::move(declared));
                    }
                }

                spdlog::debug("  Created SolidProperty {}: integration={}, hourglass={}",
                              pid, npts, hg);
                break;
            }
            // 未来可以添加其他属性类型
            // case 2: { /* Shell Property */ break; }
            default:
                spdlog::error("Unknown property typeid: {}. Aborting parse.", type_id);
                throw std::runtime_error("Unknown property typeid");
                break;
        }

        // 材料通过 MaterialBinding 绑定，此处仅记录 pid -> material 供后续创建 Part 使用
        property_id_to_material[pid] = mat_it->second;

        property_id_map[pid] = e;
    }

    spdlog::debug("<-- Properties parsed: {} entities created.", property_id_map.size());
}

// ============================================================================
// Step 3: Parse Node
// ============================================================================
void JsonParser::parse_nodes(
    const json& j,
    entt::registry& registry,
    std::unordered_map<int, entt::entity>& node_id_map
) {
    spdlog::debug("--> Parsing Nodes...");

    for (const auto& node : j["mesh"]["nodes"]) {
        int nid = node["nid"];

        // 检查重�?ID
        if (node_id_map.count(nid)) {
            spdlog::warn("Duplicate node ID {}. Skipping.", nid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::NodeUid>(e, nid);
        
        Component::Position pos;
        pos.x = node["x"];
        pos.y = node["y"];
        pos.z = node["z"];
        registry.emplace<Component::Position>(e, pos);
        // 输入坐标快照: 准备阶段的参考几何修正 (如 Tie ADJUST) 不会改写它。
        registry.emplace<Component::InputPosition>(e, pos.x, pos.y, pos.z);

        node_id_map[nid] = e;
    }

    spdlog::debug("<-- Nodes parsed: {} entities created.", node_id_map.size());
}

// ============================================================================
// Step 4: Parse Element
// ============================================================================
void JsonParser::parse_elements(
    const json& j,
    entt::registry& registry,
    const std::unordered_map<int, entt::entity>& node_id_map,
    const std::unordered_map<int, entt::entity>& property_id_map,
    std::unordered_map<int, entt::entity>& element_id_map
) {
    spdlog::debug("--> Parsing Elements...");

    for (const auto& elem : j["mesh"]["elements"]) {
        int eid = elem["eid"];
        int etype = elem["etype"];
        int pid = elem["pid"];

        // 检查重复?ID
        if (element_id_map.count(eid)) {
            spdlog::warn("Duplicate element ID {}. Skipping.", eid);
            continue;
        }

        // 检查引用的 Property 是否存在
        auto prop_it = property_id_map.find(pid);
        if (prop_it == property_id_map.end()) {
            spdlog::error("Element {} references undefined Property ID {}. Skipping.", eid, pid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::ElementUid>(e, eid);
        registry.emplace<Component::ElementType>(e, etype);

        // Formulation identity (P1/P6): explicit property declaration when
        // present, otherwise the legacy interpretation of integration_network.
        // Unknown topology ids are rejected here; recognised-but-unsupported
        // formulations keep their name for the preparation-stage rejection.
        const entt::entity prop_entity = prop_it->second;
        int npts = 1;
        if (registry.all_of<Component::IntegrationPoints>(prop_entity)) {
            npts = registry.get<Component::IntegrationPoints>(prop_entity).value;
        }
        Component::ElementFormulation element_formulation;
        element_formulation.integration_points = npts;
        if (registry.all_of<Component::SolidFormulation>(prop_entity)) {
            const auto& declared = registry.get<Component::SolidFormulation>(prop_entity);
            element_formulation.name = declared.name;
            element_formulation.source = declared.source;
            element_formulation.derived_legacy = false;
        } else {
            std::string derive_why;
            formulation::derive_legacy(etype, npts, &element_formulation.name, &derive_why);
            element_formulation.source =
                "jsonc:etype=" + std::to_string(etype) +
                ",integration_network=" + std::to_string(npts);
            element_formulation.derived_legacy = true;
            if (element_formulation.name.empty()) {
                model::diagnostics(registry).add(
                    model::Severity::Error,
                    "jsonc:mesh.elements.eid=" + std::to_string(eid) + ".etype",
                    "element " + std::to_string(eid),
                    derive_why.empty() ? "unknown element type id " + std::to_string(etype)
                                       : derive_why);
                registry.destroy(e);
                continue;
            }
        }
        registry.emplace<Component::ElementFormulation>(e, std::move(element_formulation));

        // 建立连接
        auto& conn = registry.emplace<Component::Connectivity>(e);
        for (int nid : elem["nids"]) {
            auto node_it = node_id_map.find(nid);
            if (node_it == node_id_map.end()) {
                spdlog::error("Element {} references undefined Node ID {}.", eid, nid);
                throw std::runtime_error("Element references undefined node");
            }
            conn.nodes.push_back(node_it->second);
        }

        // 建立Property 的引用（核心！）
        registry.emplace<Component::PropertyRef>(e, prop_it->second);

        element_id_map[eid] = e;
    }

    spdlog::debug("<-- Elements parsed: {} entities created.", element_id_map.size());
}

// ============================================================================
// Step 4.5: Build Part and element sets from Property
// ============================================================================
void JsonParser::build_parts_from_properties(
    entt::registry& registry,
    const std::unordered_map<int, entt::entity>& property_id_map,
    const std::unordered_map<int, entt::entity>& property_id_to_material,
    const std::unordered_map<int, entt::entity>& element_id_map
) {
    spdlog::debug("--> Building Part from properties...");

    for (const auto& [pid, section_entity] : property_id_map) {
        auto mat_it = property_id_to_material.find(pid);
        if (mat_it == property_id_to_material.end()) {
            continue;
        }
        entt::entity material_entity = mat_it->second;

        // 收集使用pid 的所有单元
        std::vector<entt::entity> members;
        for (const auto& [eid, element_entity] : element_id_map) {
            if (!registry.all_of<Component::PropertyRef>(element_entity)) {
                continue;
            }
            entt::entity prop_entity = registry.get<Component::PropertyRef>(element_entity).property_entity;
            if (!registry.all_of<Component::PropertyID>(prop_entity)) {
                continue;
            }
            if (registry.get<Component::PropertyID>(prop_entity).value == pid) {
                members.push_back(element_entity);
            }
        }

        if (members.empty()) {
            continue;
        }

        // 创建单元
        entt::entity ele_set_entity = registry.create();
        registry.emplace<Component::SetName>(ele_set_entity, "Part_pid_" + std::to_string(pid));
        registry.emplace<Component::JsonDerived>(ele_set_entity);
        auto& set_members = registry.emplace<Component::ElementSetMembers>(ele_set_entity);
        set_members.members = std::move(members);

        // 创建 Part（绑定几何/截面/材料）
        entt::entity part_entity = registry.create();
        Component::Part part;
        part.name = "Part_pid_" + std::to_string(pid);
        part.element_set = ele_set_entity;
        registry.emplace<Component::Part>(part_entity, std::move(part));
        Component::MaterialBinding binding;
        binding.material = material_entity;
        binding.section = section_entity;
        registry.emplace<Component::MaterialBinding>(part_entity, std::move(binding));
        registry.emplace<Component::JsonDerived>(part_entity);
    }

    spdlog::debug("<-- Part build done.");
}

// ============================================================================
// Step 5: Parse NodeSet
// ============================================================================
void JsonParser::parse_nodesets(
    const json& j,
    entt::registry& registry,
    const std::unordered_map<int, entt::entity>& node_id_map,
    std::unordered_map<int, entt::entity>& nodeset_id_map
) {
    spdlog::debug("--> Parsing NodeSets...");

    for (const auto& nset : j["nodeset"]) {
        int nsid = nset["nsid"];
        std::string name = nset.value("name", "nodeset_" + std::to_string(nsid));

        // 检查重�?ID
        if (nodeset_id_map.count(nsid)) {
            spdlog::warn("Duplicate nodeset ID {}. Skipping.", nsid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::NodeSetID>(e, nsid);
        registry.emplace<Component::SetName>(e, name);

        // 建立 NodeSetMembers，按节点实体去重，保持首次出现的顺序。
        auto& members = registry.emplace<Component::NodeSetMembers>(e);
        std::unordered_set<entt::entity> unique_members;
        for (int nid : nset["nids"]) {
            auto node_it = node_id_map.find(nid);
            if (node_it == node_id_map.end()) {
                spdlog::warn("NodeSet '{}' references undefined Node ID {}.", name, nid);
                continue;
            }
            if (unique_members.insert(node_it->second).second) {
                members.members.push_back(node_it->second);
            }
        }

        nodeset_id_map[nsid] = e;
        spdlog::debug("  Created NodeSet '{}' with {} members.", name, members.members.size());
    }

    spdlog::debug("<-- NodeSets parsed: {} entities created.", nodeset_id_map.size());
}

// ============================================================================
// Step 6: Parse EleSet
// ============================================================================
void JsonParser::parse_elesets(
    const json& j,
    entt::registry& registry,
    const std::unordered_map<int, entt::entity>& element_id_map,
    std::unordered_map<int, entt::entity>& eleset_id_map
) {
    spdlog::debug("--> Parsing EleSets...");

    for (const auto& eset : j["eleset"]) {
        int esid = eset["esid"];
        std::string name = eset.value("name", "eleset_" + std::to_string(esid));

        // 检查重�?ID
        if (eleset_id_map.count(esid)) {
            spdlog::warn("Duplicate eleset ID {}. Skipping.", esid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::EleSetID>(e, esid);
        registry.emplace<Component::SetName>(e, name);

        // 建立 ElementSetMembers
        auto& members = registry.emplace<Component::ElementSetMembers>(e);
        for (int eid : eset["eids"]) {
            auto elem_it = element_id_map.find(eid);
            if (elem_it == element_id_map.end()) {
                spdlog::warn("EleSet '{}' references undefined Element ID {}.", name, eid);
                continue;
            }
            members.members.push_back(elem_it->second);
        }

        eleset_id_map[esid] = e;
        spdlog::debug("  Created EleSet '{}' with {} members.", name, members.members.size());
    }

    spdlog::debug("<-- EleSets parsed: {} entities created.", eleset_id_map.size());
}

// ============================================================================
// Step 6.5: Parse Curve (curve definitions)
// ============================================================================
void JsonParser::parse_curves(
    const json& j,
    entt::registry& registry,
    std::unordered_map<int, entt::entity>& curve_id_map
) {
    spdlog::debug("--> Parsing Curves...");

    for (const auto& curve : j["curve"]) {
        int cid = curve["cid"];
        std::string type = curve["type"];

        // 检查重复ID
        if (curve_id_map.count(cid)) {
            spdlog::warn("Duplicate curve ID {}. Skipping.", cid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::CurveID>(e, cid);

        Component::Curve curve_data;
        curve_data.type = type;
        
        // 解析x和y数组
        if (curve.contains("x") && curve["x"].is_array()) {
            for (const auto& x_val : curve["x"]) {
                curve_data.x.push_back(x_val.get<double>());
            }
        }
        if (curve.contains("y") && curve["y"].is_array()) {
            for (const auto& y_val : curve["y"]) {
                curve_data.y.push_back(y_val.get<double>());
            }
        }

        // 验证数组长度 (periodic 曲线把参数打包在 x 中, y 为空)
        if (type == "periodic") {
            if (curve_data.x.size() < 4 || (curve_data.x.size() - 4) % 2 != 0) {
                spdlog::warn("Periodic curve {} has malformed parameters. Skipping.", cid);
                registry.destroy(e);
                continue;
            }
        } else if (curve_data.x.size() != curve_data.y.size()) {
            spdlog::warn("Curve {} has mismatched x/y array sizes. Skipping.", cid);
            registry.destroy(e);
            continue;
        } else if (curve_data.x.empty()) {
            spdlog::warn("Curve {} has empty data. Skipping.", cid);
            registry.destroy(e);
            continue;
        }

        registry.emplace<Component::Curve>(e, curve_data);
        curve_id_map[cid] = e;
        spdlog::debug("  Created Curve {}: type={}, points={}", 
                      cid, type, curve_data.x.size());
    }

    spdlog::debug("<-- Curves parsed: {} entities created.", curve_id_map.size());
}

// ============================================================================
// Step 6.7: Parse Contact (general contact definitions)
// ============================================================================
void JsonParser::parse_contacts(
    const json& j,
    entt::registry& registry,
    const std::unordered_map<int, entt::entity>& eleset_id_map
) {
    spdlog::debug("--> Parsing Contacts...");

    const json& contact_array = j["contact"];
    if (!contact_array.is_array()) {
        throw std::runtime_error("'contact' must be an array of contact definitions");
    }

    // Bookkeeping for the tie x general x mortar overlap check (after all contacts parsed)
    struct TieRecord { int ctid; entt::entity slave; entt::entity master; };
    struct GeneralRecord { int ctid; std::vector<entt::entity> surfaces; };
    struct MortarRecord { int ctid; entt::entity slave; entt::entity master; };
    std::vector<TieRecord> tie_records;
    std::vector<GeneralRecord> general_records;
    std::vector<MortarRecord> mortar_records;

    // Resolve one integer esid field to an EleSet entity (throws on error)
    auto resolve_eleset = [&](const json& contact, int ctid,
                              const char* field) -> entt::entity {
        if (!contact.contains(field) || !contact[field].is_number_integer()) {
            throw std::runtime_error(
                "Contact " + std::to_string(ctid) +
                " requires an integer '" + field + "' EleSet ID");
        }
        const int esid = contact[field].get<int>();
        auto it = eleset_id_map.find(esid);
        if (it == eleset_id_map.end()) {
            throw std::runtime_error(
                "Contact " + std::to_string(ctid) + " field '" + field +
                "' references undefined EleSet ID " + std::to_string(esid));
        }
        return it->second;
    };

    // Shared stiffness_scale parsing (both types; positive, default 1.0)
    auto parse_stiffness_scale = [&](const json& contact, int ctid) -> double {
        if (!contact.contains("stiffness_scale")) {
            return 1.0;
        }
        if (contact["stiffness_scale"].is_number() &&
            contact["stiffness_scale"].get<double>() > 0.0) {
            return contact["stiffness_scale"].get<double>();
        }
        spdlog::warn("Contact {} has invalid stiffness_scale; using default 1.0.",
                     ctid);
        return 1.0;
    };

    for (const auto& contact : contact_array) {
        // ctid: required integer ID
        if (!contact.contains("ctid") || !contact["ctid"].is_number_integer()) {
            throw std::runtime_error("Contact definition missing required integer field 'ctid'");
        }
        const int ctid = contact["ctid"].get<int>();

        // Duplicate ID: warn and skip (consistent with other entity types)
        if (std::any_of(registry.view<Component::ContactID>().begin(),
                        registry.view<Component::ContactID>().end(),
                        [&](entt::entity e) {
                            return registry.get<Component::ContactID>(e).value == ctid;
                        })) {
            spdlog::warn("Duplicate contact ID {}. Skipping.", ctid);
            continue;
        }

        // type: "general" (penalty general contact) or "tie" (bonded contact)
        const std::string type = contact.value("type", "general");

        // self_contact: parsed but not supported in phase 1
        if (contact.value("self_contact", false)) {
            spdlog::warn("Contact {} requests self_contact, which is not supported "
                         "yet. Skipping.", ctid);
            continue;
        }

        // ---- type "tie": bonded contact with explicitly named slave/master ----
        if (type == "tie") {
            Component::ContactTie tie;
            // Constraint type and application method are separate concepts:
            // "tie_type" selects the discrete constraint (default
            // surface-to-surface), "method" how it is imposed.
            if (contact.contains("tie_type")) {
                if (!contact["tie_type"].is_string()) {
                    throw std::runtime_error("Tie 'tie_type' must be a string");
                }
                const std::string tie_type = contact["tie_type"].get<std::string>();
                if (tie_type == "node_to_surface") {
                    tie.type = Component::TieType::NodeToSurface;
                } else if (tie_type != "surface_to_surface") {
                    throw std::runtime_error("Unknown tie type: " + tie_type);
                }
            }
            // Node-based secondary surface: an explicit node list; the
            // secondary EleSet is then optional.
            if (contact.contains("slave_nodes")) {
                const auto& input = contact["slave_nodes"];
                if (!input.is_array() || input.empty()) {
                    throw std::runtime_error(
                        "Tie 'slave_nodes' must be a nonempty array of node IDs");
                }
                std::unordered_map<int, entt::entity> nodes;
                for (auto n : registry.view<Component::NodeUid>()) {
                    nodes.emplace(registry.get<Component::NodeUid>(n).value, n);
                }
                std::unordered_set<entt::entity> seen;
                for (const auto& item : input) {
                    if (!item.is_number_integer()) {
                        throw std::runtime_error("Invalid tie 'slave_nodes' entry");
                    }
                    const auto it = nodes.find(item.get<int>());
                    if (it == nodes.end()) {
                        throw std::runtime_error(
                            "Tie 'slave_nodes' references an unknown node");
                    }
                    if (seen.insert(it->second).second) {
                        tie.slave_nodes.push_back(it->second);
                    }
                }
            }
            if (tie.slave_nodes.empty() || contact.contains("slave")) {
                tie.slave_eleset = resolve_eleset(contact, ctid, "slave");
            }
            tie.master_eleset = resolve_eleset(contact, ctid, "master");
            auto parse_faces = [&](const char* field, entt::entity set,
                                   std::vector<std::pair<entt::entity, int>>& faces) {
                if (!contact.contains(field)) return;
                if (set == entt::null) {
                    throw std::runtime_error(std::string("Tie '") + field +
                                             "' requires the matching EleSet");
                }
                const auto& input = contact[field];
                if (!input.is_array() || input.empty()) {
                    throw std::runtime_error(std::string("Tie '") + field +
                                             "' must be a nonempty array of [element, face]");
                }
                std::unordered_map<int, entt::entity> elements;
                for (auto e : registry.get<Component::ElementSetMembers>(set).members) {
                    elements.emplace(registry.get<Component::ElementUid>(e).value, e);
                }
                for (const auto& item : input) {
                    if (!item.is_array() || item.size() != 2 ||
                        !item[0].is_number_integer() || !item[1].is_number_integer()) {
                        throw std::runtime_error(std::string("Invalid tie '") + field + "' entry");
                    }
                    const auto it = elements.find(item[0].get<int>());
                    if (it == elements.end()) {
                        throw std::runtime_error(std::string("Tie '") + field +
                                                 "' element is not in its EleSet");
                    }
                    const int type = registry.get<Component::ElementType>(it->second).type_id;
                    const int count = (type == 308 || type == 320) ? 6 :
                                      (type == 304 || type == 310) ? 4 :
                                      type == 306 ? 5 : 0;
                    const int face_id = item[1].get<int>();
                    if (face_id < 1 || face_id > count) {
                        throw std::runtime_error(std::string("Tie '") + field +
                                                 "' has an unsupported element/face");
                    }
                    const auto face = std::make_pair(it->second, face_id);
                    if (std::find(faces.begin(), faces.end(), face) == faces.end()) {
                        faces.push_back(face);
                    }
                }
            };
            parse_faces("slave_faces", tie.slave_eleset, tie.slave_faces);
            parse_faces("master_faces", tie.master_eleset, tie.master_faces);
            if (tie.slave_eleset != entt::null &&
                tie.slave_eleset == tie.master_eleset &&
                (tie.slave_faces.empty() || tie.master_faces.empty())) {
                throw std::runtime_error(
                    "Contact " + std::to_string(ctid) +
                    " (tie): same EleSet requires explicit slave_faces and master_faces");
            }
            for (const auto& face : tie.slave_faces) {
                if (std::find(tie.master_faces.begin(), tie.master_faces.end(), face) !=
                    tie.master_faces.end()) {
                    throw std::runtime_error("Tie slave and master surfaces share a face");
                }
            }
            tie.stiffness_scale = parse_stiffness_scale(contact, ctid);
            if (contact.contains("position_tolerance")) {
                if (contact["position_tolerance"].is_number() &&
                    contact["position_tolerance"].get<double>() >= 0.0) {
                    tie.position_tolerance = contact["position_tolerance"].get<double>();
                } else {
                    spdlog::warn("Contact {} has invalid position_tolerance; "
                                 "using solver default.", ctid);
                }
            }
            // method: "penalty" (default, legacy position-adjusted N2S) or
            // "elimination" (exact DOF elimination; legacy alias "mortar").
            if (contact.contains("method")) {
                if (contact["method"].is_string()) {
                    const std::string method = contact["method"].get<std::string>();
                    if (method == "elimination" || method == "mortar") {
                        tie.method = Component::TieMethod::Elimination;
                    } else if (method != "penalty") {
                        spdlog::warn("Contact {} has unknown method '{}'; "
                                     "using 'penalty'.", ctid, method);
                    }
                } else {
                    spdlog::warn("Contact {} has non-string method; "
                                 "using 'penalty'.", ctid);
                }
            }
            if (contact.contains("integration")) {
                if (!contact["integration"].is_string()) {
                    throw std::runtime_error("Tie integration must be a string");
                }
                tie.tie_integration = contact["integration"].get<std::string>();
                if (tie.tie_integration != "overlap" && tie.tie_integration != "equal_weight") {
                    throw std::runtime_error("Unknown tie integration: " + tie.tie_integration);
                }
            }
            // adjust: slave-node relocation (Puso 2004 Eq. 26, Abaqus *TIE
            // ADJUST). Default true (the Abaqus default); consumed by the
            // mortar path only.
            if (contact.contains("adjust")) {
                if (contact["adjust"].is_boolean()) {
                    tie.adjust = contact["adjust"].get<bool>();
                } else {
                    spdlog::warn("Contact {} has non-boolean adjust; "
                                 "using YES.", ctid);
                }
            }

            entt::entity e = registry.create();
            registry.emplace<Component::ContactID>(e, ctid);
            registry.emplace<Component::ContactTie>(e, tie);
            tie_records.push_back({ctid, tie.slave_eleset, tie.master_eleset});
            spdlog::debug("  Created Contact {} (tie): slave/master elesets, "
                          "position_tolerance={}, stiffness_scale={}",
                          ctid, tie.position_tolerance, tie.stiffness_scale);
            continue;
        }

        // ---- type "mortar": Puso-Laursen mortar segment-to-segment contact ----
        if (type == "mortar") {
            Component::ContactMortar mortar;
            mortar.slave_eleset = resolve_eleset(contact, ctid, "slave");
            mortar.master_eleset = resolve_eleset(contact, ctid, "master");
            if (mortar.slave_eleset == mortar.master_eleset) {
                throw std::runtime_error(
                    "Contact " + std::to_string(ctid) +
                    " (mortar): 'slave' (non-mortar) and 'master' (mortar) "
                    "must reference different EleSets");
            }
            mortar.stiffness_scale = parse_stiffness_scale(contact, ctid);
            if (contact.contains("normal_behavior")) {
                if (contact["normal_behavior"].is_string()) {
                    const std::string behavior =
                        contact["normal_behavior"].get<std::string>();
                    if (behavior == "penalty") {
                        mortar.augmented_lagrange = false;
                    } else if (behavior == "augmented_lagrange") {
                        mortar.augmented_lagrange = true;
                    } else {
                        spdlog::warn("Contact {} has unknown normal_behavior "
                                     "{}; using 'penalty'.", ctid, behavior);
                    }
                } else {
                    spdlog::warn("Contact {} has non-string normal_behavior; "
                                 "using 'penalty'.", ctid);
                }
            }
            if (contact.contains("friction")) {
                spdlog::warn("Contact {} (mortar): friction is not part of the "
                             "mortar segment-to-segment formulation and is "
                             "ignored.", ctid);
            }

            entt::entity e = registry.create();
            registry.emplace<Component::ContactID>(e, ctid);
            registry.emplace<Component::ContactMortar>(e, mortar);
            mortar_records.push_back(
                {ctid, mortar.slave_eleset, mortar.master_eleset});
            spdlog::debug("  Created Contact {} (mortar): non-mortar/mortar "
                          "elesets, stiffness_scale={}, normal_behavior={}",
                          ctid, mortar.stiffness_scale,
                          mortar.augmented_lagrange ? "augmented_lagrange"
                                                    : "penalty");
            continue;
        }

        // ---- type "general": frictionless penalty general contact ----
        if (type != "general") {
            spdlog::warn("Contact {} has type '{}', which is not supported yet "
                         "(only 'general' and 'tie'). Skipping.", ctid, type);
            continue;
        }

        // surfaces: required, non-empty list of esid
        if (!contact.contains("surfaces") || !contact["surfaces"].is_array() ||
            contact["surfaces"].empty()) {
            throw std::runtime_error(
                "Contact " + std::to_string(ctid) +
                " requires a non-empty 'surfaces' array of EleSet IDs (esid)");
        }

        Component::ContactGeneral general;
        general.stiffness_scale = parse_stiffness_scale(contact, ctid);

        // Resolve surface esids to EleSet entities (dedup, keep first occurrence)
        for (const auto& esid_val : contact["surfaces"]) {
            if (!esid_val.is_number_integer()) {
                throw std::runtime_error(
                    "Contact " + std::to_string(ctid) +
                    " has a non-integer entry in 'surfaces'");
            }
            const int esid = esid_val.get<int>();
            auto it = eleset_id_map.find(esid);
            if (it == eleset_id_map.end()) {
                throw std::runtime_error(
                    "Contact " + std::to_string(ctid) +
                    " references undefined EleSet ID " + std::to_string(esid));
            }
            if (std::find(general.surface_elesets.begin(),
                          general.surface_elesets.end(),
                          it->second) == general.surface_elesets.end()) {
                general.surface_elesets.push_back(it->second);
            }
        }

        // exclude: optional list of [esid_a, esid_b] pairs
        if (contact.contains("exclude")) {
            const json& exclude = contact["exclude"];
            if (!exclude.is_array()) {
                throw std::runtime_error(
                    "Contact " + std::to_string(ctid) +
                    " field 'exclude' must be an array of [esid, esid] pairs");
            }
            for (const auto& pair : exclude) {
                if (!pair.is_array() || pair.size() != 2 ||
                    !pair[0].is_number_integer() || !pair[1].is_number_integer()) {
                    throw std::runtime_error(
                        "Contact " + std::to_string(ctid) +
                        " has a malformed 'exclude' entry (expected [esid, esid])");
                }
                const int esid_a = pair[0].get<int>();
                const int esid_b = pair[1].get<int>();
                auto it_a = eleset_id_map.find(esid_a);
                auto it_b = eleset_id_map.find(esid_b);
                if (it_a == eleset_id_map.end() || it_b == eleset_id_map.end()) {
                    throw std::runtime_error(
                        "Contact " + std::to_string(ctid) +
                        " 'exclude' references undefined EleSet ID ([" +
                        std::to_string(esid_a) + ", " + std::to_string(esid_b) + "])");
                }
                // Normalize pair order and dedup
                auto lo = std::min(it_a->second, it_b->second);
                auto hi = std::max(it_a->second, it_b->second);
                std::pair<entt::entity, entt::entity> key{lo, hi};
                if (std::find(general.exclusions.begin(),
                              general.exclusions.end(), key) == general.exclusions.end()) {
                    general.exclusions.push_back(key);
                }
            }
        }

        // friction: optional Coulomb friction parameter block (implicit path)
        if (contact.contains("friction")) {
            const json& friction = contact["friction"];
            if (!friction.is_object()) {
                throw std::runtime_error(
                    "Contact " + std::to_string(ctid) +
                    " field 'friction' must be an object "
                    "{coefficient, shear_stiffness_scale}");
            }
            if (friction.contains("coefficient")) {
                if (friction["coefficient"].is_number()) {
                    const double mu = friction["coefficient"].get<double>();
                    if (mu >= 0.0) {
                        general.friction_coefficient = mu;
                    } else {
                        spdlog::warn("Contact {} has negative friction "
                                     "coefficient {}; using 0 (frictionless).",
                                     ctid, mu);
                    }
                } else {
                    spdlog::warn("Contact {} has non-numeric friction "
                                 "coefficient; using 0 (frictionless).", ctid);
                }
            }
            if (friction.contains("shear_stiffness_scale")) {
                if (friction["shear_stiffness_scale"].is_number() &&
                    friction["shear_stiffness_scale"].get<double>() > 0.0) {
                    general.shear_stiffness_scale =
                        friction["shear_stiffness_scale"].get<double>();
                } else {
                    spdlog::warn("Contact {} has invalid friction "
                                 "shear_stiffness_scale; using default 1.0.",
                                 ctid);
                }
            }
        }

        // normal_behavior: optional normal constraint method
        // ("penalty", default, or "augmented_lagrange")
        if (contact.contains("normal_behavior")) {
            if (contact["normal_behavior"].is_string()) {
                const std::string behavior = contact["normal_behavior"].get<std::string>();
                if (behavior == "penalty") {
                    general.augmented_lagrange = false;
                } else if (behavior == "augmented_lagrange") {
                    general.augmented_lagrange = true;
                } else {
                    spdlog::warn("Contact {} has unknown normal_behavior '{}'; "
                                 "using 'penalty'.", ctid, behavior);
                }
            } else {
                spdlog::warn("Contact {} has non-string normal_behavior; "
                             "using 'penalty'.", ctid);
            }
        }

        entt::entity e = registry.create();
        registry.emplace<Component::ContactID>(e, ctid);
        registry.emplace<Component::ContactGeneral>(e, std::move(general));
        general_records.push_back(
            {ctid, registry.get<Component::ContactGeneral>(e).surface_elesets});
        spdlog::debug("  Created Contact {}: {} surface(s), {} exclusion(s), stiffness_scale={}, "
                      "mu={}, normal_behavior={}",
                      ctid, registry.get<Component::ContactGeneral>(e).surface_elesets.size(),
                      registry.get<Component::ContactGeneral>(e).exclusions.size(),
                      registry.get<Component::ContactGeneral>(e).stiffness_scale,
                      registry.get<Component::ContactGeneral>(e).friction_coefficient,
                      registry.get<Component::ContactGeneral>(e).augmented_lagrange
                          ? "augmented_lagrange" : "penalty");
    }

    // ---- tie x general overlap check: a surface EleSet cannot serve both ----
    for (const auto& tie : tie_records) {
        for (const auto& general : general_records) {
            const bool overlaps =
                std::find(general.surfaces.begin(), general.surfaces.end(),
                          tie.slave) != general.surfaces.end() ||
                std::find(general.surfaces.begin(), general.surfaces.end(),
                          tie.master) != general.surfaces.end();
            if (overlaps) {
                throw std::runtime_error(
                    "Contact " + std::to_string(tie.ctid) +
                    " (tie) surfaces overlap contact " +
                    std::to_string(general.ctid) +
                    " (general) surfaces; an EleSet cannot be used by both a "
                    "tie and a general contact");
            }
        }
    }

    // ---- mortar overlap checks: a surface EleSet cannot be shared across ----
    // ---- mortar / tie / general contact definitions                       ----
    auto mortar_overlaps = [](const std::vector<entt::entity>& a,
                              const std::vector<entt::entity>& b) {
        for (entt::entity ea : a) {
            if (std::find(b.begin(), b.end(), ea) != b.end()) {
                return true;
            }
        }
        return false;
    };
    for (const auto& mortar : mortar_records) {
        const std::vector<entt::entity> mortar_surfaces = {mortar.slave,
                                                           mortar.master};
        for (const auto& tie : tie_records) {
            if (mortar_overlaps(mortar_surfaces, {tie.slave, tie.master})) {
                throw std::runtime_error(
                    "Contact " + std::to_string(mortar.ctid) +
                    " (mortar) surfaces overlap contact " +
                    std::to_string(tie.ctid) +
                    " (tie) surfaces; an EleSet cannot be used by both a "
                    "mortar and a tie contact");
            }
        }
        for (const auto& general : general_records) {
            if (mortar_overlaps(mortar_surfaces, general.surfaces)) {
                throw std::runtime_error(
                    "Contact " + std::to_string(mortar.ctid) +
                    " (mortar) surfaces overlap contact " +
                    std::to_string(general.ctid) +
                    " (general) surfaces; an EleSet cannot be used by both a "
                    "mortar and a general contact");
            }
        }
        for (const auto& other : mortar_records) {
            if (other.ctid <= mortar.ctid) {
                continue;  // pairs checked once
            }
            if (mortar_overlaps(mortar_surfaces, {other.slave, other.master})) {
                throw std::runtime_error(
                    "Contact " + std::to_string(mortar.ctid) +
                    " (mortar) surfaces overlap contact " +
                    std::to_string(other.ctid) +
                    " (mortar) surfaces; an EleSet cannot be used by two "
                    "mortar contacts");
            }
        }
    }

    spdlog::info("Contacts parsed: {} entit{} created.",
                 registry.view<Component::ContactID>().size(),
                 registry.view<Component::ContactID>().size() == 1 ? "y" : "ies");
}

// ============================================================================
// Step 7: Parse Load (abstract definitions)
// ============================================================================
void JsonParser::parse_loads(
    const json& j,
    entt::registry& registry,
    std::unordered_map<int, entt::entity>& load_id_map,
    std::unordered_map<int, entt::entity>& curve_id_map
) {
    spdlog::debug("--> Parsing Loads...");

    for (const auto& load : j["load"]) {
        int lid = load["lid"];
        int type_id = load["typeid"];

        // 检查重�?ID
        if (load_id_map.count(lid)) {
            spdlog::warn("Duplicate load ID {}. Skipping.", lid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::LoadID>(e, lid);

        // 根据 type_id 附加不同的载荷组�?
        switch (type_id) {
            case 1: { // 节点载荷
                Component::NodalLoad nodal_load;
                nodal_load.type_id = type_id;
                nodal_load.dof = load["dof"];
                nodal_load.value = load["value"];
                nodal_load.dof_mask = Component::parse_dof_mask(nodal_load.dof);
                // curve_entity 在下方解�?curve �?patch 写入
                registry.emplace<Component::NodalLoad>(e, nodal_load);
                spdlog::debug("  Created NodalLoad {}: dof={}, value={}",
                              lid, nodal_load.dof, nodal_load.value);
                break;
            }
            case 2: { // 表面压力载荷 (*DSLOAD)
                Component::SurfacePressureLoad spl;
                spl.type_id = type_id;
                if (load.contains("faces") && load["faces"].is_array()) {
                    for (const auto& face_j : load["faces"]) {
                        if (face_j.is_array() && face_j.size() >= 2 &&
                            face_j[0].is_number_integer() && face_j[1].is_number_integer()) {
                            spl.faces.emplace_back(face_j[0].get<int>(), face_j[1].get<int>());
                        }
                    }
                }
                spl.value = load.value("value", 0.0);
                // curve_entity 在下方解析 curve 后 patch 写入
                const size_t face_count = spl.faces.size();
                const double load_value = spl.value;
                registry.emplace<Component::SurfacePressureLoad>(e, std::move(spl));
                spdlog::debug("  Created SurfacePressureLoad {}: value={} on {} face(s)",
                              lid, load_value, face_count);
                break;
            }
            default:
                spdlog::warn("Unknown load typeid: {}. Skipping parameters.", type_id);
                model::diagnostics(registry).add(
                    model::Severity::Error,
                    "jsonc:load.lid=" + std::to_string(lid) + ".typeid",
                    "load " + std::to_string(lid),
                    "unknown load typeid " + std::to_string(type_id) +
                        "; the load would be silently dropped");
                break;
        }

        // 解析curve字段：如果未指定，使用默认curve (cid=0)
        entt::entity curve_entity = entt::null;
        bool has_explicit_curve = false;

        if (load.contains("curve") && !load["curve"].is_null()) {
            // 使用指定的curve
            int curve_id = load["curve"];
            auto curve_it = curve_id_map.find(curve_id);
            if (curve_it != curve_id_map.end()) {
                curve_entity = curve_it->second;
                has_explicit_curve = true;
                spdlog::debug("  Load {} linked to Curve {}", lid, curve_id);
            } else {
                spdlog::warn("Load {} references undefined Curve ID {}. Ignoring curve.", lid, curve_id);
            }
        }
        
        // 如果没有指定curve或指定的curve不存在，使用默认curve (cid=0)
        if (curve_entity == entt::null) {
            auto default_curve_it = curve_id_map.find(0);
            if (default_curve_it != curve_id_map.end()) {
                // 默认curve已存在，使用�?
                curve_entity = default_curve_it->second;
                spdlog::debug("  Load {} using default Curve 0", lid);
            } else {
                // 创建默认curve: {"cid":0,"type":"linear","x":[0.0,1.0],"y":[0.0,1.0]}
                entt::entity default_curve = registry.create();
                registry.emplace<Component::CurveID>(default_curve, 0);
                
                Component::Curve default_curve_data;
                default_curve_data.type = "linear";
                default_curve_data.x = {0.0, 1.0};
                default_curve_data.y = {1.0, 1.0};
                registry.emplace<Component::Curve>(default_curve, default_curve_data);
                
                curve_id_map[0] = default_curve;
                curve_entity = default_curve;
                spdlog::debug("  Created default Curve 0 for Load {}", lid);
            }
        }
        
        // �?curve 写入 NodalLoad.curve_entity（仅节点载荷�?
        if (curve_entity != entt::null && registry.all_of<Component::NodalLoad>(e)) {
            registry.patch<Component::NodalLoad>(e, [curve_entity](auto& nl) { nl.curve_entity = curve_entity; });
        }
        // surface 压力载荷: 仅显式指定 curve 时挂曲线。未指定时保持
        // curve_entity=null, 由求解器按分析类型决定缩放 — 隐式静力按
        // Abaqus 默认 RAMP (t/endtime), 显式动力学保持恒定。自动附加的
        // 恒定默认曲线 (y={1,1}) 会让隐式路径每个增量都施加全量压力,
        // 非线性大变形下首增量即发散 (T07 案例)。
        if (has_explicit_curve && curve_entity != entt::null &&
            registry.all_of<Component::SurfacePressureLoad>(e)) {
            registry.patch<Component::SurfacePressureLoad>(
                e, [curve_entity](auto& spl) { spl.curve_entity = curve_entity; });
        }

        load_id_map[lid] = e;
    }

    spdlog::debug("<-- Loads parsed: {} entities created.", load_id_map.size());
}

// ============================================================================
// Step 8: Parse Boundary (abstract definitions)
// ============================================================================
void JsonParser::parse_boundaries(
    const json& j,
    entt::registry& registry,
    std::unordered_map<int, entt::entity>& boundary_id_map,
    const std::unordered_map<int, entt::entity>& curve_id_map
) {
    spdlog::debug("--> Parsing Boundaries...");

    for (const auto& bnd : j["boundary"]) {
        int bid = bnd["bid"];
        int type_id = bnd["typeid"];

        // 检查重�?ID
        if (boundary_id_map.count(bid)) {
            spdlog::warn("Duplicate boundary ID {}. Skipping.", bid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::BoundaryID>(e, bid);

        // 根据 type_id 附加不同的边界组�?
        switch (type_id) {
            case 1: { // 单点约束 (SPC)
                Component::BoundarySPC spc;
                spc.type_id = type_id;
                spc.dof = bnd["dof"];
                spc.dof_mask = Component::parse_dof_mask(spc.dof);
                spc.value = bnd["value"];
                // 可选幅值曲线 (缺省 = 按分析时间比例线性 ramp)
                if (bnd.contains("curve") && bnd["curve"].is_number_integer()) {
                    int cid = bnd["curve"].get<int>();
                    auto cit = curve_id_map.find(cid);
                    if (cit != curve_id_map.end()) {
                        spc.curve_entity = cit->second;
                    } else {
                        spdlog::warn("Boundary {} references undefined Curve {}. Ignoring curve.", bid, cid);
                    }
                }
                registry.emplace<Component::BoundarySPC>(e, spc);
                spdlog::debug("  Created BoundarySPC {}: dof={}, value={}",
                              bid, spc.dof, spc.value);
                break;
            }
            // 未来可以添加其他边界类型
            default:
                spdlog::warn("Unknown boundary typeid: {}. Skipping parameters.", type_id);
                model::diagnostics(registry).add(
                    model::Severity::Error,
                    "jsonc:boundary.bid=" + std::to_string(bid) + ".typeid",
                    "boundary " + std::to_string(bid),
                    "unknown boundary typeid " + std::to_string(type_id) +
                        "; the constraint would be silently dropped");
                break;
        }

        boundary_id_map[bid] = e;
    }

    spdlog::debug("<-- Boundaries parsed: {} entities created.", boundary_id_map.size());
}

// ============================================================================
// Step 9: Apply Load to Node (establish reference relationships)
// ============================================================================
void JsonParser::apply_loads(
    const json& j,
    entt::registry& registry,
    const std::unordered_map<int, entt::entity>& load_id_map,
    const std::unordered_map<int, entt::entity>& nodeset_id_map
) {
    spdlog::debug("--> Applying Loads to Nodes...");

    for (const auto& load : j["load"]) {
        int lid = load["lid"];

        // Surface pressure loads carry their own (element, face) list and
        // have no node-set application step.
        if (!load.contains("nsid")) {
            continue;
        }

        int nsid = load["nsid"];

        // 1. 找到 Load 实体
        auto load_it = load_id_map.find(lid);
        if (load_it == load_id_map.end()) {
            spdlog::error("Load application references undefined Load ID {}.", lid);
            continue;
        }

        // 2. 找到 NodeSet 实体
        auto nodeset_it = nodeset_id_map.find(nsid);
        if (nodeset_it == nodeset_id_map.end()) {
            spdlog::error("Load {} references undefined NodeSet ID {}.", lid, nsid);
            continue;
        }

        // 3. 获取�?Set 的所�?Node 成员
        const auto& members = registry.get<Component::NodeSetMembers>(nodeset_it->second);

        // 4. �?Load 引用附加到每�?Node 实体上（核心！）
        for (entt::entity node_e : members.members) {
            // 允许一个节点应用多个载荷（1-to-Many�?
            auto& applied = registry.get_or_emplace<Component::AppliedLoadRef>(node_e);
            if (std::find(applied.load_entities.begin(), applied.load_entities.end(), load_it->second)
                == applied.load_entities.end()) {
                applied.load_entities.push_back(load_it->second);
            }
        }

        spdlog::debug("  Applied Load {} to {} nodes.", lid, members.members.size());
    }

    spdlog::debug("<-- Load application complete.");
}

// ============================================================================
// Step 10: Apply Boundary to Node (establish reference relationships)
// ============================================================================
void JsonParser::apply_boundaries(
    const json& j,
    entt::registry& registry,
    const std::unordered_map<int, entt::entity>& boundary_id_map,
    const std::unordered_map<int, entt::entity>& nodeset_id_map
) {
    spdlog::debug("--> Applying Boundaries to Nodes...");

    for (const auto& bnd : j["boundary"]) {
        int bid = bnd["bid"];
        int nsid = bnd["nsid"];

        // 1. 找到 Boundary 实体
        auto bnd_it = boundary_id_map.find(bid);
        if (bnd_it == boundary_id_map.end()) {
            spdlog::error("Boundary application references undefined Boundary ID {}.", bid);
            continue;
        }

        // 2. 找到 NodeSet 实体
        auto nodeset_it = nodeset_id_map.find(nsid);
        if (nodeset_it == nodeset_id_map.end()) {
            spdlog::error("Boundary {} references undefined NodeSet ID {}.", bid, nsid);
            continue;
        }

        // 3. 获取�?Set 的所�?Node 成员
        const auto& members = registry.get<Component::NodeSetMembers>(nodeset_it->second);

        // 4. �?Boundary 引用附加到每�?Node 实体上（核心！）
        for (entt::entity node_e : members.members) {
            auto& applied = registry.get_or_emplace<Component::AppliedBoundaryRef>(node_e);
            if (std::find(applied.boundary_entities.begin(), applied.boundary_entities.end(), bnd_it->second)
                == applied.boundary_entities.end()) {
                applied.boundary_entities.push_back(bnd_it->second);
            }
        }

        spdlog::debug("  Applied Boundary {} to {} nodes.", bid, members.members.size());
    }

    spdlog::debug("<-- Boundary application complete.");
}

// ============================================================================
// Step 11: Parse Analysis entities
// ============================================================================
void JsonParser::parse_analysis(const nlohmann::json& j, entt::registry& registry, std::unordered_map<int, entt::entity>& analysis_id_map)
{
    spdlog::debug("--> Parsing Analysis...");

    for (const auto& a : j["analysis"]) {
        int aid = a["aid"];
        if (analysis_id_map.count(aid)) {
            spdlog::warn("Duplicate analysis ID {}. Skipping.", aid);
            continue;
        }

        entt::entity e = registry.create();
        registry.emplace<Component::AnalysisID>(e, aid);

        std::string analysis_type_str = a.contains("analysis_type") && a["analysis_type"].is_string()
            ? a["analysis_type"].get<std::string>() : "static";
        registry.emplace<Component::AnalysisType>(e, analysis_type_str);
        if (analysis_type_str != "static" && analysis_type_str != "modal" &&
            analysis_type_str != "explicit") {
            model::diagnostics(registry).add(
                model::Severity::Error,
                "jsonc:analysis.aid=" + std::to_string(aid) + ".analysis_type",
                "analysis " + std::to_string(aid),
                "unknown analysis type '" + analysis_type_str +
                    "'; supported: static, modal, explicit");
        }

        if (a.contains("endtime") && a["endtime"].is_number()) {
            registry.emplace<Component::EndTime>(e, a["endtime"].get<double>());
        }
        if (a.contains("fixed_time_step") && a["fixed_time_step"].is_number()) {
            registry.emplace<Component::FixedTimeStep>(e, a["fixed_time_step"].get<double>());
        }
        if (a.contains("min_increment") && a["min_increment"].is_number()) {
            registry.emplace<Component::MinTimeStep>(e, a["min_increment"].get<double>());
        }
        if (a.contains("max_increment") && a["max_increment"].is_number()) {
            registry.emplace<Component::MaxTimeStep>(e, a["max_increment"].get<double>());
        }
        if (a.contains("nlgeom") && a["nlgeom"].is_boolean()) {
            registry.emplace_or_replace<Component::Nlgeom>(e, a["nlgeom"].get<bool>());
        }
        if (a.contains("num_eigenvalues") && a["num_eigenvalues"].is_number()) {
            registry.emplace_or_replace<Component::NumEigenvalues>(
                e, a["num_eigenvalues"].get<int>());
        }
        if (a.contains("direct") && a["direct"].is_boolean()) {
            registry.emplace_or_replace<Component::DirectIncrement>(e, a["direct"].get<bool>());
        }
        // Abaqus 收敛判据与外推控制: 缺省时模型沿用求解器原有紧容差判据。
        // 声明存在但类型非法时记录 Error: 静默忽略会让模型声明与实际求解不符。
        const std::string analysis_where =
            "jsonc:analysis.aid=" + std::to_string(aid);
        if (a.contains("convergence_control")) {
            if (!a["convergence_control"].is_object()) {
                model::diagnostics(registry).add(
                    model::Severity::Error,
                    analysis_where + ".convergence_control",
                    "analysis " + std::to_string(aid),
                    "convergence_control must be an object");
            } else {
                const auto& c = a["convergence_control"];
                Component::ConvergenceControl cc;
                const auto num = [&](const char* key, double& target) {
                    if (!c.contains(key)) return;
                    if (!c[key].is_number()) {
                        model::diagnostics(registry).add(
                            model::Severity::Error,
                            analysis_where + ".convergence_control." + key,
                            "analysis " + std::to_string(aid),
                            std::string("convergence_control.") + key +
                                " must be a number");
                        return;
                    }
                    target = c[key].get<double>();
                };
                num("residual_ratio", cc.residual_ratio);
                num("correction_ratio", cc.correction_ratio);
                num("initial_avg_flux", cc.initial_avg_flux);
                num("user_avg_flux", cc.user_avg_flux);
                num("flux_epsilon", cc.flux_epsilon);
                num("zero_flux_residual", cc.zero_flux_residual);
                num("zero_flux_correction", cc.zero_flux_correction);
                num("linear_residual_ratio", cc.linear_residual_ratio);
                registry.emplace_or_replace<Component::ConvergenceControl>(e, cc);
            }
        }
        if (a.contains("extrapolation") || a.contains("extrapolation_min_increment_ratio")) {
            Component::ExtrapolationControl ec;
            if (a.contains("extrapolation")) {
                if (a["extrapolation"].is_boolean()) {
                    ec.enabled = a["extrapolation"].get<bool>();
                } else {
                    model::diagnostics(registry).add(
                        model::Severity::Error, analysis_where + ".extrapolation",
                        "analysis " + std::to_string(aid),
                        "extrapolation must be a boolean");
                }
            }
            if (a.contains("extrapolation_min_increment_ratio")) {
                if (a["extrapolation_min_increment_ratio"].is_number()) {
                    ec.min_increment_ratio =
                        a["extrapolation_min_increment_ratio"].get<double>();
                } else {
                    model::diagnostics(registry).add(
                        model::Severity::Error,
                        analysis_where + ".extrapolation_min_increment_ratio",
                        "analysis " + std::to_string(aid),
                        "extrapolation_min_increment_ratio must be a number");
                }
            }
            registry.emplace_or_replace<Component::ExtrapolationControl>(e, ec);
        }
        // *STEP, UNSYMM: 缺省键表示 Auto; 布尔 false/true 对应 NO/YES。
        // 类型非法时记录 Error, 不静默降级为 Auto。
        if (a.contains("unsymm")) {
            if (a["unsymm"].is_boolean()) {
                Component::UnsymmControl uc;
                uc.mode = a["unsymm"].get<bool>()
                    ? Component::UnsymmMode::Unsymmetric
                    : Component::UnsymmMode::Symmetric;
                registry.emplace_or_replace<Component::UnsymmControl>(e, uc);
            } else {
                model::diagnostics(registry).add(
                    model::Severity::Error, analysis_where + ".unsymm",
                    "analysis " + std::to_string(aid),
                    "unsymm must be a boolean (true = YES, false = NO)");
            }
        }
        // 精确输出时刻要求: 缺省时模型没有该要求, 求解流程不按输出时刻截断步长。
        // 非法间隔不得静默过滤: 声明了却不被兑现会让增量序列与结果采样偏离模型。
        if (a.contains("output_time_intervals")) {
            if (!a["output_time_intervals"].is_array()) {
                model::diagnostics(registry).add(
                    model::Severity::Error, analysis_where + ".output_time_intervals",
                    "analysis " + std::to_string(aid),
                    "output_time_intervals must be an array of positive numbers");
            } else {
                Component::ExactOutputTimes times;
                for (const auto& item : a["output_time_intervals"]) {
                    if (!item.is_number()) {
                        model::diagnostics(registry).add(
                            model::Severity::Error,
                            analysis_where + ".output_time_intervals",
                            "analysis " + std::to_string(aid),
                            "output_time_intervals entries must be numbers");
                        continue;
                    }
                    times.intervals.push_back(item.get<double>());
                }
                if (!times.intervals.empty()) {
                    registry.emplace_or_replace<Component::ExactOutputTimes>(
                        e, std::move(times));
                }
            }
        }

        analysis_id_map[aid] = e;
        spdlog::debug("  Created Analysis {}: type={}", aid, analysis_type_str);
    }

    spdlog::debug("<-- Analysis parsed: {} entities created.", analysis_id_map.size());
}

void JsonParser::parse_output(const nlohmann::json &j, entt::registry &registry, std::unordered_map<int, entt::entity> &output_id_map)
{
    spdlog::debug("--> Parsing Output...");

    const auto& o = j["output"];
    entt::entity e = registry.create();

    if (o.contains("node_output") && o["node_output"].is_array()) {
        std::vector<std::string> node_out;
        for (const auto& s : o["node_output"]) {
            if (s.is_string())
                node_out.push_back(s.get<std::string>());
        }
        registry.emplace<Component::NodeOutput>(e, Component::NodeOutput{std::move(node_out)});
    }
    if (o.contains("element_output") && o["element_output"].is_array()) {
        std::vector<std::string> elem_out;
        for (const auto& s : o["element_output"]) {
            if (s.is_string())
                elem_out.push_back(s.get<std::string>());
        }
        registry.emplace<Component::ElementOutput>(e, Component::ElementOutput{std::move(elem_out)});
    }
    if (o.contains("interval_time") && o["interval_time"].is_number()) {
        registry.emplace<Component::OutputIntervalTime>(e, o["interval_time"].get<double>());
    }

    output_id_map[0] = e;
    spdlog::debug("  Created Output (single global)");
    spdlog::debug("<-- Output parsed: 1 entity created.");
}
