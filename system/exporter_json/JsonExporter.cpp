/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "exporter_json/JsonExporter.h"
#include "components/mesh_components.h"
#include "components/material_components.h"
#include "components/property_components.h"
#include "components/simdroid_components.h"
#include "components/load_components.h"
#include "components/analysis_component.h"
#include "components/contact_components.h"
#include "element/FormulationRegistry.h"
#include "nlohmann/json.hpp"
#include <spdlog/spdlog.h>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <unordered_map>

using json = nlohmann::json;

bool JsonExporter::save(const std::string& filepath, const DataContext& data_context) {
    const auto& registry = data_context.registry;
    json j;

    spdlog::info("JsonExporter started for file: {}", filepath);

    // --- 1. Export Materials ---
    j["material"] = json::array();
    auto mat_view = registry.view<Component::MaterialID>();
    for (auto e : mat_view) {
        int mid = registry.get<Component::MaterialID>(e).value;
        json mat_j;
        mat_j["mid"] = mid;
        
        if (registry.all_of<Component::HyperfoamParams>(e)) {
            const auto& params = registry.get<Component::HyperfoamParams>(e);
            mat_j["typeid"] = 104;
            mat_j["rho"] = params.rho;
            std::vector<double> mu, alpha, nu;
            for (const auto& term : params.terms) {
                mu.push_back(term.mu);
                alpha.push_back(term.alpha);
                nu.push_back(term.nu);
            }
            mat_j["mu"] = mu;
            mat_j["alpha"] = alpha;
            mat_j["nu"] = nu;
        } else if (registry.all_of<Component::ReducedPolynomialParams>(e)) {
            const auto& params = registry.get<Component::ReducedPolynomialParams>(e);
            mat_j["typeid"] = 102;
            mat_j["rho"] = params.rho;
            mat_j["c_i0"] = params.c_i0;
            mat_j["d_i"] = params.d_i;
            if (params.e_hg > 0.0) {
                mat_j["E"] = params.e_hg;
                mat_j["nu"] = params.nu_hg;
            }
        } else if (registry.all_of<Component::LinearElasticParams>(e)) {
            const auto& params = registry.get<Component::LinearElasticParams>(e);
            mat_j["typeid"] = 1;
            mat_j["rho"] = params.rho;
            mat_j["E"] = params.E;
            mat_j["nu"] = params.nu;
        } else {
            // Default or unknown typeid
            mat_j["typeid"] = 0;
        }
        j["material"].push_back(mat_j);
    }

    // --- 2. Export Properties ---
    j["property"] = json::array();
    auto prop_view = registry.view<Component::PropertyID>();
    
    // We need to find mid for each property. 
    // In JsonParser, mid is linked via MaterialBinding (attached to Part entities).
    // Let's build a map from property entity to material mid.
    std::unordered_map<entt::entity, int> prop_to_mid;
    auto part_view = registry.view<Component::MaterialBinding>();
    for (auto e : part_view) {
        const auto& binding = registry.get<Component::MaterialBinding>(e);
        if (!registry.valid(binding.section) || !registry.valid(binding.material) || !registry.all_of<Component::MaterialID>(binding.material)) {
            continue;
        }
        const int mid = registry.get<Component::MaterialID>(binding.material).value;
        prop_to_mid[binding.section] = mid;
        // A *SOLID SECTION whose ELSET mixes element formulations is split
        // into one property per subtype; every property referenced by the
        // elements of this part's set shares the same material.
        if (!registry.all_of<Component::Part>(e)) continue;
        const auto& part = registry.get<Component::Part>(e);
        if (part.element_set == entt::null ||
            !registry.all_of<Component::ElementSetMembers>(part.element_set)) {
            continue;
        }
        const auto& members = registry.get<Component::ElementSetMembers>(part.element_set).members;
        for (auto elem : members) {
            if (!registry.all_of<Component::PropertyRef>(elem)) continue;
            const auto& ref = registry.get<Component::PropertyRef>(elem);
            if (registry.valid(ref.property_entity)) {
                prop_to_mid[ref.property_entity] = mid;
            }
        }
    }

    // Formulation identity per property: emitted only when it cannot be
    // recovered from integration_network, so re-saving an existing deck keeps
    // byte-identical JSONC (the tracked *.jsonc inputs are rewritten by the
    // import/export pipelines).
    struct PropFormulationInfo {
        std::string name;
        bool mixed = false;
        bool derivable = true;
        bool seen = false;
    };
    std::unordered_map<entt::entity, PropFormulationInfo> prop_formulations;
    {
        auto elem_view = registry.view<Component::ElementType, Component::PropertyRef>();
        for (auto elem : elem_view) {
            const entt::entity property =
                registry.get<Component::PropertyRef>(elem).property_entity;
            if (!registry.valid(property)) continue;
            const std::string name = formulation::element_formulation_name(registry, elem);
            if (name.empty()) continue;

            const int type_id = registry.get<Component::ElementType>(elem).type_id;
            int npts = 1;
            if (registry.all_of<Component::IntegrationPoints>(property)) {
                npts = registry.get<Component::IntegrationPoints>(property).value;
            }
            std::string derived;
            const bool derivable =
                formulation::derive_legacy(type_id, npts, &derived, nullptr) &&
                derived == name;

            PropFormulationInfo& info = prop_formulations[property];
            if (!info.seen) {
                info.name = name;
                info.seen = true;
            } else if (info.name != name) {
                info.mixed = true;
            }
            info.derivable = info.derivable && derivable;
        }
    }

    for (auto e : prop_view) {
        int pid = registry.get<Component::PropertyID>(e).value;
        json prop_j;
        prop_j["pid"] = pid;
        prop_j["mid"] = prop_to_mid.count(e) ? prop_to_mid[e] : 0; // Default to 0 if not found

        if (registry.all_of<Component::SolidProperty>(e)) {
            const auto& solid = registry.get<Component::SolidProperty>(e);
            prop_j["typeid"] = solid.type_id;
            if (registry.all_of<Component::IntegrationPoints>(e))
                prop_j["integration_network"] = registry.get<Component::IntegrationPoints>(e).value;
            if (registry.all_of<Component::HourglassControl>(e))
                prop_j["hourglass_control"] = registry.get<Component::HourglassControl>(e).value;

            const auto fit = prop_formulations.find(e);
            if (fit != prop_formulations.end() && fit->second.seen) {
                if (fit->second.mixed) {
                    spdlog::warn("JsonExporter: property {} mixes element "
                                 "formulations; omitting the 'formulation' field",
                                 pid);
                } else if (!fit->second.derivable) {
                    prop_j["formulation"] = fit->second.name;
                }
            }
            // Explicit kinematic preference is preserved as declared (an
            // explicit "Auto" is not rewritten to the runtime default).
            if (registry.all_of<Component::SolidKinematicFormulation>(e)) {
                prop_j["kinematic_formulation"] =
                    registry.get<Component::SolidKinematicFormulation>(e).value;
            }
        } else {
            prop_j["typeid"] = 0;
        }
        j["property"].push_back(prop_j);
    }

    // --- 3. Export Mesh (Nodes and Elements) ---
    j["mesh"] = json::object();
    j["mesh"]["nodes"] = json::array();
    auto node_view = registry.view<Component::NodeUid, Component::Position>();
    for (auto e : node_view) {
        const auto& id = registry.get<Component::NodeUid>(e);
        const auto& pos = registry.get<Component::Position>(e);
        json node_j;
        node_j["nid"] = id.value;
        node_j["x"] = pos.x;
        node_j["y"] = pos.y;
        node_j["z"] = pos.z;
        j["mesh"]["nodes"].push_back(node_j);
    }

    j["mesh"]["elements"] = json::array();
    auto elem_view = registry.view<Component::ElementUid, Component::ElementType, Component::Connectivity, Component::PropertyRef>();
    for (auto e : elem_view) {
        const auto& id = registry.get<Component::ElementUid>(e);
        const auto& type = registry.get<Component::ElementType>(e);
        const auto& conn = registry.get<Component::Connectivity>(e);
        const auto& prop_ref = registry.get<Component::PropertyRef>(e);

        json elem_j;
        elem_j["eid"] = id.value;
        elem_j["etype"] = type.type_id;
        
        if (registry.valid(prop_ref.property_entity) && registry.all_of<Component::PropertyID>(prop_ref.property_entity)) {
            elem_j["pid"] = registry.get<Component::PropertyID>(prop_ref.property_entity).value;
        } else {
            elem_j["pid"] = 0;
        }

        elem_j["nids"] = json::array();
        for (auto node_e : conn.nodes) {
            if (registry.valid(node_e) && registry.all_of<Component::NodeUid>(node_e)) {
                elem_j["nids"].push_back(registry.get<Component::NodeUid>(node_e).value);
            }
        }
        j["mesh"]["elements"].push_back(elem_j);
    }

    // --- 4. Export NodeSets ---
    j["nodeset"] = json::array();
    auto ns_view = registry.view<Component::NodeSetID, Component::NodeSetMembers>();
    for (auto e : ns_view) {
        int nsid = registry.get<Component::NodeSetID>(e).value;
        const auto& members = registry.get<Component::NodeSetMembers>(e);
        
        json ns_j;
        ns_j["nsid"] = nsid;
        if (registry.all_of<Component::SetName>(e)) {
            ns_j["name"] = registry.get<Component::SetName>(e).value;
        }
        ns_j["nids"] = json::array();
        for (auto node_e : members.members) {
            if (registry.valid(node_e) && registry.all_of<Component::NodeUid>(node_e)) {
                ns_j["nids"].push_back(registry.get<Component::NodeUid>(node_e).value);
            }
        }
        j["nodeset"].push_back(ns_j);
    }

    // --- 5. Export EleSets ---
    j["eleset"] = json::array();
    auto es_view = registry.view<Component::EleSetID, Component::ElementSetMembers>();
    for (auto e : es_view) {
        int esid = registry.get<Component::EleSetID>(e).value;
        const auto& members = registry.get<Component::ElementSetMembers>(e);
        
        json es_j;
        es_j["esid"] = esid;
        if (registry.all_of<Component::SetName>(e)) {
            es_j["name"] = registry.get<Component::SetName>(e).value;
        }
        es_j["eids"] = json::array();
        for (auto elem_e : members.members) {
            if (registry.valid(elem_e) && registry.all_of<Component::ElementUid>(elem_e)) {
                es_j["eids"].push_back(registry.get<Component::ElementUid>(elem_e).value);
            }
        }
        j["eleset"].push_back(es_j);
    }

    // --- 5.5 Export Contacts (tie definitions) ---
    j["contact"] = json::array();
    {
        auto esid_of = [&](entt::entity set_e) -> int {
            if (registry.valid(set_e) && registry.all_of<Component::EleSetID>(set_e)) {
                return registry.get<Component::EleSetID>(set_e).value;
            }
            return 0;
        };
        auto ct_view = registry.view<Component::ContactID, Component::ContactTie>();
        for (auto e : ct_view) {
            const int ctid = registry.get<Component::ContactID>(e).value;
            const auto& tie = registry.get<Component::ContactTie>(e);
            json ct_j;
            ct_j["ctid"] = ctid;
            ct_j["type"] = "tie";
            if (registry.valid(tie.slave_eleset) &&
                registry.all_of<Component::EleSetID>(tie.slave_eleset)) {
                ct_j["slave"] = esid_of(tie.slave_eleset);
            }
            ct_j["master"] = esid_of(tie.master_eleset);
            ct_j["position_tolerance"] = tie.position_tolerance;
            ct_j["stiffness_scale"] = tie.stiffness_scale;
            ct_j["tie_type"] =
                tie.type == Component::TieType::NodeToSurface ? "node_to_surface"
                                                              : "surface_to_surface";
            ct_j["method"] =
                tie.method == Component::TieMethod::Elimination ? "elimination"
                                                                : "penalty";
            ct_j["integration"] = tie.tie_integration;
            ct_j["adjust"] = tie.adjust;
            if (!tie.slave_nodes.empty()) {
                ct_j["slave_nodes"] = json::array();
                for (entt::entity node : tie.slave_nodes) {
                    if (registry.valid(node) && registry.all_of<Component::NodeUid>(node)) {
                        ct_j["slave_nodes"].push_back(
                            registry.get<Component::NodeUid>(node).value);
                    }
                }
            }
            auto export_faces = [&](const char* field, const auto& faces) {
                if (faces.empty()) return;
                ct_j[field] = json::array();
                for (const auto& [element, face_id] : faces) {
                    ct_j[field].push_back(json::array({
                        registry.get<Component::ElementUid>(element).value, face_id}));
                }
            };
            export_faces("slave_faces", tie.slave_faces);
            export_faces("master_faces", tie.master_faces);
            j["contact"].push_back(ct_j);
        }
        if (registry.view<Component::ContactGeneral>().size() != 0 ||
            registry.view<Component::ContactMortar>().size() != 0) {
            spdlog::warn("JsonExporter: general/mortar contact definitions "
                         "are not exported yet (only 'tie' is).");
        }
    }

    // --- 6. Export Curves ---
    j["curve"] = json::array();
    auto curve_view = registry.view<Component::CurveID, Component::Curve>();
    for (auto e : curve_view) {
        int cid = registry.get<Component::CurveID>(e).value;
        const auto& curve = registry.get<Component::Curve>(e);
        
        json curve_j;
        curve_j["cid"] = cid;
        curve_j["type"] = curve.type;
        curve_j["x"] = curve.x;
        curve_j["y"] = curve.y;
        j["curve"].push_back(curve_j);
    }

    // --- 7. Export Loads (Inverse application logic) ---
    j["load"] = json::array();
    // Inverse mapping: loads are exported by node set. For each load entity
    // pick the node set that exactly covers its applied nodes (an
    // "exact-cover" set). A full-cover set that is only a subset of the
    // applied nodes would silently shrink the load's scope, and the first
    // full-cover fallback is only used when no exact cover exists.
    // Each load entity is exported at most once.
    {
        // Total unique applied-node count per load entity (over all nodes).
        std::map<entt::entity, size_t> load_applied_count;
        auto applied_view = registry.view<Component::AppliedLoadRef>();
        for (auto node_e : applied_view) {
            std::set<entt::entity> unique_loads;
            for (auto load_e : registry.get<Component::AppliedLoadRef>(node_e).load_entities) {
                if (registry.valid(load_e) && registry.all_of<Component::LoadID>(load_e)) {
                    unique_loads.insert(load_e);
                }
            }
            for (auto load_e : unique_loads) load_applied_count[load_e]++;
        }

        std::map<entt::entity, entt::entity> load_best_ns;  // load_e -> ns_e
        for (auto ns_e : ns_view) {
            const auto& members = registry.get<Component::NodeSetMembers>(ns_e);

            // Count unique nodes in this set that have each load. Both the
            // member list and a node's reference list may contain duplicates.
            std::map<entt::entity, size_t> load_node_count;
            std::set<entt::entity> unique_members(members.members.begin(), members.members.end());
            for (auto node_e : unique_members) {
                if (registry.all_of<Component::AppliedLoadRef>(node_e)) {
                    const auto& applied = registry.get<Component::AppliedLoadRef>(node_e);
                    std::set<entt::entity> unique_loads;
                    for (auto load_e : applied.load_entities) {
                        if (registry.valid(load_e) && registry.all_of<Component::LoadID>(load_e)) {
                            unique_loads.insert(load_e);
                        }
                    }
                    for (auto load_e : unique_loads) load_node_count[load_e]++;
                }
            }

            const size_t total_nodes = unique_members.size();
            for (auto [load_e, count] : load_node_count) {
                // Only consider sets fully covered by this load
                if (count != total_nodes) continue;
                if (count == load_applied_count[load_e]) {
                    load_best_ns[load_e] = ns_e;  // exact cover wins
                } else if (!load_best_ns.count(load_e)) {
                    load_best_ns[load_e] = ns_e;  // fallback: first full cover
                }
            }
        }

        int export_lid = 1;
        for (auto& [load_e, ns_e] : load_best_ns) {
            int nsid = registry.get<Component::NodeSetID>(ns_e).value;
            json load_j;
            load_j["lid"] = export_lid++;
            load_j["nsid"] = nsid;

            if (registry.all_of<Component::NodalLoad>(load_e)) {
                const auto& nl = registry.get<Component::NodalLoad>(load_e);
                load_j["typeid"] = nl.type_id;
                load_j["dof"] = nl.dof;
                load_j["value"] = nl.value;
                if (registry.valid(nl.curve_entity) && registry.all_of<Component::CurveID>(nl.curve_entity)) {
                    load_j["curve"] = registry.get<Component::CurveID>(nl.curve_entity).value;
                }
            } else {
                load_j["typeid"] = 0;
            }
            j["load"].push_back(load_j);
        }

        // Surface pressure loads (*DSLOAD): exported per load entity with an
        // explicit (element_uid, face) list — no node-set cover applies.
        for (auto [load_e, spl] : registry.view<Component::SurfacePressureLoad>().each()) {
            json load_j;
            load_j["lid"] = export_lid++;
            load_j["typeid"] = spl.type_id;  // 2
            json faces_j = json::array();
            for (const auto& [elem_uid, face_id] : spl.faces) {
                faces_j.push_back(json::array({elem_uid, face_id}));
            }
            load_j["faces"] = std::move(faces_j);
            load_j["value"] = spl.value;
            if (registry.valid(spl.curve_entity) && registry.all_of<Component::CurveID>(spl.curve_entity)) {
                load_j["curve"] = registry.get<Component::CurveID>(spl.curve_entity).value;
            }
            j["load"].push_back(load_j);
        }
    }

    // --- 8. Export Boundaries (Inverse application logic) ---
    j["boundary"] = json::array();
    // Same inverse-mapping strategy as loads: for each boundary entity pick
    // the node set that exactly covers its applied nodes (fallback to the
    // first full-cover set). A mere subset cover would silently shrink the
    // prescribed-DOF scope; exporting once per entity avoids duplicates when
    // a node is referenced by several sets (explicit + materialised _label_).
    {
        // Total unique applied-node count per boundary entity (over all nodes).
        std::map<entt::entity, size_t> bnd_applied_count;
        auto applied_view = registry.view<Component::AppliedBoundaryRef>();
        for (auto node_e : applied_view) {
            std::set<entt::entity> unique_boundaries;
            for (auto bnd_e : registry.get<Component::AppliedBoundaryRef>(node_e).boundary_entities) {
                if (registry.valid(bnd_e) && registry.all_of<Component::BoundaryID>(bnd_e)) {
                    unique_boundaries.insert(bnd_e);
                }
            }
            for (auto bnd_e : unique_boundaries) bnd_applied_count[bnd_e]++;
        }

        std::map<entt::entity, entt::entity> bnd_best_ns;  // bnd_e -> ns_e
        for (auto ns_e : ns_view) {
            const auto& members = registry.get<Component::NodeSetMembers>(ns_e);
            // Count unique nodes in this set that have each boundary.
            std::map<entt::entity, size_t> bnd_node_count;
            std::set<entt::entity> unique_members(members.members.begin(), members.members.end());
            for (auto node_e : unique_members) {
                if (registry.all_of<Component::AppliedBoundaryRef>(node_e)) {
                    const auto& applied = registry.get<Component::AppliedBoundaryRef>(node_e);
                    std::set<entt::entity> unique_boundaries;
                    for (auto bnd_e : applied.boundary_entities) {
                        if (registry.valid(bnd_e) && registry.all_of<Component::BoundaryID>(bnd_e)) {
                            unique_boundaries.insert(bnd_e);
                        }
                    }
                    for (auto bnd_e : unique_boundaries) bnd_node_count[bnd_e]++;
                }
            }

            const size_t total_nodes = unique_members.size();
            for (auto [bnd_e, count] : bnd_node_count) {
                // Only consider sets fully covered by this boundary
                if (count != total_nodes) continue;
                if (count == bnd_applied_count[bnd_e]) {
                    bnd_best_ns[bnd_e] = ns_e;  // exact cover wins
                } else if (!bnd_best_ns.count(bnd_e)) {
                    bnd_best_ns[bnd_e] = ns_e;  // fallback: first full cover
                }
            }
        }

        int export_bid = 1;
        for (auto& [bnd_e, ns_e] : bnd_best_ns) {
            int nsid = registry.get<Component::NodeSetID>(ns_e).value;
            json bnd_j;
            bnd_j["bid"] = export_bid++;
            bnd_j["nsid"] = nsid;

            if (registry.all_of<Component::BoundarySPC>(bnd_e)) {
                const auto& spc = registry.get<Component::BoundarySPC>(bnd_e);
                bnd_j["typeid"] = spc.type_id;
                bnd_j["dof"] = spc.dof;
                bnd_j["value"] = spc.value;
                if (spc.curve_entity != entt::null &&
                    registry.all_of<Component::CurveID>(spc.curve_entity)) {
                    bnd_j["curve"] = registry.get<Component::CurveID>(spc.curve_entity).value;
                }
            } else {
                bnd_j["typeid"] = 0;
            }
            j["boundary"].push_back(bnd_j);
        }
    }

    // --- 9. Export Analysis ---
    j["analysis"] = json::array();
    auto analysis_view = registry.view<Component::AnalysisID>();
    for (auto e : analysis_view) {
        int aid = registry.get<Component::AnalysisID>(e).value;
        json a_j;
        a_j["aid"] = aid;
        
        if (registry.all_of<Component::AnalysisType>(e)) {
            a_j["analysis_type"] = registry.get<Component::AnalysisType>(e).value;
        }
        if (registry.all_of<Component::EndTime>(e)) {
            a_j["endtime"] = registry.get<Component::EndTime>(e).value;
        }
        if (registry.all_of<Component::FixedTimeStep>(e)) {
            a_j["fixed_time_step"] = registry.get<Component::FixedTimeStep>(e).value;
        }
        if (registry.all_of<Component::MinTimeStep>(e)) {
            a_j["min_increment"] = registry.get<Component::MinTimeStep>(e).value;
        }
        if (registry.all_of<Component::MaxTimeStep>(e)) {
            a_j["max_increment"] = registry.get<Component::MaxTimeStep>(e).value;
        }
        // Only write nlgeom when enabled, so existing small-strain jsonc output is unchanged
        if (registry.all_of<Component::Nlgeom>(e) && registry.get<Component::Nlgeom>(e).value) {
            a_j["nlgeom"] = true;
        }
        if (registry.all_of<Component::NumEigenvalues>(e)) {
            a_j["num_eigenvalues"] = registry.get<Component::NumEigenvalues>(e).value;
        }
        // Only write direct when enabled, so existing jsonc output is unchanged
        if (registry.all_of<Component::DirectIncrement>(e) && registry.get<Component::DirectIncrement>(e).value) {
            a_j["direct"] = true;
        }
        // Abaqus 收敛判据与外推控制 (仅在模型显式提供时写出)
        if (registry.all_of<Component::ConvergenceControl>(e)) {
            const auto& cc = registry.get<Component::ConvergenceControl>(e);
            json c_j;
            c_j["residual_ratio"] = cc.residual_ratio;
            c_j["correction_ratio"] = cc.correction_ratio;
            c_j["initial_avg_flux"] = cc.initial_avg_flux;
            c_j["user_avg_flux"] = cc.user_avg_flux;
            c_j["flux_epsilon"] = cc.flux_epsilon;
            c_j["zero_flux_residual"] = cc.zero_flux_residual;
            c_j["zero_flux_correction"] = cc.zero_flux_correction;
            c_j["linear_residual_ratio"] = cc.linear_residual_ratio;
            a_j["convergence_control"] = c_j;
        }
        if (registry.all_of<Component::ExtrapolationControl>(e)) {
            const auto& ec = registry.get<Component::ExtrapolationControl>(e);
            a_j["extrapolation"] = ec.enabled;
            a_j["extrapolation_min_increment_ratio"] = ec.min_increment_ratio;
        }
        // *STEP, UNSYMM: 仅显式 NO/YES 写出布尔值; 缺省 Auto 不写键。
        if (registry.all_of<Component::UnsymmControl>(e)) {
            const auto& uc = registry.get<Component::UnsymmControl>(e);
            if (uc.mode == Component::UnsymmMode::Symmetric) {
                a_j["unsymm"] = false;
            } else if (uc.mode == Component::UnsymmMode::Unsymmetric) {
                a_j["unsymm"] = true;
            }
        }
        // 精确输出时刻要求 (仅在模型显式提供时写出)
        if (registry.all_of<Component::ExactOutputTimes>(e)) {
            const auto& times = registry.get<Component::ExactOutputTimes>(e);
            if (!times.intervals.empty()) {
                a_j["output_time_intervals"] = times.intervals;
            }
        }
        j["analysis"].push_back(a_j);
    }

    // --- 10. Export Output ---
    auto output_e = data_context.output_entity;
    if (registry.valid(output_e)) {
        json o_j;
        if (registry.all_of<Component::NodeOutput>(output_e)) {
            o_j["node_output"] = registry.get<Component::NodeOutput>(output_e).node_output;
        }
        if (registry.all_of<Component::ElementOutput>(output_e)) {
            o_j["element_output"] = registry.get<Component::ElementOutput>(output_e).element_output;
        }
        if (registry.all_of<Component::OutputIntervalTime>(output_e)) {
            o_j["interval_time"] = registry.get<Component::OutputIntervalTime>(output_e).interval_time;
        }
        j["output"] = o_j;
    }

    // Write to file
    std::ofstream file(filepath);
    if (!file.is_open()) {
        spdlog::error("JsonExporter could not open file for writing: {}", filepath);
        return false;
    }

    file << std::setw(4) << j << std::endl;
    file.close();

    spdlog::info("JsonExporter finished successfully. Data saved to {}", filepath);
    return true;
}
