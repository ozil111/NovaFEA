// tests/prepare/kinematic_formulation_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "DataContext.h"
#include "ModelDiagnostics.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "components/property_components.h"
#include "element/FormulationRegistry.h"
#include "exporter_abaqus/AbaqusExporter.h"
#include "exporter_json/JsonExporter.h"
#include "parser_json/JsonParser.h"
#include "prepare/PrepareAnalysis.h"

namespace {

namespace fs = std::filesystem;

fs::path scratch_dir() {
    const fs::path dir = fs::temp_directory_path() / "novafea_kinematic_tests";
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir;
}

fs::path write_text(const std::string& name, const std::string& content) {
    const fs::path path = scratch_dir() / name;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << content;
    out.close();
    return path;
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

const char* kLinearMaterial =
    R"({"mid": 1, "typeid": 1, "E": 1000.0, "nu": 0.3, "rho": 0.0})";
const char* kHyperfoamMaterial =
    R"({"mid": 1, "typeid": 104, "mu": [1.0], "alpha": [2.0], "nu": [0.2], "rho": 0.0})";

std::string make_json(const std::string& material,
                      const std::string& property_fields, bool hex8) {
    const std::string tpl = R"JSON({
  "analysis": [
    {"aid": 1, "analysis_type": "static", "nlgeom": true, "endtime": 1.0,
     "fixed_time_step": 0.1, "min_increment": 1e-5, "max_increment": 1.0}
  ],
  "boundary": [],
  "contact": [],
  "curve": [],
  "eleset": [{"esid": 1, "name": "EALL", "eids": [1]}],
  "load": [],
  "material": [__MATERIAL__],
  "mesh": {
    "elements": [{"eid": 1, "etype": __ETYPE__, "pid": 1, "nids": __NIDS__}],
    "nodes": [
      {"nid": 1, "x": 0.0, "y": 0.0, "z": 0.0},
      {"nid": 2, "x": 1.0, "y": 0.0, "z": 0.0},
      {"nid": 3, "x": 0.0, "y": 1.0, "z": 0.0},
      {"nid": 4, "x": 0.0, "y": 0.0, "z": 1.0},
      {"nid": 5, "x": 0.0, "y": 0.0, "z": 1.0},
      {"nid": 6, "x": 1.0, "y": 0.0, "z": 1.0},
      {"nid": 7, "x": 1.0, "y": 1.0, "z": 1.0},
      {"nid": 8, "x": 0.0, "y": 1.0, "z": 1.0}
    ]
  },
  "nodeset": [],
  "property": [
    {"pid": 1, "typeid": 1, "mid": 1, "integration_network": 1,
     "formulation": "__FORMULATION__"__PROPERTY_FIELDS__}
  ]
})JSON";
    std::string out = tpl;
    auto replace_all = [&out](const std::string& from, const std::string& to) {
        size_t pos = 0;
        while ((pos = out.find(from, pos)) != std::string::npos) {
            out.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all("__MATERIAL__", material);
    replace_all("__ETYPE__", hex8 ? "308" : "304");
    replace_all("__NIDS__", hex8 ? "[1, 2, 3, 4, 5, 6, 7, 8]" : "[1, 2, 3, 4]");
    replace_all("__FORMULATION__", hex8 ? "C3D8R" : "C3D4");
    replace_all("__PROPERTY_FIELDS__", property_fields);
    return out;
}

std::string tet4_json(const std::string& material,
                      const std::string& property_fields) {
    return make_json(material, property_fields, false);
}

std::string hex8_json(const std::string& material,
                      const std::string& property_fields) {
    return make_json(material, property_fields, true);
}

struct Parsed {
    DataContext data;
    bool ok = false;
};

Parsed parse_json(const std::string& name, const std::string& content) {
    Parsed p;
    const fs::path path = write_text(name, content);
    p.ok = JsonParser::parse(path.string(), p.data);
    return p;
}

const prepare::ElementBinding* first_binding(const DataContext& data) {
    const prepare::SolvePlan* plan = prepare::plan(data.registry);
    if (plan == nullptr) return nullptr;
    const entt::entity element =
        data.registry.view<Component::ElementUid>().front();
    return plan->binding(element);
}

bool mentions(const prepare::Result& result, const std::string& needle) {
    for (const auto& error : result.errors) {
        if (error.find(needle) != std::string::npos) return true;
    }
    return false;
}

bool has_error_mentioning(const DataContext& data, const std::string& needle) {
    const model::Diagnostics* diag = model::find_diagnostics(data.registry);
    if (diag == nullptr) return false;
    for (const auto& issue : diag->issues) {
        if (issue.severity != model::Severity::Error) continue;
        if (issue.message.find(needle) != std::string::npos ||
            issue.subject.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

const Component::SolidKinematicFormulation* property_kinematic(
    const DataContext& data) {
    auto view = data.registry.view<const Component::SolidKinematicFormulation>();
    if (view.begin() == view.end()) return nullptr;
    return &view.get<const Component::SolidKinematicFormulation>(*view.begin());
}

}  // namespace

TEST(KinematicFormulation, C3D4LinearDefaultAndExplicitUlBindUl) {
    for (const char* fields : {"", R"(, "kinematic_formulation": "UL")",
                               R"(, "kinematic_formulation": "Auto")"}) {
        auto p = parse_json("kin_linear_ul.jsonc",
                            tet4_json(kLinearMaterial, fields));
        ASSERT_TRUE(p.ok) << fields;
        const prepare::Result result =
            prepare::prepare(p.data, formulation::AnalysisKind::NonlinearStatic);
        ASSERT_TRUE(result.ok) << (result.errors.empty() ? fields : result.errors.front());
        const auto* binding = first_binding(p.data);
        ASSERT_NE(binding, nullptr);
        EXPECT_EQ(binding->nonlinear_kernel, formulation::NonlinearKernel::Tet4UL);
        const bool explicit_ul = std::string(fields).find("UL") != std::string::npos;
        EXPECT_EQ(binding->kinematic_explicit, explicit_ul);
    }
}

TEST(KinematicFormulation, C3D4LinearExplicitTlRejected) {
    auto p = parse_json("kin_linear_tl.jsonc",
                        tet4_json(kLinearMaterial, R"(, "kinematic_formulation": "TL")"));
    ASSERT_TRUE(p.ok);
    const prepare::Result result =
        prepare::prepare(p.data, formulation::AnalysisKind::NonlinearStatic);
    EXPECT_FALSE(result.ok);
    EXPECT_TRUE(mentions(result, "Material-1"));
    EXPECT_TRUE(mentions(result, "C3D4"));
    EXPECT_TRUE(mentions(result, "TL"));
    EXPECT_TRUE(mentions(result, "kinematic_formulation"));
    EXPECT_TRUE(mentions(result, "jsonc:property.pid=1.kinematic_formulation"));
    EXPECT_EQ(prepare::plan(p.data.registry), nullptr);
}

TEST(KinematicFormulation, C3D4HyperfoamDefaultAndExplicitTlBindTl) {
    for (const char* fields : {"", R"(, "kinematic_formulation": "TL")",
                               R"(, "kinematic_formulation": "Auto")"}) {
        auto p = parse_json("kin_hyperfoam_tl.jsonc",
                            tet4_json(kHyperfoamMaterial, fields));
        ASSERT_TRUE(p.ok) << fields;
        const prepare::Result result =
            prepare::prepare(p.data, formulation::AnalysisKind::NonlinearStatic);
        ASSERT_TRUE(result.ok) << (result.errors.empty() ? fields : result.errors.front());
        const auto* binding = first_binding(p.data);
        ASSERT_NE(binding, nullptr);
        EXPECT_EQ(binding->nonlinear_kernel, formulation::NonlinearKernel::Tet4TL);
        const bool explicit_tl = std::string(fields).find("TL") != std::string::npos;
        EXPECT_EQ(binding->kinematic_explicit, explicit_tl);
        EXPECT_EQ(binding->material.law, prepare::MaterialLaw::Hyperfoam);
    }
}

TEST(KinematicFormulation, C3D4HyperfoamExplicitUlRejected) {
    auto p = parse_json("kin_hyperfoam_ul.jsonc",
                        tet4_json(kHyperfoamMaterial, R"(, "kinematic_formulation": "UL")"));
    ASSERT_TRUE(p.ok);
    const prepare::Result result =
        prepare::prepare(p.data, formulation::AnalysisKind::NonlinearStatic);
    EXPECT_FALSE(result.ok);
    EXPECT_TRUE(mentions(result, "Material-1"));
    EXPECT_TRUE(mentions(result, "C3D4"));
    EXPECT_TRUE(mentions(result, "UL"));
    EXPECT_TRUE(mentions(result, "jsonc:property.pid=1.kinematic_formulation"));
    EXPECT_EQ(prepare::plan(p.data.registry), nullptr);
}

TEST(KinematicFormulation, ExplicitKinematicRejectedOnOtherFormulation) {
    for (const char* value : {"UL", "TL"}) {
        auto p = parse_json(
            "kin_hex8.jsonc",
            hex8_json(kLinearMaterial,
                      std::string(R"(, "kinematic_formulation": ")") + value + R"(")"));
        ASSERT_TRUE(p.ok) << value;
        const prepare::Result result =
            prepare::prepare(p.data, formulation::AnalysisKind::NonlinearStatic);
        EXPECT_FALSE(result.ok) << value;
        EXPECT_TRUE(mentions(result, "C3D8R")) << value;
        EXPECT_TRUE(mentions(result, "Material-1")) << value;
        EXPECT_TRUE(mentions(result, value)) << value;
        EXPECT_TRUE(mentions(result, "jsonc:property.pid=1.kinematic_formulation"))
            << value;
    }
}

TEST(KinematicFormulation, ExplicitKinematicRejectedOutsideNonlinearStatic) {
    auto p = parse_json("kin_linear_static_tl.jsonc",
                        tet4_json(kLinearMaterial, R"(, "kinematic_formulation": "TL")"));
    ASSERT_TRUE(p.ok);
    const prepare::Result result =
        prepare::prepare(p.data, formulation::AnalysisKind::LinearStatic);
    EXPECT_FALSE(result.ok);
    EXPECT_TRUE(mentions(result, "linear static"));
    EXPECT_TRUE(mentions(result, "TL"));
    EXPECT_TRUE(mentions(result, "Material-1"));

    auto auto_case = parse_json("kin_linear_static_auto.jsonc",
                                tet4_json(kLinearMaterial, ""));
    ASSERT_TRUE(auto_case.ok);
    EXPECT_TRUE(prepare::prepare(auto_case.data,
                                 formulation::AnalysisKind::LinearStatic).ok);
}

TEST(KinematicFormulation, JsonRoundTripPreservesExplicitAutoAndAbsence) {
    auto explicit_auto = parse_json(
        "kin_roundtrip_auto.jsonc",
        tet4_json(kLinearMaterial, R"(, "kinematic_formulation": "Auto")"));
    ASSERT_TRUE(explicit_auto.ok);
    const fs::path exported = scratch_dir() / "kin_roundtrip_auto_out.jsonc";
    ASSERT_TRUE(JsonExporter::save(exported.string(), explicit_auto.data));
    const std::string text = read_text(exported);
    EXPECT_NE(text.find("\"kinematic_formulation\""), std::string::npos) << text;
    EXPECT_NE(text.find("\"Auto\""), std::string::npos) << text;

    auto reparsed = parse_json("kin_roundtrip_auto_re.jsonc", text);
    ASSERT_TRUE(reparsed.ok);
    const auto* declared = property_kinematic(reparsed.data);
    ASSERT_NE(declared, nullptr);
    EXPECT_EQ(declared->value, "Auto");
    const prepare::Result result = prepare::prepare(
        reparsed.data, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());
    const auto* binding = first_binding(reparsed.data);
    ASSERT_NE(binding, nullptr);
    EXPECT_EQ(binding->nonlinear_kernel, formulation::NonlinearKernel::Tet4UL);
    EXPECT_FALSE(binding->kinematic_explicit);

    // Absence must stay absent on export.
    auto absent = parse_json("kin_roundtrip_absent.jsonc",
                             tet4_json(kLinearMaterial, ""));
    ASSERT_TRUE(absent.ok);
    const fs::path absent_out = scratch_dir() / "kin_roundtrip_absent_out.jsonc";
    ASSERT_TRUE(JsonExporter::save(absent_out.string(), absent.data));
    EXPECT_EQ(read_text(absent_out).find("\"kinematic_formulation\""),
              std::string::npos);
}

TEST(KinematicFormulation, SameMaterialSharedByPropertiesAndReprepareClearsPlan) {
    const std::string json = std::string(R"({
  "analysis": [
    {"aid": 1, "analysis_type": "static", "nlgeom": true, "endtime": 1.0,
     "fixed_time_step": 0.1, "min_increment": 1e-5, "max_increment": 1.0}
  ],
  "boundary": [],
  "contact": [],
  "curve": [],
  "eleset": [],
  "load": [],
  "material": [)") + kLinearMaterial + R"(],
  "mesh": {
    "elements": [
      {"eid": 1, "etype": 304, "pid": 1, "nids": [1, 2, 3, 4]},
      {"eid": 2, "etype": 304, "pid": 2, "nids": [5, 6, 7, 8]}
    ],
    "nodes": [
      {"nid": 1, "x": 0.0, "y": 0.0, "z": 0.0},
      {"nid": 2, "x": 1.0, "y": 0.0, "z": 0.0},
      {"nid": 3, "x": 0.0, "y": 1.0, "z": 0.0},
      {"nid": 4, "x": 0.0, "y": 0.0, "z": 1.0},
      {"nid": 5, "x": 2.0, "y": 0.0, "z": 0.0},
      {"nid": 6, "x": 3.0, "y": 0.0, "z": 0.0},
      {"nid": 7, "x": 2.0, "y": 1.0, "z": 0.0},
      {"nid": 8, "x": 2.0, "y": 0.0, "z": 1.0}
    ]
  },
  "nodeset": [],
  "property": [
    {"pid": 1, "typeid": 1, "mid": 1, "integration_network": 1,
     "formulation": "C3D4", "kinematic_formulation": "UL"},
    {"pid": 2, "typeid": 1, "mid": 1, "integration_network": 1,
     "formulation": "C3D4"}
  ]
})";
    auto p = parse_json("kin_shared_material.jsonc", json);
    ASSERT_TRUE(p.ok);
    const prepare::Result ok =
        prepare::prepare(p.data, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(ok.ok) << (ok.errors.empty() ? "" : ok.errors.front());
    const prepare::SolvePlan* plan = prepare::plan(p.data.registry);
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->elements.size(), 2u);
    for (const auto& binding : plan->elements) {
        EXPECT_EQ(binding.nonlinear_kernel, formulation::NonlinearKernel::Tet4UL);
        EXPECT_EQ(binding.material.material, plan->elements.front().material.material);
    }
    EXPECT_TRUE(plan->elements[0].kinematic_explicit ||
                plan->elements[1].kinematic_explicit);
    EXPECT_FALSE(plan->elements[0].kinematic_explicit &&
                 plan->elements[1].kinematic_explicit);
    bool summary_explicit = false;
    bool summary_default = false;
    for (const auto& line : plan->summary) {
        if (line.find("[UL, explicit]") != std::string::npos) summary_explicit = true;
        if (line.find("[UL, default]") != std::string::npos) summary_default = true;
    }
    EXPECT_TRUE(summary_explicit);
    EXPECT_TRUE(summary_default);

    // Change one property's preference to an unsupported combination and
    // re-prepare: failure must clear the old plan.
    auto& registry = p.data.registry;
    for (auto e : registry.view<Component::PropertyID>()) {
        if (registry.get<Component::PropertyID>(e).value == 2) {
            registry.emplace_or_replace<Component::SolidKinematicFormulation>(
                e, Component::SolidKinematicFormulation{"TL", "test"});
        }
    }
    const prepare::Result failed =
        prepare::prepare(p.data, formulation::AnalysisKind::NonlinearStatic);
    EXPECT_FALSE(failed.ok);
    EXPECT_EQ(prepare::plan(registry), nullptr);
}

TEST(KinematicFormulation, ParserRejectsUnknownEnumAndAbaqusExportDiagnoses) {
    auto bad = parse_json("kin_bad_enum.jsonc",
                          tet4_json(kLinearMaterial,
                                    R"(, "kinematic_formulation": "XY")"));
    ASSERT_TRUE(bad.ok);
    EXPECT_TRUE(has_error_mentioning(bad.data, "kinematic_formulation"));
    EXPECT_FALSE(prepare::prepare(bad.data,
                                  formulation::AnalysisKind::NonlinearStatic).ok);

    auto p = parse_json("kin_abaqus_export.jsonc",
                        tet4_json(kHyperfoamMaterial,
                                  R"(, "kinematic_formulation": "TL")"));
    ASSERT_TRUE(p.ok);
    const fs::path out = scratch_dir() / "kin_abaqus_export.inp";
    ASSERT_TRUE(AbaqusExporter::save(out.string(), p.data));
    EXPECT_TRUE(has_error_mentioning(p.data, "kinematic_formulation"));
    EXPECT_TRUE(has_error_mentioning(p.data, "cannot be expressed in Abaqus input"));
}
