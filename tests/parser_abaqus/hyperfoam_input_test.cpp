// tests/parser_abaqus/hyperfoam_input_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "DataContext.h"
#include "ModelDiagnostics.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "element/FormulationRegistry.h"
#include "exporter_abaqus/AbaqusExporter.h"
#include "exporter_json/JsonExporter.h"
#include "parser_abaqus/AbaqusParser.h"
#include "parser_json/JsonParser.h"
#include "prepare/PrepareAnalysis.h"

namespace {

namespace fs = std::filesystem;

fs::path scratch_dir() {
    const fs::path dir = fs::temp_directory_path() / "novafea_unit_tests";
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

std::string material_deck(const std::string& hyperfoam_block) {
    return "*NODE\n1, 0, 0, 0\n2, 1, 0, 0\n3, 0, 1, 0\n4, 0, 0, 1\n"
           "*ELEMENT, TYPE=C3D4\n1, 1, 2, 3, 4\n"
           "*ELSET, ELSET=EALL\n1\n"
           "*MATERIAL, NAME=MAT-1\n" + hyperfoam_block +
           "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1\n,\n";
}

std::string step_deck() {
    return "*AMPLITUDE, NAME=AMP-1\n0.0, 0.0, 1.0, 1.0\n"
           "*STEP, NAME=Step-1, NLGEOM=YES\n*STATIC\n0.1, 1.0, 1.0e-05, 1.0\n"
           "*BOUNDARY\n1, 1, 3, 0.0\n2, 2, 3, 0.0\n"
           "*BOUNDARY, AMPLITUDE=AMP-1\n2, 1, 1, -0.5\n"
           "*BOUNDARY\n3, 1, 1, 0.0\n3, 3, 3, 0.0\n4, 1, 2, 0.0\n"
           "*END STEP\n";
}

entt::entity hyperfoam_material(const entt::registry& registry) {
    auto view = registry.view<const Component::HyperfoamParams>();
    return view.begin() == view.end() ? entt::null : *view.begin();
}

void expect_terms(const Component::HyperfoamParams& p,
                  const std::vector<Component::HyperfoamTerm>& expected) {
    ASSERT_EQ(p.terms.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_DOUBLE_EQ(p.terms[i].mu, expected[i].mu);
        EXPECT_DOUBLE_EQ(p.terms[i].alpha, expected[i].alpha);
        EXPECT_DOUBLE_EQ(p.terms[i].nu, expected[i].nu);
    }
}

bool has_error_mentioning(const DataContext& data, const std::string& needle) {
    const model::Diagnostics* diag = model::find_diagnostics(data.registry);
    if (diag == nullptr) return false;
    for (const auto& issue : diag->issues) {
        if (issue.severity != model::Severity::Error) continue;
        if (issue.message.find(needle) != std::string::npos ||
            issue.subject.find(needle) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

TEST(HyperfoamInput, N2RoundTripPreservesDistinctNuOrder) {
    const std::vector<Component::HyperfoamTerm> expected{
        {1.0, 2.0, 0.1}, {0.5, 4.0, 0.35}};
    const fs::path inp = write_text(
        "hyperfoam_n2_order.inp",
        material_deck("*HYPERFOAM, N=2\n1, 2, 0.5, 4, 0.1, 0.35\n") + step_deck());

    DataContext abaqus;
    ASSERT_TRUE(AbaqusParser::parse(inp.string(), abaqus));
    const entt::entity mat = hyperfoam_material(abaqus.registry);
    ASSERT_TRUE(mat != entt::null);
    ASSERT_TRUE(abaqus.registry.all_of<Component::HyperfoamParams>(mat));
    ASSERT_TRUE(abaqus.registry.all_of<Component::MaterialName>(mat));
    EXPECT_EQ(abaqus.registry.get<Component::MaterialName>(mat).value, "MAT-1");
    EXPECT_EQ(abaqus.registry.get<Component::MaterialModel>(mat).value, "Hyperfoam");
    const auto& terms = abaqus.registry.get<Component::HyperfoamParams>(mat).terms;
    expect_terms(abaqus.registry.get<Component::HyperfoamParams>(mat), expected);
    EXPECT_DOUBLE_EQ(terms[0].nu, 0.1);
    EXPECT_DOUBLE_EQ(terms[1].nu, 0.35);

    // JSON round trip (typeid 104).
    const fs::path json_path = scratch_dir() / "hyperfoam_n2_order.jsonc";
    ASSERT_TRUE(JsonExporter::save(json_path.string(), abaqus));
    DataContext json_ctx;
    ASSERT_TRUE(JsonParser::parse(json_path.string(), json_ctx));
    const entt::entity jmat = hyperfoam_material(json_ctx.registry);
    ASSERT_TRUE(jmat != entt::null);
    EXPECT_EQ(json_ctx.registry.get<Component::MaterialModel>(jmat).value, "Hyperfoam");
    expect_terms(json_ctx.registry.get<Component::HyperfoamParams>(jmat), expected);

    // Abaqus round trip: N=2 writes mu1,alpha1,mu2,alpha2,nu1,nu2.
    const fs::path exported = scratch_dir() / "hyperfoam_n2_order_export.inp";
    ASSERT_TRUE(AbaqusExporter::save(exported.string(), abaqus));
    DataContext reimported;
    ASSERT_TRUE(AbaqusParser::parse(exported.string(), reimported));
    const entt::entity rmat = hyperfoam_material(reimported.registry);
    ASSERT_TRUE(rmat != entt::null);
    expect_terms(reimported.registry.get<Component::HyperfoamParams>(rmat), expected);
}

TEST(HyperfoamInput, OmittedNuDefaultsToZeroAndDefaultOrderIsOne) {
    const fs::path inp = write_text(
        "hyperfoam_nu_default.inp",
        material_deck("*HYPERFOAM\n2.5, 1.5\n") + step_deck());
    DataContext ctx;
    ASSERT_TRUE(AbaqusParser::parse(inp.string(), ctx));
    const entt::entity mat = hyperfoam_material(ctx.registry);
    ASSERT_TRUE(mat != entt::null);
    expect_terms(ctx.registry.get<Component::HyperfoamParams>(mat),
                 {{2.5, 1.5, 0.0}});
}

TEST(HyperfoamInput, RejectsUnsupportedHyperfoamDeclarations) {
    struct BadCase {
        const char* name;
        const char* block;
        const char* needle;
    };
    const BadCase cases[] = {
        {"hyperfoam_n3.inp", "*HYPERFOAM, N=3\n1,2,0.1,1,2,0.1,1,2,0.1\n", "order N=3"},
        {"hyperfoam_testdata.inp", "*HYPERFOAM, TEST DATA\n1,2,0.1\n", "TEST DATA"},
        {"hyperfoam_two_lines.inp", "*HYPERFOAM, N=1\n1,2,0.2\n1,2,0.3\n",
         "data line"},
        {"hyperfoam_empty.inp", "*HYPERFOAM, N=1\n", "without direct coefficient"},
        {"hyperfoam_bad_count.inp", "*HYPERFOAM, N=2\n1,2,0.5\n", "expects 4"},
    };
    for (const auto& c : cases) {
        const fs::path inp = write_text(c.name, material_deck(c.block) + step_deck());
        DataContext ctx;
        ASSERT_TRUE(AbaqusParser::parse(inp.string(), ctx)) << c.name;
        EXPECT_TRUE(has_error_mentioning(ctx, c.needle)) << c.name;
        EXPECT_TRUE(has_error_mentioning(ctx, "MAT-1")) << c.name;
        const prepare::Result result =
            prepare::prepare(ctx, formulation::AnalysisKind::NonlinearStatic);
        EXPECT_FALSE(result.ok) << c.name;
        EXPECT_TRUE(hyperfoam_material(ctx.registry) == entt::null) << c.name;
    }
}

TEST(HyperfoamInput, JsonNuMustBeArrayMatchingN) {
    const auto parse_json = [](const std::string& name, const std::string& nu_field) {
        const fs::path path = write_text(
            name,
            "{\"material\":[{\"mid\":1,\"typeid\":104,\"rho\":0.0,"
            "\"mu\":[1.0],\"alpha\":[2.0]" + nu_field + "}]}");
        DataContext ctx;
        return JsonParser::parse(path.string(), ctx);
    };

    // Omitted nu is the only case that defaults each term to zero.
    {
        const fs::path path = write_text(
            "hyperfoam_json_nu_omitted.json",
            "{\"material\":[{\"mid\":1,\"typeid\":104,\"rho\":0.0,"
            "\"mu\":[1.0],\"alpha\":[2.0]}]}");
        DataContext ctx;
        ASSERT_TRUE(JsonParser::parse(path.string(), ctx));
        const entt::entity mat = hyperfoam_material(ctx.registry);
        ASSERT_TRUE(mat != entt::null);
        expect_terms(ctx.registry.get<Component::HyperfoamParams>(mat),
                     {{1.0, 2.0, 0.0}});
    }
    {
        const fs::path path = write_text(
            "hyperfoam_json_nu_array.json",
            "{\"material\":[{\"mid\":1,\"typeid\":104,\"rho\":0.0,"
            "\"mu\":[1.0],\"alpha\":[2.0],\"nu\":[0.2]}]}");
        DataContext ctx;
        ASSERT_TRUE(JsonParser::parse(path.string(), ctx));
        const entt::entity mat = hyperfoam_material(ctx.registry);
        ASSERT_TRUE(mat != entt::null);
        expect_terms(ctx.registry.get<Component::HyperfoamParams>(mat),
                     {{1.0, 2.0, 0.2}});
    }
    EXPECT_FALSE(parse_json("hyperfoam_json_nu_scalar.json", ",\"nu\":0.2"));
    EXPECT_FALSE(parse_json("hyperfoam_json_nu_empty.json", ",\"nu\":[]"));
    EXPECT_FALSE(parse_json("hyperfoam_json_nu_short.json", ",\"nu\":[0.1,0.2]"));
    EXPECT_FALSE(parse_json("hyperfoam_json_nu_null.json", ",\"nu\":null"));
}

TEST(HyperfoamPrepare, BindsTet4HyperfoamAndRejectsOtherCombinations) {
    const fs::path good = write_text(
        "hyperfoam_prepare_good.inp",
        material_deck("*HYPERFOAM, N=1\n1, 2, 0.2\n") + step_deck());
    DataContext data;
    ASSERT_TRUE(AbaqusParser::parse(good.string(), data));
    const prepare::Result ok =
        prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(ok.ok) << (ok.errors.empty() ? "" : ok.errors.front());
    const prepare::SolvePlan* plan = prepare::plan(data.registry);
    ASSERT_NE(plan, nullptr);
    const entt::entity element =
        data.registry.view<Component::ElementUid>().front();
    const prepare::ElementBinding* binding = plan->binding(element);
    ASSERT_NE(binding, nullptr);
    EXPECT_EQ(binding->nonlinear_kernel,
              formulation::NonlinearKernel::Tet4TL);
    EXPECT_EQ(binding->material.law, prepare::MaterialLaw::Hyperfoam);
    EXPECT_TRUE(binding->material.hyperfoam);
    EXPECT_FALSE(binding->material.hyperelastic);

    // Linear static must reject Hyperfoam with material/formulation/analysis.
    const prepare::Result linear =
        prepare::prepare(data, formulation::AnalysisKind::LinearStatic);
    EXPECT_FALSE(linear.ok);
    ASSERT_FALSE(linear.errors.empty());
    const std::string& msg = linear.errors.front();
    EXPECT_NE(msg.find("MAT-1"), std::string::npos) << msg;
    EXPECT_NE(msg.find("C3D4"), std::string::npos) << msg;
    EXPECT_NE(msg.find("linear static"), std::string::npos) << msg;

    // Re-prepare after swapping in ReducedPolynomial must reject C3D4.
    const entt::entity mat = hyperfoam_material(data.registry);
    ASSERT_TRUE(mat != entt::null);
    for (auto e : data.registry.view<Component::MaterialID>()) {
        data.registry.remove<Component::HyperfoamParams>(e);
        Component::ReducedPolynomialParams rp;
        rp.c_i0 = {1.0};
        rp.d_i = {0.1};
        data.registry.emplace<Component::ReducedPolynomialParams>(e, rp);
    }
    const prepare::Result reduced =
        prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic);
    EXPECT_FALSE(reduced.ok);
    EXPECT_FALSE(reduced.errors.empty());
    if (!reduced.errors.empty()) {
        EXPECT_NE(reduced.errors.front().find("ReducedPolynomial"),
                  std::string::npos)
            << reduced.errors.front();
    }
}

TEST(HyperfoamPrepare, BindsC3D8RHyperfoamAndRejectsInvalidParameters) {
    const std::string hex_deck =
        "*NODE\n1,0,0,0\n2,1,0,0\n3,1,1,0\n4,0,1,0\n5,0,0,1\n6,1,0,1\n"
        "7,1,1,1\n8,0,1,1\n*ELEMENT, TYPE=C3D8R\n1,1,2,3,4,5,6,7,8\n"
        "*ELSET, ELSET=EALL\n1\n*MATERIAL, NAME=MAT-1\n"
        "*HYPERFOAM, N=1\n1, 2, 0.2\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1\n,\n"
        "*STEP, NAME=Step-1, NLGEOM=YES\n*STATIC\n0.1,1.0,1.0e-5,1.0\n*END STEP\n";
    const fs::path hex = write_text("hyperfoam_c3d8r_bind.inp", hex_deck);
    DataContext hex_ctx;
    ASSERT_TRUE(AbaqusParser::parse(hex.string(), hex_ctx));
    const prepare::Result hex_result =
        prepare::prepare(hex_ctx, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(hex_result.ok)
        << (hex_result.errors.empty() ? "" : hex_result.errors.front());
    const prepare::SolvePlan* hex_plan = prepare::plan(hex_ctx.registry);
    ASSERT_NE(hex_plan, nullptr);
    const entt::entity hex_elem =
        hex_ctx.registry.view<Component::ElementUid>().front();
    const prepare::ElementBinding* hex_binding = hex_plan->binding(hex_elem);
    ASSERT_NE(hex_binding, nullptr);
    EXPECT_EQ(hex_binding->nonlinear_kernel,
              formulation::NonlinearKernel::C3D8RHyperfoam);
    EXPECT_EQ(hex_binding->material.law, prepare::MaterialLaw::Hyperfoam);

    const fs::path bad_nu = write_text(
        "hyperfoam_bad_nu.inp",
        material_deck("*HYPERFOAM, N=1\n1, 2, 0.5\n") + step_deck());
    DataContext bad_ctx;
    ASSERT_TRUE(AbaqusParser::parse(bad_nu.string(), bad_ctx));
    const prepare::Result bad_result =
        prepare::prepare(bad_ctx, formulation::AnalysisKind::NonlinearStatic);
    EXPECT_FALSE(bad_result.ok);
    ASSERT_FALSE(bad_result.errors.empty());
    EXPECT_NE(bad_result.errors.front().find("singular nu"), std::string::npos)
        << bad_result.errors.front();
}
