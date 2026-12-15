// tests/exporter_abaqus/abaqus_export_roundtrip_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// Format-boundary preservation (docs/design.md P1): 导入/导出必须保留已承诺
// 支持的求解语义。静力步的分析控制 (EXTRAPOLATION、DIRECT、最小/最大增量、
// *CONTROLS 的 FIELD 判据与 TIME INCREMENTATION 的 D_E) 影响非线性求解,
// 导出时不得静默丢弃; 无法在 .inp 中表示的设置必须显式诊断。

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "DataContext.h"
#include "ModelDiagnostics.h"
#include "components/analysis_component.h"
#include "exporter_abaqus/AbaqusExporter.h"
#include "parser_abaqus/AbaqusParser.h"

namespace {

namespace fs = std::filesystem;

constexpr const char* kDeckHead = R"INP(*NODE
1,0,0,0
2,1,0,0
3,1,1,0
4,0,1,0
5,0,0,1
6,1,0,1
7,1,1,1
8,0,1,1
*ELEMENT, TYPE=C3D8R
1,1,2,3,4,5,6,7,8
*ELSET, ELSET=EALL
1
*NSET, NSET=NFIX
1,2,3,4
*MATERIAL, NAME=MAT-1
*ELASTIC
21000000, 0.3
*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1
,
)INP";

constexpr const char* kControlledStep = R"INP(*STEP, NLGEOM=YES, EXTRAPOLATION=NO
*STATIC, DIRECT
0.1, 1.0, 1.0e-05, 0.25
*CONTROLS, PARAMETERS=FIELD
0.002, 0.02, 0.03, 0.0, , 1.0e-06, 0.002, 1.0e-07
*CONTROLS, PARAMETERS=TIME INCREMENTATION
,,,,,
,,,
,,,,,0.25
*BOUNDARY
NFIX, 1, 3
*END STEP
)INP";

fs::path scratch_dir() {
    const fs::path dir = fs::temp_directory_path() / "novafea_unit_tests";
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir;
}

fs::path write_deck(const std::string& name, const std::string& step_body) {
    const fs::path path = scratch_dir() / (name + ".inp");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << kDeckHead << step_body;
    out.close();
    return path;
}

std::string read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

bool has_error_mentioning(const DataContext& data_context, const std::string& needle) {
    const model::Diagnostics* diagnostics =
        model::find_diagnostics(data_context.registry);
    if (diagnostics == nullptr) return false;
    for (const auto& issue : diagnostics->issues) {
        if (issue.severity != model::Severity::Error) continue;
        if (issue.message.find(needle) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

// 导出再导入后, 静力步的控制与原模型一致。
TEST(AbaqusExporterRoundTrip, PreservesSupportedStaticAnalysisControls) {
    DataContext source;
    const fs::path source_deck = write_deck("export_controls_source", kControlledStep);
    ASSERT_TRUE(AbaqusParser::parse(source_deck.string(), source));

    const fs::path exported = scratch_dir() / "export_controls_source_export.inp";
    ASSERT_TRUE(AbaqusExporter::save(exported.string(), source));
    const model::Diagnostics* diagnostics = model::find_diagnostics(source.registry);
    ASSERT_NE(diagnostics, nullptr);
    EXPECT_FALSE(diagnostics->has_errors())
        << "a fully representable model must not record an export error";

    DataContext reimported;
    ASSERT_TRUE(AbaqusParser::parse(exported.string(), reimported));

    const entt::entity ea = source.analysis_entity;
    const entt::entity eb = reimported.analysis_entity;
    ASSERT_TRUE(ea != entt::null);
    ASSERT_TRUE(eb != entt::null);
    const auto& a = source.registry;
    const auto& b = reimported.registry;

    ASSERT_TRUE(a.all_of<Component::ExtrapolationControl>(ea));
    ASSERT_TRUE(b.all_of<Component::ExtrapolationControl>(eb));
    EXPECT_FALSE(a.get<Component::ExtrapolationControl>(ea).enabled);
    EXPECT_EQ(a.get<Component::ExtrapolationControl>(ea).enabled,
              b.get<Component::ExtrapolationControl>(eb).enabled);
    EXPECT_DOUBLE_EQ(a.get<Component::ExtrapolationControl>(ea).min_increment_ratio,
                     b.get<Component::ExtrapolationControl>(eb).min_increment_ratio);

    ASSERT_TRUE(a.all_of<Component::DirectIncrement>(ea));
    ASSERT_TRUE(b.all_of<Component::DirectIncrement>(eb));
    EXPECT_TRUE(a.get<Component::DirectIncrement>(ea).value);
    EXPECT_EQ(a.get<Component::DirectIncrement>(ea).value,
              b.get<Component::DirectIncrement>(eb).value);

    ASSERT_TRUE(a.all_of<Component::MinTimeStep>(ea));
    ASSERT_TRUE(b.all_of<Component::MinTimeStep>(eb));
    EXPECT_DOUBLE_EQ(a.get<Component::MinTimeStep>(ea).value,
                     b.get<Component::MinTimeStep>(eb).value);
    ASSERT_TRUE(a.all_of<Component::MaxTimeStep>(ea));
    ASSERT_TRUE(b.all_of<Component::MaxTimeStep>(eb));
    EXPECT_DOUBLE_EQ(a.get<Component::MaxTimeStep>(ea).value,
                     b.get<Component::MaxTimeStep>(eb).value);

    ASSERT_TRUE(a.all_of<Component::ConvergenceControl>(ea));
    ASSERT_TRUE(b.all_of<Component::ConvergenceControl>(eb));
    const auto& ca = a.get<Component::ConvergenceControl>(ea);
    const auto& cb = b.get<Component::ConvergenceControl>(eb);
    EXPECT_DOUBLE_EQ(ca.residual_ratio, cb.residual_ratio);
    EXPECT_DOUBLE_EQ(ca.correction_ratio, cb.correction_ratio);
    EXPECT_DOUBLE_EQ(ca.initial_avg_flux, cb.initial_avg_flux);
    EXPECT_DOUBLE_EQ(ca.user_avg_flux, cb.user_avg_flux);
    EXPECT_DOUBLE_EQ(ca.flux_epsilon, cb.flux_epsilon);
    EXPECT_DOUBLE_EQ(ca.zero_flux_correction, cb.zero_flux_correction);
    EXPECT_DOUBLE_EQ(ca.linear_residual_ratio, cb.linear_residual_ratio);

    std::error_code ec;
    fs::remove(source_deck, ec);
    fs::remove(exported, ec);
}

// zero_flux_residual 在 *CONTROLS, PARAMETERS=FIELD 数据行没有对应项:
// 非默认值无法表示, 必须诊断而不是静默丢弃。
TEST(AbaqusExporterRoundTrip, DiagnosesUnrepresentableZeroFluxResidual) {
    DataContext data;
    const fs::path deck = write_deck("export_zero_flux", kControlledStep);
    ASSERT_TRUE(AbaqusParser::parse(deck.string(), data));
    data.registry.get<Component::ConvergenceControl>(data.analysis_entity)
        .zero_flux_residual = 5.0e-4;  // 解析器不会从 .inp 读回该项

    const fs::path exported = scratch_dir() / "export_zero_flux_export.inp";
    ASSERT_TRUE(AbaqusExporter::save(exported.string(), data));
    EXPECT_TRUE(has_error_mentioning(data, "zero_flux_residual"));

    std::error_code ec;
    fs::remove(deck, ec);
    fs::remove(exported, ec);
}

// 未声明收敛判据的模型依赖求解器原有紧容差判据, 而导入 *STATIC 总会声明
// Abaqus 判据: 往返会改变判据, 必须诊断。
TEST(AbaqusExporterRoundTrip, DiagnosesUndeclaredConvergenceCriteria) {
    DataContext data;
    const fs::path deck = write_deck("export_no_criteria", kControlledStep);
    ASSERT_TRUE(AbaqusParser::parse(deck.string(), data));
    data.registry.erase<Component::ConvergenceControl>(data.analysis_entity);

    const fs::path exported = scratch_dir() / "export_no_criteria_export.inp";
    ASSERT_TRUE(AbaqusExporter::save(exported.string(), data));
    EXPECT_TRUE(has_error_mentioning(data, "declares no convergence criteria"));

    std::error_code ec;
    fs::remove(deck, ec);
    fs::remove(exported, ec);
}

// 静力步必须写成 *STATIC: 否则往返后变成显式分析, 控制也无法读回。
TEST(AbaqusExporterRoundTrip, StaticAnalysisIsExportedAsStaticStep) {
    DataContext data;
    const fs::path deck = write_deck("export_static_step", kControlledStep);
    ASSERT_TRUE(AbaqusParser::parse(deck.string(), data));

    const fs::path exported = scratch_dir() / "export_static_step_export.inp";
    ASSERT_TRUE(AbaqusExporter::save(exported.string(), data));
    const std::string content = read_file(exported);

    EXPECT_NE(content.find("*STATIC"), std::string::npos);
    EXPECT_EQ(content.find("*DYNAMIC"), std::string::npos);
    EXPECT_NE(content.find("EXTRAPOLATION=NO"), std::string::npos);
    EXPECT_NE(content.find("*CONTROLS, PARAMETERS=FIELD"), std::string::npos);
    EXPECT_NE(content.find("*CONTROLS, PARAMETERS=TIME INCREMENTATION"),
              std::string::npos);

    std::error_code ec;
    fs::remove(deck, ec);
    fs::remove(exported, ec);
}
