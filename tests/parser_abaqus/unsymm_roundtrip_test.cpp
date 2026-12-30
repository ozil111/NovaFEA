// tests/parser_abaqus/unsymm_roundtrip_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// *STEP, UNSYMM 的三态 (缺省 Auto / NO / YES) 必须经 INP 解析、Abaqus 导出
// 与 JSONC 往返完整保留; 缺省与显式 NO、缺省与 YES 不得混淆, 非法值报错。

#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "DataContext.h"
#include "ModelDiagnostics.h"
#include "components/analysis_component.h"
#include "exporter_abaqus/AbaqusExporter.h"
#include "exporter_json/JsonExporter.h"
#include "parser_abaqus/AbaqusParser.h"
#include "parser_json/JsonParser.h"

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

fs::path scratch_dir() {
    const fs::path dir = fs::temp_directory_path() / "novafea_unit_tests";
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir;
}

std::string step_with_unsymm(const char* unsymm_param) {
    std::string step = "*STEP, NLGEOM=YES";
    if (unsymm_param != nullptr) {
        step += ", UNSYMM=";
        step += unsymm_param;
    }
    step += "\n*STATIC\n0.1, 1.0, 1.0e-05, 1.0\n*BOUNDARY\nNFIX, 1, 3\n*END STEP\n";
    return step;
}

fs::path write_deck(const std::string& name, const char* unsymm_param) {
    const fs::path path = scratch_dir() / (name + ".inp");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << kDeckHead << step_with_unsymm(unsymm_param);
    out.close();
    return path;
}

bool has_error_mentioning(const DataContext& data, const std::string& needle) {
    const model::Diagnostics* diagnostics = model::find_diagnostics(data.registry);
    if (diagnostics == nullptr) return false;
    for (const auto& issue : diagnostics->issues) {
        if (issue.severity != model::Severity::Error) continue;
        if (issue.message.find(needle) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

TEST(AbaqusParserUnsymm, ParsesOmittedNoAndYesAsDistinctStates) {
    struct Case {
        const char* param;
        Component::UnsymmMode expected;
    };
    const Case cases[] = {
        {nullptr, Component::UnsymmMode::Auto},
        {"NO", Component::UnsymmMode::Symmetric},
        {"YES", Component::UnsymmMode::Unsymmetric},
    };
    for (const auto& item : cases) {
        DataContext data;
        const fs::path deck = write_deck("unsymm_parse", item.param);
        ASSERT_TRUE(AbaqusParser::parse(deck.string(), data));
        ASSERT_TRUE(data.analysis_entity != entt::null);
        ASSERT_TRUE(data.registry.all_of<Component::UnsymmControl>(data.analysis_entity));
        EXPECT_EQ(data.registry.get<Component::UnsymmControl>(data.analysis_entity).mode,
                  item.expected);
        std::error_code ec;
        fs::remove(deck, ec);
    }
}

TEST(AbaqusParserUnsymm, RejectsInvalidUnsymmValue) {
    DataContext data;
    const fs::path deck = write_deck("unsymm_invalid", "MAYBE");
    ASSERT_TRUE(AbaqusParser::parse(deck.string(), data));
    EXPECT_TRUE(has_error_mentioning(data, "UNSYMM"));
    std::error_code ec;
    fs::remove(deck, ec);
}

TEST(AbaqusExporterUnsymm, PreservesExplicitUnsymmRoundTrip) {
    const std::array<const char*, 3> parameters = {nullptr, "NO", "YES"};
    for (const char* param : parameters) {
        DataContext source;
        const fs::path deck = write_deck("unsymm_inp_source", param);
        ASSERT_TRUE(AbaqusParser::parse(deck.string(), source));
        const Component::UnsymmMode expected =
            param == nullptr ? Component::UnsymmMode::Auto
            : std::string(param) == "NO" ? Component::UnsymmMode::Symmetric
                                         : Component::UnsymmMode::Unsymmetric;

        const fs::path exported = scratch_dir() / "unsymm_exported.inp";
        ASSERT_TRUE(AbaqusExporter::save(exported.string(), source));
        DataContext reimported;
        ASSERT_TRUE(AbaqusParser::parse(exported.string(), reimported));
        ASSERT_TRUE(reimported.registry.all_of<Component::UnsymmControl>(
            reimported.analysis_entity));
        EXPECT_EQ(reimported.registry.get<Component::UnsymmControl>(
                      reimported.analysis_entity).mode,
                  expected);

        std::error_code ec;
        fs::remove(deck, ec);
        fs::remove(exported, ec);
    }
}

TEST(JsonExporterUnsymm, PreservesOmittedNoAndYesAcrossJsonc) {
    const std::array<const char*, 3> parameters = {nullptr, "NO", "YES"};
    for (const char* param : parameters) {
        DataContext source;
        const fs::path deck = write_deck("unsymm_json_source", param);
        ASSERT_TRUE(AbaqusParser::parse(deck.string(), source));
        const fs::path json_path = scratch_dir() / "unsymm_roundtrip.jsonc";
        ASSERT_TRUE(JsonExporter::save(json_path.string(), source));

        DataContext reimported;
        ASSERT_TRUE(JsonParser::parse(json_path.string(), reimported));
        ASSERT_TRUE(reimported.analysis_entity != entt::null);
        if (param == nullptr) {
            // 缺省 Auto 不写 unsymm 键, 回读后也不产生显式策略。
            EXPECT_FALSE(reimported.registry.all_of<Component::UnsymmControl>(
                reimported.analysis_entity));
        } else {
            ASSERT_TRUE(reimported.registry.all_of<Component::UnsymmControl>(
                reimported.analysis_entity));
            const Component::UnsymmMode expected =
                std::string(param) == "NO" ? Component::UnsymmMode::Symmetric
                                           : Component::UnsymmMode::Unsymmetric;
            EXPECT_EQ(reimported.registry.get<Component::UnsymmControl>(
                          reimported.analysis_entity).mode,
                      expected);
        }

        std::error_code ec;
        fs::remove(deck, ec);
        fs::remove(json_path, ec);
    }
}

TEST(JsonParserUnsymm, RejectsNonBooleanUnsymm) {
    DataContext source;
    const fs::path deck = write_deck("unsymm_json_invalid_source", "YES");
    ASSERT_TRUE(AbaqusParser::parse(deck.string(), source));
    const fs::path json_path = scratch_dir() / "unsymm_invalid.jsonc";
    ASSERT_TRUE(JsonExporter::save(json_path.string(), source));
    std::string text;
    {
        std::ifstream in(json_path, std::ios::binary);
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const std::string needle = "\"unsymm\": true";
    const auto pos = text.find(needle);
    ASSERT_NE(pos, std::string::npos);
    text.replace(pos, needle.size(), "\"unsymm\": \"YES\"");
    {
        std::ofstream out(json_path, std::ios::binary | std::ios::trunc);
        out << text;
    }
    DataContext reimported;
    EXPECT_TRUE(JsonParser::parse(json_path.string(), reimported));
    EXPECT_TRUE(has_error_mentioning(reimported, "unsymm must be a boolean"));
    std::error_code ec;
    fs::remove(deck, ec);
    fs::remove(json_path, ec);
}
