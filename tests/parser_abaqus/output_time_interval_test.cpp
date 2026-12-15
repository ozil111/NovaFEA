// output_time_interval_test.cpp
// Unit tests guarding the step-level *OUTPUT time parameters. Abaqus/Standard
// adjusts the automatic time increments to write output at the exact times
// dictated by TIME INTERVAL (TIME MARKS=YES, the default), so the declaration
// changes the increment path and must reach the solver instead of being
// dropped as a report-only keyword.
#include <gtest/gtest.h>

#include "DataContext.h"
#include "ModelDiagnostics.h"
#include "components/analysis_component.h"
#include "parser_abaqus/AbaqusParser.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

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
*STEP, NLGEOM=YES
*STATIC
0.1, 1.0, 1.0e-05, 1.0
*BOUNDARY
NFIX, 1, 3
)INP";

/// Writes a deck whose step carries the given *OUTPUT line and parses it.
bool parse_deck(const std::string& output_line, DataContext& data_context) {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "novafea_unit_tests";
    std::error_code ec;
    fs::create_directories(dir, ec);
    fs::path inp = dir / "output_time_interval.inp";

    std::ofstream out(inp, std::ios::binary | std::ios::trunc);
    out << kDeckHead;
    out << output_line << "\n";
    out << "*END STEP\n";
    out.close();
    if (!out) return false;

    const bool ok = AbaqusParser::parse(inp.string(), data_context);
    fs::remove(inp, ec);
    return ok;
}

const Component::ExactOutputTimes* exact_output_times(const DataContext& data_context) {
    const entt::entity e = data_context.analysis_entity;
    if (e == entt::null || !data_context.registry.valid(e)) return nullptr;
    if (!data_context.registry.all_of<Component::ExactOutputTimes>(e)) return nullptr;
    return &data_context.registry.get<Component::ExactOutputTimes>(e);
}

bool has_diagnostic_error(const DataContext& data_context) {
    const model::Diagnostics* diagnostics =
        model::find_diagnostics(data_context.registry);
    return diagnostics != nullptr && diagnostics->has_errors();
}

} // namespace

// TIME INTERVAL with the default TIME MARKS=YES requests exact output times;
// the requirement must survive the import.
TEST(AbaqusParserOutputTime, TimeIntervalIsImported) {
    DataContext data_context;
    ASSERT_TRUE(parse_deck("*OUTPUT, FIELD, VARIABLE=PRESELECT, TIME INTERVAL=0.1",
                           data_context));

    const Component::ExactOutputTimes* times = exact_output_times(data_context);
    ASSERT_NE(times, nullptr);
    ASSERT_EQ(1u, times->intervals.size());
    EXPECT_DOUBLE_EQ(0.1, times->intervals.front());
}

// TIME MARKS=NO writes output at the increment after each time mark without
// adjusting the increments, so no exact output times may be requested.
TEST(AbaqusParserOutputTime, TimeMarksNoRequestsNoExactTimes) {
    DataContext data_context;
    ASSERT_TRUE(parse_deck(
        "*OUTPUT, FIELD, VARIABLE=PRESELECT, TIME INTERVAL=0.1, TIME MARKS=NO",
        data_context));

    EXPECT_EQ(exact_output_times(data_context), nullptr);
}

// Report-only output requests without time parameters do not constrain the
// increment path.
TEST(AbaqusParserOutputTime, OutputWithoutTimeParameterRequestsNoExactTimes) {
    DataContext data_context;
    ASSERT_TRUE(parse_deck("*OUTPUT, FIELD, VARIABLE=PRESELECT", data_context));

    EXPECT_EQ(exact_output_times(data_context), nullptr);
    EXPECT_FALSE(has_diagnostic_error(data_context));
}

// NUMBER INTERVAL also makes Abaqus/Standard adjust the increments; it is not
// implemented, so the declaration must be reported instead of silently
// dropped.
TEST(AbaqusParserOutputTime, NumberIntervalIsRejected) {
    DataContext data_context;
    ASSERT_TRUE(parse_deck("*OUTPUT, FIELD, VARIABLE=PRESELECT, NUMBER INTERVAL=10",
                           data_context));

    EXPECT_EQ(exact_output_times(data_context), nullptr);
    EXPECT_TRUE(has_diagnostic_error(data_context));
}
