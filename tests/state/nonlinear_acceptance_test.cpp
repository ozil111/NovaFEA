// tests/state/nonlinear_acceptance_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// 非线性静力接受契约验收 (docs/state.md 第 3 节):
//   - 所有终止出口都不得留下活动试算;
//   - ALM 乘子修正量超差且外层次数用尽时必须拒绝本次尝试
//     (自动增量模式缩步重试, DIRECT 模式终止失败);
//   - 被拒绝的尝试不得推进已接受状态。

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "DataContext.h"
#include "element/FormulationRegistry.h"
#include "nonlinearstatic_runner.h"
#include "parser_json/JsonParser.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

namespace {

// 一个 C3D8R 立方体: 底部固定, 顶面受 z 向力。初始增量低于最小增量,
// 因此第一次尝试就落在“候选步长低于下限”的终止出口上。
const char* kStepBelowMinModel = R"({
  "material": [{"mid":1, "typeid":1, "rho":1000.0, "E":2.0e7, "nu":0.3}],
  "property": [{"pid":1, "typeid":1, "mid":1}],
  "mesh": {
    "nodes": [
      {"nid":1, "x":0.0, "y":0.0, "z":0.0},
      {"nid":2, "x":1.0, "y":0.0, "z":0.0},
      {"nid":3, "x":1.0, "y":1.0, "z":0.0},
      {"nid":4, "x":0.0, "y":1.0, "z":0.0},
      {"nid":5, "x":0.0, "y":0.0, "z":1.0},
      {"nid":6, "x":1.0, "y":0.0, "z":1.0},
      {"nid":7, "x":1.0, "y":1.0, "z":1.0},
      {"nid":8, "x":0.0, "y":1.0, "z":1.0}
    ],
    "elements": [
      {"eid":1, "etype":308, "pid":1, "nids":[1, 2, 3, 4, 5, 6, 7, 8]}
    ]
  },
  "nodeset": [
    {"nsid":1, "name":"base", "nids":[1, 2, 3, 4]},
    {"nsid":2, "name":"top",  "nids":[5, 6, 7, 8]}
  ],
  "boundary": [{"bid":1, "typeid":1, "nsid":1, "dof":"all", "value":0.0}],
  "load": [{"lid":1, "typeid":1, "nsid":2, "dof":"z", "value":-1000.0}],
  "analysis": [{"aid":1, "analysis_type":"static", "nlgeom":true,
                "endtime":1.0, "fixed_time_step":0.05, "min_increment":0.5}]
})";

// 增广拉格朗日接触无法收敛的模型: 弹性块 A 的底面节点与墙块 B 全部固定,
// 且底面初始贯入墙顶 1e-3。接触力只作用在受约束自由度上, Newton 每次都收敛,
// 但乘子修正量 k*|g_n| 恒定不变, 外层次数必然用尽。
const char* kAlmLimitModelTemplate = R"({
  "material": [{"mid":1, "typeid":1, "rho":1000.0, "E":2.0e7, "nu":0.0}],
  "property": [{"pid":1, "typeid":1, "mid":1}],
  "mesh": {
    "nodes": [
      {"nid":1,  "x":0.0,  "y":0.0,  "z":0.0},
      {"nid":2,  "x":1.0,  "y":0.0,  "z":0.0},
      {"nid":3,  "x":1.0,  "y":1.0,  "z":0.0},
      {"nid":4,  "x":0.0,  "y":1.0,  "z":0.0},
      {"nid":5,  "x":0.0,  "y":0.0,  "z":1.0},
      {"nid":6,  "x":1.0,  "y":0.0,  "z":1.0},
      {"nid":7,  "x":1.0,  "y":1.0,  "z":1.0},
      {"nid":8,  "x":0.0,  "y":1.0,  "z":1.0},
      {"nid":11, "x":0.25, "y":0.25, "z":0.999},
      {"nid":12, "x":0.75, "y":0.25, "z":0.999},
      {"nid":13, "x":0.75, "y":0.75, "z":0.999},
      {"nid":14, "x":0.25, "y":0.75, "z":0.999},
      {"nid":15, "x":0.25, "y":0.25, "z":1.5},
      {"nid":16, "x":0.75, "y":0.25, "z":1.5},
      {"nid":17, "x":0.75, "y":0.75, "z":1.5},
      {"nid":18, "x":0.25, "y":0.75, "z":1.5}
    ],
    "elements": [
      {"eid":1, "etype":308, "pid":1, "nids":[1, 2, 3, 4, 5, 6, 7, 8]},
      {"eid":2, "etype":308, "pid":1, "nids":[11, 12, 13, 14, 15, 16, 17, 18]}
    ]
  },
  "nodeset": [
    {"nsid":1, "name":"wall_fix",  "nids":[1, 2, 3, 4, 5, 6, 7, 8]},
    {"nsid":2, "name":"block_fix", "nids":[11, 12, 13, 14]}
  ],
  "eleset": [
    {"esid":1, "name":"block_a", "eids":[2]},
    {"esid":2, "name":"wall",    "eids":[1]}
  ],
  "boundary": [
    {"bid":1, "typeid":1, "nsid":1, "dof":"all", "value":0.0},
    {"bid":2, "typeid":1, "nsid":2, "dof":"all", "value":0.0}
  ],
  "contact": [
    {"ctid":1, "name":"wall_contact_alm", "type":"general",
     "surfaces":[1, 2], "stiffness_scale":1.0,
     "normal_behavior":"augmented_lagrange"}
  ],
  "analysis": [
    {"aid":1, "analysis_type":"static", "nlgeom":true,
     "endtime":1.0, "fixed_time_step":0.1, "direct": false}
  ]
})";

std::string alm_model(bool direct) {
    std::string json = kAlmLimitModelTemplate;
    const std::string from = "\"direct\": false";
    const std::string to = direct ? "\"direct\": true" : from;
    const std::size_t pos = json.find(from);
    EXPECT_NE(pos, std::string::npos);
    if (pos != std::string::npos) {
        json.replace(pos, from.size(), to);
    }
    return json;
}

std::filesystem::path write_model(const std::string& name, const std::string& content) {
    const auto dir = std::filesystem::temp_directory_path() / "novafea_nonlinear_acceptance";
    std::filesystem::create_directories(dir);
    const auto path = dir / name;
    std::ofstream out(path);
    out << content;
    return path;
}

bool parse_model(const std::string& name, const std::string& content, DataContext& data) {
    const auto path = write_model(name, content);
    return JsonParser::parse(path.string(), data);
}

// 被拒绝的尝试不得推进已接受状态, 终止出口不得留下活动试算。
void expect_untouched_accepted_state(const DataContext& data) {
    const state::StateManager* manager = state::StateManager::find(data.registry);
    ASSERT_NE(manager, nullptr);
    EXPECT_FALSE(manager->trial_active());
    EXPECT_EQ(manager->accepted().increment, 0);
    EXPECT_DOUBLE_EQ(manager->accepted().time, 0.0);
}

}  // namespace

// 候选步长低于下限: 终止失败, 且不得留下活动试算。
TEST(NonlinearAcceptance, StepBelowMinimumLeavesNoActiveTrial) {
    DataContext data;
    ASSERT_TRUE(parse_model("step_below_min.jsonc", kStepBelowMinModel, data));
    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic).ok);

    const analysis::Outcome outcome = run_nonlinearstatic_solver(data);
    ASSERT_FALSE(outcome.ok);
    EXPECT_NE(outcome.error.find("time step fell below the minimum"), std::string::npos)
        << outcome.error;

    expect_untouched_accepted_state(data);
}

// ALM 超差且外层次数用尽 (DIRECT): 终止失败, 不接受任何增量, 不留活动试算。
TEST(NonlinearAcceptance, AlmLimitRejectsIncrementInDirectMode) {
    DataContext data;
    ASSERT_TRUE(parse_model("alm_limit_direct.jsonc", alm_model(true), data));
    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic).ok);

    const analysis::Outcome outcome = run_nonlinearstatic_solver(data);
    ASSERT_FALSE(outcome.ok);
    EXPECT_NE(outcome.error.find("ALM multiplier correction did not converge"),
              std::string::npos)
        << outcome.error;

    expect_untouched_accepted_state(data);
}

// ALM 超差且外层次数用尽 (自动增量): 丢弃候选并缩步重试, 步长降到下限后终止失败。
// 整个过程不得接受任何增量, 也不得留下活动试算。
TEST(NonlinearAcceptance, AlmLimitCutsBackInAutomaticMode) {
    DataContext data;
    ASSERT_TRUE(parse_model("alm_limit_auto.jsonc", alm_model(false), data));
    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic).ok);

    const analysis::Outcome outcome = run_nonlinearstatic_solver(data);
    ASSERT_FALSE(outcome.ok);
    EXPECT_NE(outcome.error.find("time step fell below the minimum"), std::string::npos)
        << outcome.error;

    expect_untouched_accepted_state(data);
}
