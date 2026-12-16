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
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <filesystem>
#include <fstream>
#include <sstream>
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
     "endtime":1.0, "fixed_time_step":0.1, "min_increment":0.02, "direct": false}
  ]
})";

// 精确输出时刻截断: 候选步长 0.5 达到下限 0.4, 但下一个输出时刻 0.25 把实际步长
// 截短到 0.25 (低于下限)。截断发生在步长下限检查之后, 因此这一增量可以提交;
// 历史记录实际步长 0.25, 控制器候选步长仍为 0.5 (docs/state.md 第 3 节)。
// 下一增量的候选步长被剩余时间压到 0.25, 在下限检查处终止, 用来区分
// "截断后的短步长可以提交" 与 "候选步长低于下限必须拒绝"。
const char* kOutputClipModel = R"({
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
                "endtime":0.5, "fixed_time_step":0.5, "min_increment":0.4,
                "max_increment":0.5, "output_time_intervals":[0.25]}],
  "output": {"node_output":["displacement"]}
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
    EXPECT_FALSE(manager->accepted().nonlinear.has_previous_increment);
    EXPECT_EQ(manager->accepted().nonlinear.consecutive_fast_increments, 0);
    for (const auto& history : manager->accepted().contact.per_contact) {
        EXPECT_TRUE(history.empty());
    }
}

// 仅看终止原因无法区分 ALM 超限与 Newton 缩步。用 runner 已有诊断核对每轮目标与次数。
struct AlmTrace {
    std::ostringstream log;
    std::shared_ptr<spdlog::logger> previous = spdlog::default_logger();

    AlmTrace() {
        auto logger = std::make_shared<spdlog::logger>(
            "alm_test", std::make_shared<spdlog::sinks::ostream_sink_mt>(log));
        logger->set_pattern("%v");
        spdlog::set_default_logger(logger);
    }
    ~AlmTrace() { spdlog::set_default_logger(previous); }

    void expect_limits(int groups) const {
        std::istringstream lines(log.str());
        int limits = 0, attempts = 0, retries = 0;
        for (std::string line; std::getline(lines, line);) {
            if (line.find("Increment 1:") != std::string::npos) {
                const auto dt = line.find("(dt = ");
                ASSERT_NE(dt, std::string::npos);
                EXPECT_DOUBLE_EQ(std::stod(line.substr(dt + 6)), limits == 0 ? 0.1 : 0.025);
                ++attempts;
            } else if (line.find("ALM outer ") != std::string::npos) {
                ++retries;
                EXPECT_NE(line.find("ALM outer " + std::to_string(retries) + ":"), std::string::npos);
                EXPECT_EQ(attempts, retries);
            } else if (line.find("ALM did not converge within") != std::string::npos) {
                EXPECT_EQ(retries, 29);
                EXPECT_EQ(attempts, 30);
                ++limits;
                attempts = retries = 0;
            }
        }
        EXPECT_EQ(limits, groups);
        EXPECT_EQ(attempts, 0);
        EXPECT_EQ(retries, 0);
    }
};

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

    AlmTrace trace;
    const analysis::Outcome outcome = run_nonlinearstatic_solver(data);
    trace.expect_limits(1);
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

    AlmTrace trace;
    const analysis::Outcome outcome = run_nonlinearstatic_solver(data);
    trace.expect_limits(2);  // 0.1 → 0.025 → 0.00625 < 0.02
    ASSERT_FALSE(outcome.ok);
    EXPECT_NE(outcome.error.find("time step fell below the minimum"), std::string::npos)
        << outcome.error;

    expect_untouched_accepted_state(data);
}

// 精确输出时刻把实际步长截短到下限以下: 这一增量仍然可以提交, 提交后不存在
// 活动试算。历史记录实际步长, 控制器候选步长不被截断改写。
// 随后的增量候选步长被剩余时间压到下限以下, 必须被拒绝。
TEST(NonlinearAcceptance, OutputTimeClipAcceptsStepBelowMinimum) {
    DataContext data;
    ASSERT_TRUE(parse_model("output_clip.jsonc", kOutputClipModel, data));
    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic).ok);

    const analysis::Outcome outcome = run_nonlinearstatic_solver(data);
    ASSERT_FALSE(outcome.ok);
    EXPECT_NE(outcome.error.find("time step fell below the minimum"), std::string::npos)
        << outcome.error;

    const state::StateManager* manager = state::StateManager::find(data.registry);
    ASSERT_NE(manager, nullptr);
    EXPECT_FALSE(manager->trial_active());
    // 截断后的短步长已提交。
    EXPECT_EQ(manager->accepted().increment, 1);
    EXPECT_NEAR(manager->accepted().time, 0.25, 1.0e-12);
    // 实际推进步长被截短, 控制器候选步长保持截断前的值。
    EXPECT_NEAR(manager->accepted().nonlinear.previous_dt, 0.25, 1.0e-12);
    EXPECT_NEAR(manager->accepted().nonlinear.next_dt, 0.5, 1.0e-12);
}

// 提交成功后写帧失败: runner 报告失败, 但本次增量已经生效, 不回滚, 也不留活动试算。
TEST(NonlinearAcceptance, OutputFailureAfterCommitKeepsAcceptedIncrement) {
    DataContext data;
    ASSERT_TRUE(parse_model("output_clip_frame_failure.jsonc", kOutputClipModel, data));
    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic).ok);

    // 让初始帧之后的下一帧无法写出: 预先把该帧路径建成目录, 导出器打不开它。
    const auto dir = std::filesystem::temp_directory_path() / "novafea_nonlinear_acceptance";
    std::filesystem::create_directories(dir / "clip_0001.vtu");
    data.cli_output_path = (dir / "clip.vtk").string();

    const analysis::Outcome outcome = run_nonlinearstatic_solver(data);
    ASSERT_FALSE(outcome.ok);
    EXPECT_NE(outcome.error.find("a result frame could not be written"), std::string::npos)
        << outcome.error;

    const state::StateManager* manager = state::StateManager::find(data.registry);
    ASSERT_NE(manager, nullptr);
    EXPECT_FALSE(manager->trial_active());
    EXPECT_EQ(manager->accepted().increment, 1);
    EXPECT_NEAR(manager->accepted().time, 0.25, 1.0e-12);
    EXPECT_DOUBLE_EQ(manager->accepted().nonlinear.previous_dt, 0.25);
    EXPECT_DOUBLE_EQ(manager->accepted().nonlinear.next_dt, 0.5);
    EXPECT_TRUE(manager->accepted().nonlinear.has_previous_increment);
    EXPECT_GT(manager->accepted().u.norm(), 0.0);
}
