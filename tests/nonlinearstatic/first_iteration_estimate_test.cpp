// tests/nonlinearstatic/first_iteration_estimate_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// Abaqus 估计修正判据的首轮行为: 第 1 轮平衡检查即可用首次装配残差 r_0 作分母
// 估计下一轮修正量, c_est = c_max * r_1 / r_0 <= correction_ratio * du_max 时
// 接受本次增量 (Abaqus .msg: ESTIMATE OF DISP. CORRECTION / FORCE EQUILIB.
// ACCEPTED BASED ON SMALL RESIDUAL AND ESTIMATED CORRECTION)。
// 本例首轮残差判据满足而位移修正判据不满足, 只能靠估计修正接受; 门槛停在
// 第 2 轮时本例会多做一次 Newton 迭代。

#include <gtest/gtest.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

#include "DataContext.h"
#include "element/FormulationRegistry.h"
#include "nonlinearstatic_runner.h"
#include "parser_json/JsonParser.h"
#include "prepare/PrepareAnalysis.h"

namespace {

// 一个 C3D8R 立方体: 底面固定, 顶面受 z 向力, 单个增量完成。
// 声明 convergence_control 后求解器使用 Abaqus 公开判据 (R_n = 5e-3,
// C_n = 1e-2, R_l = 1e-8)。
const char* kModel = R"({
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
                "endtime":1.0, "fixed_time_step":1.0, "min_increment":1.0e-6,
                "extrapolation": true, "extrapolation_min_increment_ratio": 0.1,
                "convergence_control": {
                  "residual_ratio": 0.005, "correction_ratio": 0.01,
                  "linear_residual_ratio": 1.0e-8, "initial_avg_flux": 0.01,
                  "user_avg_flux": 0.0, "flux_epsilon": 1.0e-5,
                  "zero_flux_residual": 1.0e-5, "zero_flux_correction": 0.001}}]
})";

struct LogCapture {
    std::ostringstream log;
    std::shared_ptr<spdlog::logger> previous = spdlog::default_logger();

    LogCapture() {
        auto logger = std::make_shared<spdlog::logger>(
            "first_iteration_estimate_test",
            std::make_shared<spdlog::sinks::ostream_sink_mt>(log));
        logger->set_pattern("%v");
        spdlog::set_default_logger(logger);
    }
    ~LogCapture() { spdlog::set_default_logger(previous); }
};

}  // namespace

// 首轮即以 r_0 作分母估计修正量并接受: 只有 1 次平衡迭代, 且接受原因是
// 估计修正而不是位移修正判据或线性增量判据。
TEST(NonlinearFirstIterationEstimate, AcceptsFirstIterationWithEstimatedCorrection) {
    DataContext data;
    const auto dir = std::filesystem::temp_directory_path() /
                     "novafea_first_iteration_estimate";
    std::filesystem::create_directories(dir);
    const auto path = dir / "first_iteration_estimate.jsonc";
    {
        std::ofstream out(path);
        out << kModel;
    }
    ASSERT_TRUE(JsonParser::parse(path.string(), data));
    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic).ok);

    LogCapture capture;
    const analysis::Outcome outcome = run_nonlinearstatic_solver(data);
    ASSERT_TRUE(outcome.ok) << outcome.error;

    const std::string log = capture.log.str();
    EXPECT_NE(log.find("CONVERGENCE CHECKS FOR EQUILIBRIUM ITERATION 1"),
              std::string::npos)
        << log;
    EXPECT_NE(log.find("EQUILIBRIUM ACHIEVED WITH ESTIMATED CORRECTION"),
              std::string::npos)
        << log;
    EXPECT_EQ(log.find("EQUILIBRIUM ITERATION 2"), std::string::npos) << log;
    EXPECT_NE(log.find("Increment 1 converged in 1 iteration(s)."),
              std::string::npos)
        << log;
}
