// tests/state/repeat_solve_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// 状态生命周期验收 (docs/state.md): 一次求解有明确起点。
//   - 同一个模型独立求解两次, 结果一致;
//   - 求解后重新准备不继承上一次的运动状态;
//   - 显式求解后切换到隐式分析, 不继承显式运动状态;
//   - 只读检查不改变已接受状态。

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

#include <algorithm>
#include <nlohmann/json.hpp>
#include "DataContext.h"
#include "DofMap.h"
#include "TopologyData.h"
#include "components/simdroid_components.h"
#include "components/mesh_components.h"
#include "element/FormulationRegistry.h"
#include "explicit_runner.h"
#include "linearstatic_runner.h"
#include "parser_json/JsonParser.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

namespace {

// 一个 C3D8R 立方体: 底部固定, 顶面节点受 z 向力。
const char* kStaticModel = R"({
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
  "analysis": [{"aid":1, "analysis_type":"static", "endtime":1.0, "fixed_time_step":0.1}]
})";

const char* kExplicitModel = R"({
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
  "analysis": [{"aid":1, "analysis_type":"explicit", "endtime":1.0e-3, "fixed_time_step":1.0e-4}]
})";

std::filesystem::path write_model(const char* name, const char* content) {
    const auto dir = std::filesystem::temp_directory_path() / "novafea_repeat_solve";
    std::filesystem::create_directories(dir);
    const auto path = dir / name;
    std::ofstream out(path);
    out << content;
    return path;
}

bool parse_model(const char* name, const char* content, DataContext& data) {
    const auto path = write_model(name, content);
    return JsonParser::parse(path.string(), data);
}

std::map<int, std::array<double, 3>> displacements(const entt::registry& registry) {
    std::map<int, std::array<double, 3>> result;
    auto view = registry.view<Component::NodeUid, Component::Displacement>();
    for (auto node : view) {
        const auto& d = view.get<Component::Displacement>(node);
        result[view.get<Component::NodeUid>(node).value] = {d.dx, d.dy, d.dz};
    }
    return result;
}

}  // namespace

// 同一个模型独立求解两次必须得到相同结果: 第二次求解从初始条件开始。
TEST(RepeatSolve, LinearStaticTwiceGivesIdenticalResults) {
    DataContext data;
    ASSERT_TRUE(parse_model("static.jsonc", kStaticModel, data));

    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::LinearStatic).ok);
    ASSERT_TRUE(run_linearstatic_solver(data).ok);
    const auto first = displacements(data.registry);
    ASSERT_FALSE(first.empty());

    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::LinearStatic).ok);
    ASSERT_TRUE(run_linearstatic_solver(data).ok);
    const auto second = displacements(data.registry);

    ASSERT_EQ(first.size(), second.size());
    for (const auto& [nid, u] : first) {
        const auto it = second.find(nid);
        ASSERT_NE(it, second.end()) << nid;
        for (int d = 0; d < 3; ++d) {
            EXPECT_DOUBLE_EQ(u[static_cast<std::size_t>(d)],
                             it->second[static_cast<std::size_t>(d)])
                << "node " << nid << " component " << d;
        }
    }
}

// 求解后重新准备: 节点上的运动状态镜像被清除, 已接受状态被重置。
TEST(RepeatSolve, RePrepareDropsMotionState) {
    DataContext data;
    ASSERT_TRUE(parse_model("explicit.jsonc", kExplicitModel, data));

    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::Explicit).ok);
    ASSERT_TRUE(run_explicit_solver(data).ok);

    auto node_view = data.registry.view<Component::Position>();
    bool any_displacement = false;
    bool any_velocity = false;
    for (auto node : node_view) {
        any_displacement |= data.registry.all_of<Component::Displacement>(node);
        any_velocity |= data.registry.all_of<Component::Velocity>(node);
    }
    EXPECT_TRUE(any_displacement);
    EXPECT_TRUE(any_velocity);

    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::Explicit).ok);

    for (auto node : data.registry.view<Component::Position>()) {
        EXPECT_FALSE(data.registry.all_of<Component::Displacement>(node));
        EXPECT_FALSE(data.registry.all_of<Component::Velocity>(node));
        EXPECT_FALSE(data.registry.all_of<Component::Acceleration>(node));
    }
    const state::StateManager* manager = state::StateManager::find(data.registry);
    ASSERT_NE(manager, nullptr);
    EXPECT_DOUBLE_EQ(manager->accepted().time, 0.0);
    EXPECT_EQ(manager->accepted().increment, 0);
}

// 显式求解后切换到隐式分析: 隐式求解不得继承显式的运动状态。
TEST(RepeatSolve, SwitchingFromExplicitToImplicitDoesNotInheritKinematics) {
    DataContext data;
    ASSERT_TRUE(parse_model("explicit_then_static.jsonc", kExplicitModel, data));

    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::Explicit).ok);
    ASSERT_TRUE(run_explicit_solver(data).ok);
    const auto after_explicit = displacements(data.registry);

    // 同一模型改按线性静力准备并求解。
    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::LinearStatic).ok);
    for (auto node : data.registry.view<Component::Position>()) {
        EXPECT_FALSE(data.registry.all_of<Component::Velocity>(node));
        EXPECT_FALSE(data.registry.all_of<Component::Acceleration>(node));
    }
    ASSERT_TRUE(run_linearstatic_solver(data).ok);
    const auto after_static = displacements(data.registry);

    // 隐式结果必须等于一个从未跑过显式的模型的结果。
    DataContext fresh;
    ASSERT_TRUE(parse_model("static_fresh.jsonc", kStaticModel, fresh));
    ASSERT_TRUE(prepare::prepare(fresh, formulation::AnalysisKind::LinearStatic).ok);
    ASSERT_TRUE(run_linearstatic_solver(fresh).ok);
    const auto reference = displacements(fresh.registry);

    ASSERT_EQ(after_static.size(), reference.size());
    for (const auto& [nid, u] : reference) {
        const auto it = after_static.find(nid);
        ASSERT_NE(it, after_static.end()) << nid;
        for (int d = 0; d < 3; ++d) {
            EXPECT_NEAR(u[static_cast<std::size_t>(d)],
                        it->second[static_cast<std::size_t>(d)], 1.0e-12)
                << "node " << nid << " component " << d;
        }
    }
    // 显式确实产生过不同的构形 (否则本用例无法检出继承)。
    EXPECT_NE(after_explicit, after_static);
}

// 只读检查不改变已接受状态。
TEST(RepeatSolve, ReadOnlyInspectionLeavesAcceptedStateUntouched) {
    DataContext data;
    ASSERT_TRUE(parse_model("explicit_inspect.jsonc", kExplicitModel, data));

    ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::Explicit).ok);
    ASSERT_TRUE(run_explicit_solver(data).ok);

    const state::StateManager* manager = state::StateManager::find(data.registry);
    ASSERT_NE(manager, nullptr);
    const double time_before = manager->accepted().time;
    const int increment_before = manager->accepted().increment;
    const Eigen::VectorXd u_before = manager->accepted().u;

    // 只读访问: 计划、绑定与已接受状态。
    const prepare::SolvePlan* plan = prepare::plan(data.registry);
    ASSERT_NE(plan, nullptr);
    EXPECT_FALSE(plan->elements.empty());
    EXPECT_GT(manager->accepted().u.size(), 0);
    EXPECT_DOUBLE_EQ(manager->accepted().time, time_before);
    EXPECT_EQ(manager->accepted().increment, increment_before);
    EXPECT_TRUE(manager->accepted().u.isApprox(u_before));
}

TEST(RepeatSolve, ReimportSameLabelsReordersEquationsWithoutReusingHandles) {
    DataContext data;
    auto& r = data.registry;
    const auto kind = formulation::AnalysisKind::LinearStatic;
    ASSERT_TRUE(parse_model("before.jsonc", kStaticModel, data));
    ASSERT_TRUE(prepare::prepare(data, kind).ok);
    ASSERT_TRUE(run_linearstatic_solver(data).ok);
    const auto first = displacements(r);
    ASSERT_EQ(first.size(), 8u);
    std::map<int, std::pair<entt::entity, int>> old;
    for (auto [n, id] : r.view<Component::NodeUid>().each()) {
        old[id.value] = {n, r.ctx().get<DofMap>().get_dof_index(n, 0)};
    }
    auto changed = nlohmann::json::parse(kStaticModel);
    auto& nodes = changed["mesh"]["nodes"];
    std::reverse(nodes.begin(), nodes.end());
    ASSERT_TRUE(parse_model("reordered.jsonc", changed.dump().c_str(), data));
    ASSERT_EQ(prepare::plan(r), nullptr);
    EXPECT_FALSE(r.ctx().contains<DofMap>());
    EXPECT_FALSE(r.ctx().contains<std::unique_ptr<TopologyData>>());
    EXPECT_TRUE(displacements(r).empty());
    ASSERT_TRUE(prepare::prepare(data, kind).ok);
    const auto& map = r.ctx().get<DofMap>();
    bool renumbered = false;
    for (auto [n, id] : r.view<Component::NodeUid>().each()) {
        const auto [previous, base] = old.at(id.value);
        EXPECT_FALSE(map.has_node(previous));
        EXPECT_TRUE(map.has_node(n));
        EXPECT_EQ(map.get_dof_index(n, 3), -1);
        renumbered |= map.get_dof_index(n, 0) != base;
    }
    EXPECT_TRUE(renumbered);
    EXPECT_LT(map.node_to_dof_index.size(), 100u);
    ASSERT_TRUE(run_linearstatic_solver(data).ok);
    const auto second = displacements(r);
    ASSERT_EQ(first.size(), second.size());
    for (const auto& [uid, u] : first) {
        for (int i = 0; i < 3; ++i) EXPECT_NEAR(u[i], second.at(uid)[i], 1.e-12);
    }
}

TEST(RepeatSolve, FragmentInvalidatesPlanBeforeMutationAndRebindsOldSections) {
    DataContext data;
    auto& r = data.registry;
    const auto kind = formulation::AnalysisKind::LinearStatic;
    ASSERT_TRUE(parse_model("fragment_base.jsonc", kStaticModel, data));
    ASSERT_TRUE(prepare::prepare(data, kind).ok);
    ASSERT_TRUE(run_linearstatic_solver(data).ok);
    auto& manager = state::StateManager::register_in(r);
    manager.bind(24, 0, 0);
    manager.begin_trial();
    const auto epoch = manager.epoch();
    auto fragment = write_model("add.jsonc", R"({"mesh":{"elements":[
        {"eid":2,"etype":308,"pid":1,"nids":[1,2,3,4,5,6,7,8]}]}})");
    ASSERT_TRUE(JsonParser::apply_fragment(fragment.string(), data));
    EXPECT_GT(manager.epoch(), epoch);
    EXPECT_FALSE(manager.trial_active());
    EXPECT_TRUE(displacements(r).empty());
    EXPECT_EQ(prepare::plan(r), nullptr);
    EXPECT_FALSE(r.ctx().contains<DofMap>());
    EXPECT_FALSE(r.ctx().contains<std::unique_ptr<TopologyData>>());
    ASSERT_TRUE(prepare::prepare(data, kind).ok);
    ASSERT_EQ(prepare::plan(r)->elements.size(), 2u);
    const auto bad = write_model("bad.jsonc", R"({"mesh":{"nodes":[{"nid":91,"x":"bad"}]}})");
    EXPECT_FALSE(JsonParser::apply_fragment(bad.string(), data));
    EXPECT_EQ(prepare::plan(r), nullptr);
    EXPECT_FALSE(r.ctx().contains<DofMap>());
}

TEST(RepeatSolve, MeshFragmentLeavesForeignPartsAlone) {
    DataContext data;
    ASSERT_TRUE(parse_model("foreign_part.jsonc", kStaticModel, data));
    auto& r = data.registry;
    const auto part = r.view<Component::Part>().front();
    r.remove<Component::JsonDerived>(part);
    auto fragment = write_model("empty_mesh.jsonc", R"({"mesh":{"elements":[]}})");
    ASSERT_TRUE(JsonParser::apply_fragment(fragment.string(), data));
    EXPECT_TRUE(r.valid(part));
    EXPECT_EQ(r.view<Component::Part>().size(), 1u);
}

TEST(RepeatSolve, ReprepareChecksCurrentMaterialBinding) {
    DataContext data;
    ASSERT_TRUE(parse_model("material.jsonc", kStaticModel, data));
    const auto kind = formulation::AnalysisKind::LinearStatic;
    ASSERT_TRUE(prepare::prepare(data, kind).ok);
    auto& r = data.registry;
    auto& binding = r.get<Component::MaterialBinding>(r.view<Component::MaterialBinding>().front());
    const auto material = binding.material;
    binding.material = entt::null;
    EXPECT_FALSE(prepare::prepare(data, kind).ok);
    EXPECT_EQ(prepare::plan(r), nullptr);
    binding.material = material;
    EXPECT_TRUE(prepare::prepare(data, kind).ok);
}
