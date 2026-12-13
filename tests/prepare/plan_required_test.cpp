// tests/prepare/plan_required_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// 离散问题权威性契约 (docs/design.md P6): 一项影响物理语义的选择一旦在准备阶段
// 确定, 后续模块只能消费它。系统级消费者在没有 SolvePlan 时必须明确失败, 不得
// 按积分点或模型声明重新推导公式、材料或载荷目标。

#include <gtest/gtest.h>

#include <entt/entt.hpp>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

#include "DataContext.h"
#include "TopologyData.h"
#include "assemble/AssemblySystem.h"
#include "components/load_components.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "components/analysis_component.h"
#include "force/InternalForceSystem.h"
#include "load/LoadSystem.h"
#include "mass/MassSystem.h"
#include "output/CsvExporter.h"
#include "output/ElementResults.h"
#include "output/VtkExporter.h"

namespace {

constexpr double kHexSigns[8][3] = {
    {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
    {-1, -1,  1}, {1, -1,  1}, {1, 1,  1}, {-1, 1,  1}};

/// 一个未准备的 C3D8R 单元模型: 公式身份与材料都在模型里, 但没有 SolvePlan。
entt::entity add_unprepared_hex(DataContext& data) {
    auto& registry = data.registry;
    std::vector<entt::entity> nodes;
    for (int i = 0; i < 8; ++i) {
        const entt::entity node = registry.create();
        registry.emplace<Component::Position>(
            node, 0.5 * kHexSigns[i][0], 0.5 * kHexSigns[i][1], 0.5 * kHexSigns[i][2]);
        registry.emplace<Component::NodeUid>(node, i + 1);
        nodes.push_back(node);
    }
    const entt::entity element = registry.create();
    registry.emplace<Component::ElementUid>(element, 1);
    registry.emplace<Component::ElementType>(element, 308);
    registry.emplace<Component::Connectivity>(element).nodes = nodes;
    registry.emplace<Component::ElementFormulation>(
        element, Component::ElementFormulation{"C3D8R", 1, "plan_required_test"});

    const entt::entity material = registry.create();
    registry.emplace<Component::MaterialID>(material, 1);
    registry.emplace<Component::MaterialModel>(
        material, Component::MaterialModel{"IsotropicElastic"});
    registry.emplace<Component::LinearElasticParams>(
        material, Component::LinearElasticParams{1.0, 1000.0, 0.3});

    auto topology = std::make_unique<TopologyData>();
    topology->element_uid_to_material_map.assign(2, entt::null);
    topology->element_uid_to_material_map[1] = material;
    registry.ctx().emplace<std::unique_ptr<TopologyData>>(std::move(topology));
    return element;
}

}  // namespace

TEST(PlanRequired, ElementStiffnessDispatcherRejectsUnpreparedModel) {
    DataContext data;
    const entt::entity element = add_unprepared_hex(data);

    std::vector<double> buffer(
        static_cast<std::size_t>(AssemblySystem::MAX_ELEMENT_DOFS) *
            AssemblySystem::MAX_ELEMENT_DOFS,
        0.0);
    int element_dofs = 0;
    std::string error;
    EXPECT_FALSE(AssemblySystem::compute_element_stiffness_dispatcher(
        data.registry, element, buffer.data(), element_dofs, &error));
    EXPECT_NE(error.find("prepared solve plan"), std::string::npos) << error;
}

TEST(PlanRequired, StiffnessAssemblyRejectsUnpreparedModel) {
    DataContext data;
    add_unprepared_hex(data);

    AssemblySystem::SparseMatrix K;
    EXPECT_THROW(AssemblySystem::assemble_stiffness(data.registry, K),
                 std::runtime_error);
}

TEST(PlanRequired, LumpedMassRejectsUnpreparedModel) {
    DataContext data;
    add_unprepared_hex(data);

    EXPECT_THROW(MassSystem::compute_lumped_mass(data.registry), std::runtime_error);
}

TEST(PlanRequired, InternalForceRejectsUnpreparedModel) {
    DataContext data;
    add_unprepared_hex(data);

    EXPECT_THROW(InternalForceSystem::compute_internal_forces(data.registry),
                 std::runtime_error);
}

TEST(PlanRequired, SurfacePressureRejectsUnpreparedModel) {
    DataContext data;
    add_unprepared_hex(data);
    auto& load = data.registry.emplace<Component::SurfacePressureLoad>(
        data.registry.create());
    load.value = 1.0;
    load.faces = {{1, 1}};

    EXPECT_THROW(LoadSystem::apply_surface_pressures(data.registry, 1.0),
                 std::runtime_error);
}

TEST(PlanRequired, NodalLoadsRejectUnpreparedModel) {
    DataContext data;
    add_unprepared_hex(data);

    const entt::entity load = data.registry.create();
    auto& nodal = data.registry.emplace<Component::NodalLoad>(load, 1, std::string("z"),
                                                              Component::DOF_MASK_Z, -10.0);
    nodal.curve_entity = entt::null;
    entt::entity node = entt::null;
    for (auto candidate : data.registry.view<Component::Position>()) {
        node = candidate;
        break;
    }
    // gtest 无法打印 entt::null_t, 因此不用 ASSERT_NE 直接比较。
    ASSERT_TRUE(node != entt::null);
    data.registry.emplace<Component::AppliedLoadRef>(node).load_entities.push_back(load);

    EXPECT_THROW(LoadSystem::apply_nodal_loads(data.registry, 1.0), std::runtime_error);
}

TEST(PlanRequired, ElementResultRequiresPreparedBinding) {
    DataContext data;
    const entt::entity element = add_unprepared_hex(data);

    const output::ElementResult result = output::read_element_result(data.registry, element);
    EXPECT_TRUE(result.unbound);
    EXPECT_FALSE(result.valid);
}

TEST(PlanRequired, ElementResultExportFailsForUnboundElement) {
    DataContext data;
    add_unprepared_hex(data);

    const auto dir = std::filesystem::temp_directory_path() / "novafea_plan_required";
    std::filesystem::create_directories(dir);

    // CSV 总是写单元结果。
    EXPECT_FALSE(CsvExporter::save((dir / "probe").string(), data));

    // VTK 仅在请求单元场时写单元结果。
    const entt::entity output_entity = data.registry.create();
    data.registry.emplace<Component::ElementOutput>(
        output_entity, Component::ElementOutput{{"stress"}});
    EXPECT_FALSE(VtkExporter::save((dir / "probe.vtk").string(), data, output_entity));
    EXPECT_FALSE(VtkExporter::save_xml((dir / "probe.vtu").string(), data, output_entity));
}
