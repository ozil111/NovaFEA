// tests/prepare/prepare_analysis_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// Analysis preparation / formulation binding tests.
//
// Pins the contract that replaced the implicit "IntegrationPoints > 1" switch:
// every element is bound to an explicit formulation before assembly, mixed
// Hexa8 sections keep their own stiffness, and unsupported declarations are
// rejected with the responsible object instead of being skipped.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <entt/entt.hpp>

#include <array>
#include <algorithm>
#include <memory>
#include <limits>
#include "components/load_components.h"
#include <string>
#include <vector>

#include "DataContext.h"
#include "ModelDiagnostics.h"
#include "TopologyData.h"
#include "ContactSurfaceData.h"
#include "DofMap.h"
#include "assemble/AssemblySystem.h"
#include "components/analysis_component.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "components/property_components.h"
#include "contact/ContactSystem.h"
#include "dof/DofNumberingSystem.h"
#include "element/FormulationRegistry.h"
#include "material/mat1/LinearElasticMatrixSystem.h"
#include "nonlinearstatic/NonlinearAssembly.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

namespace {

constexpr double kE = 210.0e3;
constexpr double kNu = 0.3;

constexpr double kHexSigns[8][3] = {
    {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
    {-1, -1,  1}, {1, -1,  1}, {1, 1,  1}, {-1, 1,  1}};

/// One unit cube with 8 fresh nodes, origin offset in x.
void add_cube(DataContext& data, int element_uid, int npts, double x_offset,
              const char* formulation, entt::entity property) {
    auto& registry = data.registry;
    std::vector<entt::entity> nodes;
    nodes.reserve(8);
    for (int i = 0; i < 8; ++i) {
        const entt::entity node = registry.create();
        registry.emplace<Component::Position>(
            node, x_offset + 0.5 * kHexSigns[i][0], 0.5 * kHexSigns[i][1],
            0.5 * kHexSigns[i][2]);
        registry.emplace<Component::NodeUid>(node, element_uid * 100 + i);
        nodes.push_back(node);
    }
    const entt::entity element = registry.create();
    registry.emplace<Component::ElementUid>(element, element_uid);
    registry.emplace<Component::ElementType>(element, 308);
    auto& conn = registry.emplace<Component::Connectivity>(element);
    conn.nodes = nodes;
    registry.emplace<Component::PropertyRef>(element, property);
    if (formulation != nullptr) {
        registry.emplace<Component::ElementFormulation>(
            element,
            Component::ElementFormulation{formulation, npts, "test fixture"});
    }
}

struct Fixture {
    DataContext data;
    entt::entity material = entt::null;
    entt::entity property = entt::null;
};

void add_material(DataContext& data) {
    auto& registry = data.registry;
    const entt::entity material = registry.create();
    registry.emplace<Component::MaterialID>(material, 1);
    registry.emplace<Component::MaterialModel>(material,
                                               Component::MaterialModel{"IsotropicElastic"});
    registry.emplace<Component::LinearElasticParams>(
        material, Component::LinearElasticParams{7.85e-9, kE, kNu});
    compute_single_linear_elastic_matrix(registry, material);
}

entt::entity add_section(DataContext& data, int npts) {
    const entt::entity property = data.registry.create();
    data.registry.emplace<Component::SolidProperty>(property, 1);
    data.registry.emplace<Component::IntegrationPoints>(property, npts);
    return property;
}

void add_topology_binding(DataContext& data, entt::entity material,
                          const std::vector<int>& element_uids) {
    auto topology = std::make_unique<TopologyData>();
    int max_uid = 0;
    for (int uid : element_uids) max_uid = std::max(max_uid, uid);
    topology->element_uid_to_material_map.assign(
        static_cast<std::size_t>(max_uid) + 1, entt::null);
    for (int uid : element_uids) {
        topology->element_uid_to_material_map[static_cast<std::size_t>(uid)] = material;
    }
    data.registry.ctx().emplace<std::unique_ptr<TopologyData>>(std::move(topology));
}

/// Element stiffness computed through the same dispatcher assembly uses.
Eigen::MatrixXd element_stiffness(entt::registry& registry, entt::entity element, int dofs) {
    std::vector<double> buffer(60 * 60, 0.0);
    int element_dofs = 0;
    EXPECT_TRUE(AssemblySystem::compute_element_stiffness_dispatcher(
        registry, element, buffer.data(), element_dofs));
    EXPECT_EQ(element_dofs, dofs);
    Eigen::MatrixXd ke(dofs, dofs);
    for (int i = 0; i < dofs; ++i) {
        for (int j = 0; j < dofs; ++j) ke(i, j) = buffer[static_cast<std::size_t>(i * dofs + j)];
    }
    return ke;
}

}  // namespace

TEST(PrepareAnalysis, BindsMixedFormulationsIndependentlyOfInputOrder) {
    Fixture fixture;
    add_material(fixture.data);
    fixture.property = add_section(fixture.data, 1);
    fixture.material = fixture.data.registry.view<Component::MaterialID>().front();
    add_topology_binding(fixture.data, fixture.material, {1, 2});

    // Element 1: C3D8 full integration, element 2: C3D8R (same 308 topology).
    add_cube(fixture.data, 1, 8, 0.0, "C3D8", fixture.property);
    add_cube(fixture.data, 2, 1, 2.0, "C3D8R", fixture.property);

    const prepare::Result result =
        prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic);
    ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());

    const prepare::SolvePlan* plan = prepare::plan(fixture.data.registry);
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->elements.size(), 2u);

    // Reference stiffness for each formulation in isolation.
    auto reference = [](const char* name, int npts) {
        DataContext data;
        add_material(data);
        const entt::entity property = add_section(data, npts);
        const entt::entity material = data.registry.view<Component::MaterialID>().front();
        add_topology_binding(data, material, {1});
        add_cube(data, 1, npts, 0.0, name, property);
        const prepare::Result prepared =
            prepare::prepare(data, formulation::AnalysisKind::LinearStatic);
        EXPECT_TRUE(prepared.ok) << (prepared.errors.empty() ? "" : prepared.errors.front());
        return element_stiffness(data.registry,
                                 data.registry.view<Component::ElementType>().front(), 24);
    };
    const Eigen::MatrixXd ke_full = reference("C3D8", 8);
    const Eigen::MatrixXd ke_reduced = reference("C3D8R", 1);
    EXPECT_GT((ke_full - ke_reduced).cwiseAbs().maxCoeff(), 1e-6)
        << "the two formulations must differ, otherwise the test cannot detect a swap";

    auto elements = fixture.data.registry.view<Component::ElementUid, Component::ElementType>();
    std::array<entt::entity, 2> by_uid{};
    for (auto element : elements) {
        const int uid = elements.get<Component::ElementUid>(element).value;
        by_uid[static_cast<std::size_t>(uid - 1)] = element;
    }

    const Eigen::MatrixXd mixed_full = element_stiffness(fixture.data.registry, by_uid[0], 24);
    const Eigen::MatrixXd mixed_reduced = element_stiffness(fixture.data.registry, by_uid[1], 24);
    EXPECT_LT((mixed_full - ke_full).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_LT((mixed_reduced - ke_reduced).cwiseAbs().maxCoeff(), 1e-9);

    // Reversing the entity creation order must select the same kernels.
    DataContext reversed;
    add_material(reversed);
    const entt::entity property = add_section(reversed, 1);
    const entt::entity material = reversed.registry.view<Component::MaterialID>().front();
    add_topology_binding(reversed, material, {1, 2});
    add_cube(reversed, 2, 1, 2.0, "C3D8R", property);  // reduced first
    add_cube(reversed, 1, 8, 0.0, "C3D8", property);
    ASSERT_TRUE(prepare::prepare(reversed, formulation::AnalysisKind::LinearStatic).ok);

    auto reversed_view = reversed.registry.view<Component::ElementUid, Component::ElementType>();
    for (auto element : reversed_view) {
        const int uid = reversed_view.get<Component::ElementUid>(element).value;
        const Eigen::MatrixXd mixed =
            element_stiffness(reversed.registry, element, 24);
        const Eigen::MatrixXd& expected = (uid == 1) ? ke_full : ke_reduced;
        EXPECT_LT((mixed - expected).cwiseAbs().maxCoeff(), 1e-9)
            << "element " << uid;
    }
}

TEST(PrepareAnalysis, RejectsUnsupportedFormulationWithObjectIdentity) {
    Fixture fixture;
    add_material(fixture.data);
    fixture.property = add_section(fixture.data, 8);
    fixture.material = fixture.data.registry.view<Component::MaterialID>().front();
    add_topology_binding(fixture.data, fixture.material, {1, 2});
    add_cube(fixture.data, 1, 8, 0.0, "C3D8", fixture.property);
    add_cube(fixture.data, 2, 8, 2.0, "C3D8H", fixture.property);

    const prepare::Result result =
        prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic);
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(prepare::plan(fixture.data.registry), nullptr);

    bool mentions_element = false;
    for (const auto& error : result.errors) {
        if (error.find("element 2") != std::string::npos &&
            error.find("C3D8H") != std::string::npos) {
            mentions_element = true;
        }
    }
    EXPECT_TRUE(mentions_element) << (result.errors.empty() ? "" : result.errors.front());
}

TEST(PrepareAnalysis, AcceptsC3D8IForLinearAndNonlinearStaticAndModal) {
    Fixture fixture;
    add_material(fixture.data);
    fixture.property = add_section(fixture.data, 8);
    fixture.material = fixture.data.registry.view<Component::MaterialID>().front();
    add_topology_binding(fixture.data, fixture.material, {1});
    add_cube(fixture.data, 1, 8, 0.0, "C3D8I", fixture.property);

    const prepare::Result linear =
        prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic);
    EXPECT_TRUE(linear.ok) << (linear.errors.empty() ? "" : linear.errors.front());
    const prepare::SolvePlan* plan = prepare::plan(fixture.data.registry);
    ASSERT_NE(plan, nullptr);
    auto view = fixture.data.registry.view<Component::ElementUid>();
    const prepare::ElementBinding* binding = plan->binding(view.front());
    ASSERT_NE(binding, nullptr);
    EXPECT_EQ(binding->stiffness_kernel, formulation::StiffnessKernel::C3D8I);

    // NLGEOM binds the incompatible-modes large-deformation kernel; the
    // formulation identity must not fall back to the full-integration one.
    const prepare::Result nonlinear =
        prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
    EXPECT_TRUE(nonlinear.ok) << (nonlinear.errors.empty() ? "" : nonlinear.errors.front());
    const prepare::SolvePlan* nl_plan = prepare::plan(fixture.data.registry);
    ASSERT_NE(nl_plan, nullptr);
    const prepare::ElementBinding* nl_binding =
        nl_plan->binding(fixture.data.registry.view<Component::ElementUid>().front());
    ASSERT_NE(nl_binding, nullptr);
    EXPECT_EQ(nl_binding->nonlinear_kernel,
              formulation::NonlinearKernel::C3D8ILinearElastic);

    // The brick's lumped mass is independent of the incompatible modes, so the
    // modal path accepts C3D8I and binds the hex8 mass kernel.
    const prepare::Result modal =
        prepare::prepare(fixture.data, formulation::AnalysisKind::Modal);
    EXPECT_TRUE(modal.ok) << (modal.errors.empty() ? "" : modal.errors.front());
    const prepare::SolvePlan* modal_plan = prepare::plan(fixture.data.registry);
    ASSERT_NE(modal_plan, nullptr);
    auto modal_view = fixture.data.registry.view<Component::ElementUid>();
    const prepare::ElementBinding* modal_binding =
        modal_plan->binding(modal_view.front());
    ASSERT_NE(modal_binding, nullptr);
    EXPECT_EQ(modal_binding->mass_kernel, formulation::MassKernel::Hex8);
}

TEST(PrepareAnalysis, C3D8IRejectsFullIntegrationHistoryBeforeWriteback) {
    Fixture fixture;
    add_material(fixture.data);
    fixture.property = add_section(fixture.data, 8);
    auto& registry = fixture.data.registry;
    fixture.material = registry.view<Component::MaterialID>().front();
    add_topology_binding(fixture.data, fixture.material, {1});
    add_cube(fixture.data, 1, 8, 0.0, "C3D8I", fixture.property);
    ASSERT_TRUE(prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic).ok);
    auto& manager = state::StateManager::register_in(registry);
    manager.bind(24, 0, 0);
    auto assemble = [&]() {
        auto& trial = manager.begin_trial();
        const auto& accepted = manager.accepted();
        Eigen::VectorXd internal;
        return nonlinearstatic::assemble_nonlinear(
            registry, accepted, &trial, accepted.u, trial.u, false, true, internal, nullptr);
    };
    const auto initial = assemble();
    ASSERT_TRUE(initial.ok) << initial.first_error;
    ASSERT_TRUE(initial.eval_ok);
    ASSERT_NE(manager.begin_trial().incompatible_history(1), nullptr);
    ASSERT_TRUE(manager.accept_trial().ok);
    ASSERT_TRUE(assemble().ok);
    manager.discard_trial();

    manager.begin_trial().set_element(1, Component::C3D8FullLGState{});
    ASSERT_TRUE(manager.accept_trial().ok);
    const auto bad = assemble();
    EXPECT_FALSE(bad.ok);
    EXPECT_NE(bad.first_error.find("incompatible history type"), std::string::npos);
    EXPECT_NE(manager.begin_trial().full_history(1), nullptr);
    manager.discard_trial();
    EXPECT_NE(manager.accepted().full_history(1), nullptr);
}

TEST(PrepareAnalysis, RejectsParseTimeErrorsEvenWhenElementsLookValid) {
    Fixture fixture;
    add_material(fixture.data);
    fixture.property = add_section(fixture.data, 1);
    fixture.material = fixture.data.registry.view<Component::MaterialID>().front();
    add_topology_binding(fixture.data, fixture.material, {1});
    add_cube(fixture.data, 1, 1, 0.0, "C3D8R", fixture.property);

    model::diagnostics(fixture.data.registry)
        .add(model::Severity::Error, "DLOAD (line 42)", "load definition",
             "*DLOAD load type 'GRAV' is not implemented");

    const prepare::Result result =
        prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic);
    EXPECT_FALSE(result.ok);
    bool mentions_dload = false;
    for (const auto& error : result.errors) {
        if (error.find("DLOAD") != std::string::npos &&
            error.find("line 42") != std::string::npos) {
            mentions_dload = true;
        }
    }
    EXPECT_TRUE(mentions_dload);
}

TEST(PrepareAnalysis, RejectsAnalysisWithoutRequiredCapability) {
    Fixture fixture;
    add_material(fixture.data);
    auto& data = fixture.data;
    auto& registry = data.registry;
    add_topology_binding(data, registry.view<Component::MaterialID>().front(), {1});
    const entt::entity property = add_section(data, 4);
    // Valid unit C3D10: 4 corners + 6 edge midpoints (reference geometry check).
    const double corners[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const double mids[6][3] = {{0.5, 0, 0}, {0.5, 0.5, 0}, {0, 0.5, 0},
                               {0, 0, 0.5}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    std::vector<entt::entity> nodes;
    auto add_node = [&](const double (&p)[3], int uid) {
        const entt::entity node = registry.create();
        registry.emplace<Component::Position>(node, p[0], p[1], p[2]);
        registry.emplace<Component::NodeUid>(node, uid);
        nodes.push_back(node);
    };
    for (int i = 0; i < 4; ++i) add_node(corners[i], 101 + i);
    for (int i = 0; i < 6; ++i) add_node(mids[i], 105 + i);
    const entt::entity element = registry.create();
    registry.emplace<Component::ElementUid>(element, 1);
    registry.emplace<Component::ElementType>(element, 310);
    registry.emplace<Component::Connectivity>(element).nodes = nodes;
    registry.emplace<Component::PropertyRef>(element, property);
    registry.emplace<Component::ElementFormulation>(
        element, Component::ElementFormulation{"C3D10", 4, "test fixture"});
    using Kind = formulation::AnalysisKind;
    ASSERT_TRUE(prepare::prepare(data, Kind::LinearStatic).ok);
    // C3D10 首版大变形内核提供残差与切线: 非线性静力不再被拒绝。
    const auto nonlinear = prepare::prepare(data, Kind::NonlinearStatic);
    ASSERT_TRUE(nonlinear.ok) << (nonlinear.errors.empty() ? "" : nonlinear.errors.front());
    // 质量核仍未实现: 模态依旧按能力拒绝。
    const auto modal = prepare::prepare(data, Kind::Modal);
    ASSERT_FALSE(modal.ok);
    ASSERT_FALSE(modal.errors.empty());
    EXPECT_NE(modal.errors.front().find("lumped-mass"), std::string::npos);
}

// ---------------------------------------------------------------------------
// 防翻转统一检查: prepare 参考几何检查 (与 Tie ADJUST / 求解器试算同一采样集)
// ---------------------------------------------------------------------------
TEST(PrepareAnalysis, RejectsCornerInvertedReferenceHex) {
    for (const char* name : {"C3D8", "C3D8R", "C3D8I"}) {
        SCOPED_TRACE(name);
        Fixture fixture;
        add_material(fixture.data);
        const int npts = std::string(name) == "C3D8R" ? 1 : 8;
        fixture.property = add_section(fixture.data, npts);
        fixture.material = fixture.data.registry.view<Component::MaterialID>().front();
        add_topology_binding(fixture.data, fixture.material, {1});
        add_cube(fixture.data, 1, npts, 0.0, name, fixture.property);
        auto& registry = fixture.data.registry;
        const entt::entity element = registry.view<Component::ElementUid>().front();
        auto& conn = registry.get<Component::Connectivity>(element).nodes;
        // Unit cube [-0.5,0.5]^3: node 7 (1,1,1) in [0,1]^3 moves to z=-0.7.
        registry.get<Component::Position>(conn[6]).z = -0.7;

        const prepare::Result result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic);
        EXPECT_FALSE(result.ok);
        EXPECT_EQ(prepare::plan(registry), nullptr);
        ASSERT_FALSE(result.errors.empty());
        const std::string& error = result.errors.front();
        EXPECT_NE(error.find("element 1"), std::string::npos) << error;
        EXPECT_NE(error.find(name), std::string::npos) << error;
        EXPECT_NE(error.find("corner 3"), std::string::npos) << error;
        EXPECT_NE(error.find("inverted element"), std::string::npos) << error;
        EXPECT_NE(error.find("detJ"), std::string::npos) << error;
    }
}

TEST(PrepareAnalysis, RejectsReversedAndZeroVolumeReferenceGeometry) {
    {
        Fixture fixture;
        add_material(fixture.data);
        fixture.property = add_section(fixture.data, 1);
        fixture.material = fixture.data.registry.view<Component::MaterialID>().front();
        add_topology_binding(fixture.data, fixture.material, {1});
        add_cube(fixture.data, 1, 1, 0.0, "C3D8R", fixture.property);
        auto& registry = fixture.data.registry;
        const entt::entity element = registry.view<Component::ElementUid>().front();
        auto& nodes = registry.get<Component::Connectivity>(element).nodes;
        std::swap(nodes[1], nodes[3]);
        const auto result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic);
        EXPECT_FALSE(result.ok);
        ASSERT_FALSE(result.errors.empty());
        EXPECT_NE(result.errors.front().find("inverted element"), std::string::npos)
            << result.errors.front();
    }
    {
        Fixture fixture;
        add_material(fixture.data);
        fixture.property = add_section(fixture.data, 1);
        fixture.material = fixture.data.registry.view<Component::MaterialID>().front();
        add_topology_binding(fixture.data, fixture.material, {1});
        add_cube(fixture.data, 1, 1, 0.0, "C3D8R", fixture.property);
        auto& registry = fixture.data.registry;
        const entt::entity element = registry.view<Component::ElementUid>().front();
        auto& nodes = registry.get<Component::Connectivity>(element).nodes;
        for (int a = 4; a < 8; ++a) registry.get<Component::Position>(nodes[a]).z = -0.5;
        const auto result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic);
        EXPECT_FALSE(result.ok);
        ASSERT_FALSE(result.errors.empty());
        EXPECT_NE(result.errors.front().find("degenerate element"), std::string::npos)
            << result.errors.front();
    }
}

TEST(PrepareAnalysis, AcceptsUnitScaledReferenceGeometry) {
    for (double scale : {1.0e-5, 1.0e3}) {
        Fixture fixture;
        add_material(fixture.data);
        fixture.property = add_section(fixture.data, 1);
        fixture.material = fixture.data.registry.view<Component::MaterialID>().front();
        add_topology_binding(fixture.data, fixture.material, {1});
        add_cube(fixture.data, 1, 1, 0.0, "C3D8R", fixture.property);
        auto& registry = fixture.data.registry;
        for (auto [node, pos] : registry.view<Component::Position>().each()) {
            pos.x *= scale;
            pos.y *= scale;
            pos.z *= scale;
        }
        const prepare::Result result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic);
        EXPECT_TRUE(result.ok) << scale << ": "
                               << (result.errors.empty() ? "" : result.errors.front());
    }
}

TEST(PrepareAnalysis, RejectsQuadraticMidsideOnlyDistortion) {
    // C3D10: valid unit tet, then move only midside node 5 past corner 1.
    {
        Fixture fixture;
        add_material(fixture.data);
        auto& registry = fixture.data.registry;
        auto& data = fixture.data;
        fixture.property = add_section(data, 4);
        fixture.material = registry.view<Component::MaterialID>().front();
        add_topology_binding(data, fixture.material, {1});
        const double base[10][3] = {
            {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
            {0.5, 0, 0}, {0.5, 0.5, 0}, {0, 0.5, 0},
            {0, 0, 0.5}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
        std::vector<entt::entity> nodes;
        for (int i = 0; i < 10; ++i) {
            const entt::entity node = registry.create();
            registry.emplace<Component::Position>(node, base[i][0], base[i][1], base[i][2]);
            registry.emplace<Component::NodeUid>(node, 101 + i);
            nodes.push_back(node);
        }
        const entt::entity element = registry.create();
        registry.emplace<Component::ElementUid>(element, 1);
        registry.emplace<Component::ElementType>(element, 310);
        registry.emplace<Component::Connectivity>(element).nodes = nodes;
        registry.emplace<Component::PropertyRef>(element, fixture.property);
        registry.emplace<Component::ElementFormulation>(
            element, Component::ElementFormulation{"C3D10", 4, "test fixture"});
        ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::LinearStatic).ok);
        registry.get<Component::Position>(nodes[4]).x = -2.0;
        const auto result =
            prepare::prepare(data, formulation::AnalysisKind::LinearStatic);
        EXPECT_FALSE(result.ok);
        ASSERT_FALSE(result.errors.empty());
        EXPECT_NE(result.errors.front().find("invalid reference geometry"),
                  std::string::npos) << result.errors.front();
    }
    // C3D20: valid unit hex, then move only midside node 9 past corner 1.
    {
        Fixture fixture;
        add_material(fixture.data);
        auto& registry = fixture.data.registry;
        auto& data = fixture.data;
        fixture.property = add_section(data, 27);
        fixture.material = registry.view<Component::MaterialID>().front();
        add_topology_binding(data, fixture.material, {1});
        const double base[20][3] = {
            {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
            {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
            {0.5, 0, 0}, {1, 0.5, 0}, {0.5, 1, 0}, {0, 0.5, 0},
            {0.5, 0, 1}, {1, 0.5, 1}, {0.5, 1, 1}, {0, 0.5, 1},
            {0, 0, 0.5}, {1, 0, 0.5}, {1, 1, 0.5}, {0, 1, 0.5}};
        std::vector<entt::entity> nodes;
        for (int i = 0; i < 20; ++i) {
            const entt::entity node = registry.create();
            registry.emplace<Component::Position>(node, base[i][0], base[i][1], base[i][2]);
            registry.emplace<Component::NodeUid>(node, 201 + i);
            nodes.push_back(node);
        }
        const entt::entity element = registry.create();
        registry.emplace<Component::ElementUid>(element, 1);
        registry.emplace<Component::ElementType>(element, 320);
        registry.emplace<Component::Connectivity>(element).nodes = nodes;
        registry.emplace<Component::PropertyRef>(element, fixture.property);
        registry.emplace<Component::ElementFormulation>(
            element, Component::ElementFormulation{"C3D20", 27, "test fixture"});
        ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::LinearStatic).ok);
        registry.get<Component::Position>(nodes[8]).x = -2.0;
        const auto result =
            prepare::prepare(data, formulation::AnalysisKind::LinearStatic);
        EXPECT_FALSE(result.ok);
        ASSERT_FALSE(result.errors.empty());
        EXPECT_NE(result.errors.front().find("invalid reference geometry"),
                  std::string::npos) << result.errors.front();
    }
}

// 重新准备分析时, 上一份离散问题的派生数据与求解状态都必须失效
// (docs/state.md "作用域与 epoch"): 只换分析类型而保留旧自由度映射、旧接触
// 集合或旧已接受状态, 会让新分析从不属于它的起点继续计算。
TEST(PrepareAnalysis, RePreparingDropsDerivedDataAndResetsState) {
    Fixture fixture;
    add_material(fixture.data);
    fixture.property = add_section(fixture.data, 1);
    fixture.material = fixture.data.registry.view<Component::MaterialID>().front();
    add_topology_binding(fixture.data, fixture.material, {1});
    add_cube(fixture.data, 1, 1, 0.0, "C3D8R", fixture.property);

    ASSERT_TRUE(prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic).ok);

    auto& registry = fixture.data.registry;
    DofNumberingSystem::build_dof_map(registry);
    registry.ctx().emplace<ContactSurfaceCollection>();
    registry.ctx().emplace<ContactHistory>();
    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(24, 0, 0);
    state::AcceptedState& trial = manager.begin_trial();
    trial.time = 0.5;
    trial.increment = 2;
    ASSERT_TRUE(manager.accept_trial().ok);
    const std::uint64_t epoch = manager.epoch();

    ASSERT_TRUE(prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic).ok);

    // 上一份派生数据与状态全部失效; 新的准备会重建它自己的自由度映射。
    EXPECT_TRUE(registry.ctx().contains<DofMap>());
    EXPECT_FALSE(registry.ctx().contains<ContactSurfaceCollection>());
    EXPECT_FALSE(registry.ctx().contains<ContactHistory>());
    const state::StateManager* after = state::StateManager::find(registry);
    ASSERT_NE(after, nullptr);
    EXPECT_GT(after->epoch(), epoch);
    EXPECT_DOUBLE_EQ(after->accepted().time, 0.0);
    EXPECT_EQ(after->accepted().increment, 0);
    EXPECT_FALSE(after->trial_active());
}

// ---- 非线性静力分析控制的准备阶段绑定 (P1/P6) ----

namespace {

/// 一个可解的非线性静力夹具: 单个 C3D8R 单元 + 分析声明。
struct NonlinearFixture {
    DataContext data;
    entt::entity analysis = entt::null;
};

NonlinearFixture make_nonlinear_fixture() {
    NonlinearFixture fixture;
    add_material(fixture.data);
    const entt::entity property = add_section(fixture.data, 1);
    const entt::entity material =
        fixture.data.registry.view<Component::MaterialID>().front();
    add_topology_binding(fixture.data, material, {1});
    add_cube(fixture.data, 1, 1, 0.0, "C3D8R", property);

    fixture.analysis = fixture.data.registry.create();
    fixture.data.registry.emplace<Component::AnalysisID>(fixture.analysis, 1);
    fixture.data.registry.emplace<Component::AnalysisType>(fixture.analysis, "static");
    fixture.data.registry.emplace<Component::Nlgeom>(fixture.analysis, true);
    fixture.data.registry.emplace<Component::EndTime>(fixture.analysis, 1.0);
    fixture.data.analysis_entity = fixture.analysis;
    return fixture;
}

bool mentions(const prepare::Result& result, const std::string& needle) {
    for (const auto& error : result.errors) {
        if (error.find(needle) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

// 准备阶段确定实际采用的控制: runner 不再自行解释模型声明。
TEST(PrepareAnalysis, BindsNonlinearStaticControlFromTheAnalysisEntity) {
    NonlinearFixture fixture = make_nonlinear_fixture();
    auto& registry = fixture.data.registry;
    registry.emplace<Component::FixedTimeStep>(fixture.analysis, 0.25);
    registry.emplace<Component::MinTimeStep>(fixture.analysis, 1.0e-6);
    registry.emplace<Component::MaxTimeStep>(fixture.analysis, 0.5);
    registry.emplace<Component::DirectIncrement>(fixture.analysis, true);
    registry.emplace<Component::ExtrapolationControl>(
        fixture.analysis, Component::ExtrapolationControl{true, 0.2});
    registry.emplace<Component::ExactOutputTimes>(
        fixture.analysis, Component::ExactOutputTimes{{0.1, 0.25}});
    Component::ConvergenceControl cc;
    cc.residual_ratio = 2.0e-3;
    registry.emplace<Component::ConvergenceControl>(fixture.analysis, cc);

    const prepare::Result result =
        prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());

    const prepare::SolvePlan* plan = prepare::plan(registry);
    ASSERT_NE(plan, nullptr);
    ASSERT_TRUE(plan->nonlinear_static_bound);
    EXPECT_DOUBLE_EQ(plan->nonlinear_static.increment.endtime, 1.0);
    EXPECT_DOUBLE_EQ(plan->nonlinear_static.increment.initial_dt, 0.25);
    EXPECT_DOUBLE_EQ(plan->nonlinear_static.increment.min_dt, 1.0e-6);
    EXPECT_DOUBLE_EQ(plan->nonlinear_static.increment.max_dt, 0.5);
    EXPECT_TRUE(plan->nonlinear_static.increment.direct);
    EXPECT_TRUE(plan->nonlinear_static.convergence.declared);
    EXPECT_DOUBLE_EQ(plan->nonlinear_static.convergence.residual_ratio, 2.0e-3);
    EXPECT_TRUE(plan->nonlinear_static.extrapolation.enabled);
    EXPECT_DOUBLE_EQ(plan->nonlinear_static.extrapolation.min_increment_ratio, 0.2);
    ASSERT_EQ(plan->nonlinear_static.output_times.intervals.size(), 2u);
    EXPECT_DOUBLE_EQ(plan->nonlinear_static.output_times.intervals[0], 0.1);
    EXPECT_DOUBLE_EQ(plan->nonlinear_static.output_times.intervals[1], 0.25);
}

// 旧 JSON 没有 convergence_control 时沿用求解器原有紧容差判据 (兼容行为)。
TEST(PrepareAnalysis, UndeclaredConvergenceControlKeepsSolverCriteria) {
    NonlinearFixture fixture = make_nonlinear_fixture();
    const prepare::Result result =
        prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());
    const prepare::SolvePlan* plan = prepare::plan(fixture.data.registry);
    ASSERT_NE(plan, nullptr);
    EXPECT_FALSE(plan->nonlinear_static.convergence.declared);
    EXPECT_FALSE(plan->nonlinear_static.extrapolation.enabled);
    EXPECT_TRUE(plan->nonlinear_static.output_times.intervals.empty());
}

// 初始增量缺省或超过总时长时取总时长, 再受最大增量约束 (既有归一化语义)。
TEST(PrepareAnalysis, NormalizesInitialIncrementAgainstEndTimeAndMaximum) {
    NonlinearFixture fixture = make_nonlinear_fixture();
    auto& registry = fixture.data.registry;
    registry.emplace<Component::FixedTimeStep>(fixture.analysis, 5.0);
    registry.emplace<Component::MaxTimeStep>(fixture.analysis, 0.4);

    const prepare::Result result =
        prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());
    const prepare::SolvePlan* plan = prepare::plan(registry);
    ASSERT_NE(plan, nullptr);
    EXPECT_DOUBLE_EQ(plan->nonlinear_static.increment.initial_dt, 0.4);
}

// 非法声明在准备阶段拒绝, 不再由求解阶段静默采用默认值或降级算法。
TEST(PrepareAnalysis, RejectsInvalidNonlinearStaticControl) {
    {
        NonlinearFixture fixture = make_nonlinear_fixture();
        fixture.data.registry.emplace<Component::MinTimeStep>(fixture.analysis, -1.0);
        const prepare::Result result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
        EXPECT_FALSE(result.ok);
        EXPECT_TRUE(mentions(result, "minimum increment"));
        EXPECT_EQ(prepare::plan(fixture.data.registry), nullptr);
    }
    {
        NonlinearFixture fixture = make_nonlinear_fixture();
        fixture.data.registry.emplace<Component::MinTimeStep>(fixture.analysis, 0.5);
        fixture.data.registry.emplace<Component::MaxTimeStep>(fixture.analysis, 0.1);
        const prepare::Result result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
        EXPECT_FALSE(result.ok);
        EXPECT_TRUE(mentions(result, "exceeds maximum increment"));
    }
    {
        NonlinearFixture fixture = make_nonlinear_fixture();
        Component::ConvergenceControl cc;
        cc.residual_ratio = 0.0;
        fixture.data.registry.emplace<Component::ConvergenceControl>(fixture.analysis, cc);
        const prepare::Result result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
        EXPECT_FALSE(result.ok);
        EXPECT_TRUE(mentions(result, "residual_ratio"));
    }
    {
        NonlinearFixture fixture = make_nonlinear_fixture();
        Component::ConvergenceControl cc;
        cc.linear_residual_ratio = -1.0;
        fixture.data.registry.emplace<Component::ConvergenceControl>(fixture.analysis, cc);
        const prepare::Result result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
        EXPECT_FALSE(result.ok);
        EXPECT_TRUE(mentions(result, "linear_residual_ratio"));
    }
    {
        NonlinearFixture fixture = make_nonlinear_fixture();
        fixture.data.registry.emplace<Component::ExactOutputTimes>(
            fixture.analysis, Component::ExactOutputTimes{{0.1, -0.2}});
        const prepare::Result result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
        EXPECT_FALSE(result.ok);
        EXPECT_TRUE(mentions(result, "exact output time interval"));
    }
    {
        NonlinearFixture fixture = make_nonlinear_fixture();
        fixture.data.registry.emplace<Component::ExtrapolationControl>(
            fixture.analysis, Component::ExtrapolationControl{true, -0.1});
        const prepare::Result result =
            prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
        EXPECT_FALSE(result.ok);
        EXPECT_TRUE(mentions(result, "min_increment_ratio"));
    }
}

// 几何切线应力来源选择由准备阶段声明: 只有实现该选择的内核被绑定为支持。
TEST(PrepareAnalysis, DeclaresGeometryStressSourceSupportPerKernel) {
    EXPECT_TRUE(formulation::supports_geometry_stress_source(
        formulation::NonlinearKernel::C3D8RLinearElastic));
    EXPECT_TRUE(formulation::supports_geometry_stress_source(
        formulation::NonlinearKernel::C3D8Full));
    EXPECT_FALSE(formulation::supports_geometry_stress_source(
        formulation::NonlinearKernel::C3D8RHyperelastic));
    EXPECT_TRUE(formulation::supports_geometry_stress_source(
        formulation::NonlinearKernel::C3D8ILinearElastic));
    EXPECT_FALSE(formulation::supports_geometry_stress_source(
        formulation::NonlinearKernel::Tet4UL));
    EXPECT_FALSE(formulation::supports_geometry_stress_source(
        formulation::NonlinearKernel::None));

    NonlinearFixture fixture = make_nonlinear_fixture();
    const prepare::Result result =
        prepare::prepare(fixture.data, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());
    const prepare::SolvePlan* plan = prepare::plan(fixture.data.registry);
    ASSERT_NE(plan, nullptr);
    const prepare::ElementBinding* binding =
        plan->binding(fixture.data.registry.view<Component::ElementUid>().front());
    ASSERT_NE(binding, nullptr);
    EXPECT_TRUE(binding->geometry_stress_source_supported);
}

TEST(PrepareAnalysis, ResolvesUnsymmPressureTangentPolicy) {
    using Kind = formulation::AnalysisKind;
    {
        NonlinearFixture fixture = make_nonlinear_fixture();
        const prepare::Result result = prepare::prepare(fixture.data, Kind::NonlinearStatic);
        ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());
        const prepare::SolvePlan* plan = prepare::plan(fixture.data.registry);
        ASSERT_NE(plan, nullptr);
        EXPECT_EQ(plan->nonlinear_static.unsymm.requested, prepare::UnsymmPolicy::Auto);
        EXPECT_FALSE(plan->nonlinear_static.unsymm.use_full_pressure_tangent);
    }
    {
        NonlinearFixture fixture = make_nonlinear_fixture();
        fixture.data.registry.emplace<Component::UnsymmControl>(
            fixture.analysis,
            Component::UnsymmControl{Component::UnsymmMode::Symmetric});
        const prepare::Result result = prepare::prepare(fixture.data, Kind::NonlinearStatic);
        ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());
        const prepare::SolvePlan* plan = prepare::plan(fixture.data.registry);
        ASSERT_NE(plan, nullptr);
        EXPECT_EQ(plan->nonlinear_static.unsymm.requested, prepare::UnsymmPolicy::Symmetric);
        EXPECT_FALSE(plan->nonlinear_static.unsymm.use_full_pressure_tangent);
    }
    {
        NonlinearFixture fixture = make_nonlinear_fixture();
        fixture.data.registry.emplace<Component::UnsymmControl>(
            fixture.analysis,
            Component::UnsymmControl{Component::UnsymmMode::Unsymmetric});
        const prepare::Result result = prepare::prepare(fixture.data, Kind::NonlinearStatic);
        ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());
        const prepare::SolvePlan* plan = prepare::plan(fixture.data.registry);
        ASSERT_NE(plan, nullptr);
        EXPECT_EQ(plan->nonlinear_static.unsymm.requested,
                  prepare::UnsymmPolicy::Unsymmetric);
        EXPECT_TRUE(plan->nonlinear_static.unsymm.use_full_pressure_tangent);
    }
}

TEST(PrepareAnalysis, RejectsTopologyAndIntegrationMismatch) {
    auto f = make_nonlinear_fixture();
    auto& r = f.data.registry;
    const auto e = r.view<Component::ElementUid>().front();
    auto& id = r.get<Component::ElementFormulation>(e);
    using Kind = formulation::AnalysisKind;
    id.name = "C3D4";
    EXPECT_TRUE(mentions(prepare::prepare(f.data, Kind::LinearStatic), "requires topology"));
    id.name = "C3D8";
    id.integration_points = 27;
    EXPECT_TRUE(mentions(prepare::prepare(f.data, Kind::LinearStatic), "integration rule"));
    id.integration_points = 2;
    ASSERT_TRUE(prepare::prepare(f.data, Kind::LinearStatic).ok);
    r.get<Component::Connectivity>(e).nodes.pop_back();
    EXPECT_TRUE(mentions(prepare::prepare(f.data, Kind::LinearStatic), "requires topology"));
    EXPECT_EQ(prepare::plan(r), nullptr);
}

TEST(PrepareAnalysis, RequiresOneLawAndFiniteTime) {
    auto f = make_nonlinear_fixture();
    auto& r = f.data.registry;
    const auto mat = r.view<Component::MaterialID>().front();
    r.emplace<Component::ReducedPolynomialParams>(mat);
    using Kind = formulation::AnalysisKind;
    EXPECT_TRUE(mentions(prepare::prepare(f.data, Kind::NonlinearStatic), "ambiguous material"));
    r.remove<Component::ReducedPolynomialParams>(mat);
    r.get<Component::EndTime>(f.analysis).value = std::numeric_limits<double>::infinity();
    for (auto kind : {Kind::LinearStatic, Kind::Modal, Kind::Explicit}) {
        EXPECT_TRUE(mentions(prepare::prepare(f.data, kind), "end time"));
    }
}

TEST(PrepareAnalysis, RejectsExplicitWithNlgeom) {
    auto f = make_nonlinear_fixture();
    using Kind = formulation::AnalysisKind;
    // The fixture declares NLGEOM=YES; explicit has only small-strain kernels.
    EXPECT_TRUE(mentions(prepare::prepare(f.data, Kind::Explicit), "NLGEOM=YES"));
    EXPECT_EQ(prepare::plan(f.data.registry), nullptr);
    f.data.registry.get<Component::Nlgeom>(f.analysis).value = false;
    const prepare::Result result = prepare::prepare(f.data, Kind::Explicit);
    ASSERT_TRUE(result.ok) << (result.errors.empty() ? "" : result.errors.front());
}

TEST(PrepareAnalysis, ChecksEachLoadEvenWhenBindingCountMatches) {
    auto f = make_nonlinear_fixture();
    auto& r = f.data.registry;
    auto load = r.create();
    r.emplace<Component::NodalLoad>(load).dof = "z";
    auto element = r.view<Component::ElementUid>().front();
    const auto& nodes = r.get<Component::Connectivity>(element).nodes;
    for (auto node : {nodes[0], nodes[1]}) {
        r.emplace<Component::AppliedLoadRef>(node).load_entities.push_back(load);
    }
    auto run = [&] { return prepare::prepare(f.data, formulation::AnalysisKind::LinearStatic); };
    ASSERT_TRUE(run().ok);
    auto other = r.create();
    r.emplace<Component::LoadID>(other, 42);
    r.emplace<Component::NodalLoad>(other).dof = "z";
    EXPECT_TRUE(mentions(run(), "load 42"));
    r.get<Component::AppliedLoadRef>(nodes[0]).load_entities.push_back(other);
    r.get<Component::NodalLoad>(other).dof = "rx";
    EXPECT_TRUE(mentions(run(), "load 42"));
    r.get<Component::NodalLoad>(other).dof = "x";
    ASSERT_TRUE(run().ok);
    r.emplace<Component::BaseAccelerationLoad>(r.create());
    EXPECT_TRUE(mentions(run(), "unsupported base acceleration"));
}
