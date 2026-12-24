// tests/nonlinearstatic/geometry_guard_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// Large-deformation geometry guard: the corner counterexample fails on the trial
// configuration only (reference remains valid), the rejected candidate leaves
// accepted history untouched, and a retry from accepted succeeds.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "DataContext.h"
#include "DofMap.h"
#include "TopologyData.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "components/property_components.h"
#include "element/FormulationRegistry.h"
#include "material/mat1/LinearElasticMatrixSystem.h"
#include "nonlinearstatic/NonlinearAssembly.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

namespace {

constexpr double kHexSigns[8][3] = {
    {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
    {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};

void expect_same_history(const Component::C3D8LGState& a,
                         const Component::C3D8LGState& b) {
    EXPECT_EQ(a.initialized, b.initialized);
    EXPECT_DOUBLE_EQ(a.evol, b.evol);
    EXPECT_DOUBLE_EQ(a.stab_energy, b.stab_energy);
    for (int i = 0; i < 6; ++i) {
        EXPECT_DOUBLE_EQ(a.stress[i], b.stress[i]);
        EXPECT_DOUBLE_EQ(a.alpha_eas[i], b.alpha_eas[i]);
        EXPECT_DOUBLE_EQ(a.le_strain[i], b.le_strain[i]);
    }
}

struct Fixture {
    DataContext data;
    entt::entity element = entt::null;
    std::vector<entt::entity> nodes;
};

void build_model(Fixture& fixture) {
    auto& registry = fixture.data.registry;
    const entt::entity material = registry.create();
    registry.emplace<Component::MaterialID>(material, 1);
    registry.emplace<Component::MaterialModel>(
        material, Component::MaterialModel{"IsotropicElastic"});
    registry.emplace<Component::LinearElasticParams>(
        material, Component::LinearElasticParams{7.85e-9, 1000.0, 0.3});
    compute_single_linear_elastic_matrix(registry, material);

    const entt::entity property = registry.create();
    registry.emplace<Component::SolidProperty>(property, 1);
    registry.emplace<Component::IntegrationPoints>(property, 1);

    for (int i = 0; i < 8; ++i) {
        const entt::entity node = registry.create();
        registry.emplace<Component::Position>(
            node, 0.5 * kHexSigns[i][0], 0.5 * kHexSigns[i][1],
            0.5 * kHexSigns[i][2]);
        registry.emplace<Component::NodeUid>(node, 101 + i);
        fixture.nodes.push_back(node);
    }
    fixture.element = registry.create();
    registry.emplace<Component::ElementUid>(fixture.element, 1);
    registry.emplace<Component::ElementType>(fixture.element, 308);
    registry.emplace<Component::Connectivity>(fixture.element).nodes = fixture.nodes;
    registry.emplace<Component::PropertyRef>(fixture.element, property);
    registry.emplace<Component::ElementFormulation>(
        fixture.element, Component::ElementFormulation{"C3D8R", 1, "test fixture"});

    auto topology = std::make_unique<TopologyData>();
    topology->element_uid_to_material_map.assign(2, entt::null);
    topology->element_uid_to_material_map[1] = material;
    registry.ctx().emplace<std::unique_ptr<TopologyData>>(std::move(topology));
}

struct TwoElementFixture {
    DataContext data;
    std::vector<entt::entity> nodes_a;  // uid 1, offset x = 0
    std::vector<entt::entity> nodes_b;  // uid 2, offset x = 2
};

void build_two_element_model(TwoElementFixture& fixture, bool fatal_first) {
    auto& registry = fixture.data.registry;
    const entt::entity material = registry.create();
    registry.emplace<Component::MaterialID>(material, 1);
    registry.emplace<Component::MaterialModel>(
        material, Component::MaterialModel{"IsotropicElastic"});
    registry.emplace<Component::LinearElasticParams>(
        material, Component::LinearElasticParams{7.85e-9, 1000.0, 0.3});
    compute_single_linear_elastic_matrix(registry, material);

    const entt::entity property = registry.create();
    registry.emplace<Component::SolidProperty>(property, 1);
    registry.emplace<Component::IntegrationPoints>(property, 1);

    const auto add_element = [&](int uid, double ox,
                                 std::vector<entt::entity>& nodes_out) {
        for (int i = 0; i < 8; ++i) {
            const entt::entity node = registry.create();
            registry.emplace<Component::Position>(
                node, ox + 0.5 * kHexSigns[i][0], 0.5 * kHexSigns[i][1],
                0.5 * kHexSigns[i][2]);
            registry.emplace<Component::NodeUid>(node, 10000 * uid + i);
            nodes_out.push_back(node);
        }
        const entt::entity element = registry.create();
        registry.emplace<Component::ElementUid>(element, uid);
        registry.emplace<Component::ElementType>(element, 308);
        registry.emplace<Component::Connectivity>(element).nodes = nodes_out;
        registry.emplace<Component::PropertyRef>(element, property);
        registry.emplace<Component::ElementFormulation>(
            element, Component::ElementFormulation{"C3D8R", 1, "test fixture"});
        return element;
    };

    if (fatal_first) {
        add_element(2, 2.0, fixture.nodes_b);
        add_element(1, 0.0, fixture.nodes_a);
    } else {
        add_element(1, 0.0, fixture.nodes_a);
        add_element(2, 2.0, fixture.nodes_b);
    }

    auto topology = std::make_unique<TopologyData>();
    topology->element_uid_to_material_map.assign(3, entt::null);
    topology->element_uid_to_material_map[1] = material;
    topology->element_uid_to_material_map[2] = material;
    registry.ctx().emplace<std::unique_ptr<TopologyData>>(std::move(topology));
}

}  // namespace

TEST(NonlinearGeometryGuard, CornerInvertedTrialCutsBackWithoutHistoryPollution) {
    Fixture fixture;
    build_model(fixture);
    auto& registry = fixture.data.registry;
    ASSERT_TRUE(prepare::prepare(fixture.data,
                                 formulation::AnalysisKind::NonlinearStatic).ok);
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;
    ASSERT_EQ(ndof, 24);
    const int node7_z = dof_map.get_dof_index(fixture.nodes[6], 2);
    ASSERT_GE(node7_z, 0);

    state::StateManager& manager = state::StateManager::register_in(registry);
    manager.bind(ndof, 0, 0);

    auto assemble = [&](const Eigen::VectorXd& u_trial) {
        if (manager.trial_active()) manager.discard_trial();
        auto& trial = manager.begin_trial();
        trial.u = u_trial;
        const auto& accepted = manager.accepted();
        Eigen::VectorXd internal;
        return nonlinearstatic::assemble_nonlinear(
            registry, accepted, &trial, accepted.u, trial.u, false, true,
            internal, nullptr);
    };

    // Reference geometry is valid; initial accepted increment succeeds.
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(ndof);
    const auto initial = assemble(zero);
    ASSERT_TRUE(initial.ok) << initial.first_error;
    ASSERT_TRUE(initial.eval_ok) << initial.fail_detail;
    ASSERT_TRUE(manager.accept_trial().ok);
    const Component::C3D8LGState before = *manager.accepted().reduced_history(1);

    // Trial endpoint only flips the cube corner 7 (center/Gauss remain positive).
    Eigen::VectorXd bad = Eigen::VectorXd::Zero(ndof);
    bad[node7_z] = -1.2;
    const auto failed = assemble(bad);
    EXPECT_FALSE(failed.eval_ok);
    EXPECT_FALSE(failed.fail_fatal);
    EXPECT_EQ(failed.fail_kind, element::ElementFailureKind::Geometry);
    EXPECT_NE(failed.fail_detail.find("element 1"), std::string::npos)
        << failed.fail_detail;
    EXPECT_NE(failed.fail_detail.find("C3D8R"), std::string::npos)
        << failed.fail_detail;
    EXPECT_NE(failed.fail_detail.find("trial endpoint"), std::string::npos)
        << failed.fail_detail;
    EXPECT_NE(failed.fail_detail.find("corner 3"), std::string::npos)
        << failed.fail_detail;
    EXPECT_NE(failed.fail_detail.find("inverted element"), std::string::npos)
        << failed.fail_detail;
    EXPECT_NE(failed.fail_detail.find("detJ"), std::string::npos)
        << failed.fail_detail;

    // Rejected candidate left accepted state and candidate history untouched.
    ASSERT_NE(manager.accepted().reduced_history(1), nullptr);
    ASSERT_NE(manager.trial().reduced_history(1), nullptr);
    expect_same_history(before, *manager.accepted().reduced_history(1));
    expect_same_history(before, *manager.trial().reduced_history(1));

    // Cutback / discard and retry from accepted with a valid trial.
    manager.discard_trial();
    EXPECT_FALSE(manager.trial_active());
    Eigen::VectorXd good = Eigen::VectorXd::Zero(ndof);
    for (int a = 0; a < 8; ++a) {
        const auto& p = registry.get<Component::Position>(fixture.nodes[a]);
        const int gz = dof_map.get_dof_index(fixture.nodes[a], 2);
        good[gz] = 0.01 * p.z;
    }
    const auto retried = assemble(good);
    ASSERT_TRUE(retried.ok) << retried.first_error;
    ASSERT_TRUE(retried.eval_ok) << retried.fail_detail;
    ASSERT_TRUE(manager.accept_trial().ok);
    EXPECT_TRUE(manager.accepted().u.isApprox(good));
    const Component::C3D8LGState& after = *manager.accepted().reduced_history(1);
    EXPECT_TRUE(after.initialized);
    double stress_delta = 0.0;
    for (int i = 0; i < 6; ++i) {
        stress_delta = std::max(stress_delta, std::abs(after.stress[i] - before.stress[i]));
    }
    EXPECT_GT(stress_delta, 1.0e-12);
    EXPECT_FALSE(manager.trial_active());
}

TEST(NonlinearGeometryGuard, FatalFailureIsReportedPreferentiallyOverRetryable) {
    // Cover both creation orders so the retryable element precedes the fatal
    // element in registry iteration for one of the cases.
    for (bool fatal_first : {false, true}) {
        SCOPED_TRACE(fatal_first ? "fatal element created first"
                                 : "retryable element created first");
        TwoElementFixture fixture;
        build_two_element_model(fixture, fatal_first);
        auto& registry = fixture.data.registry;
        ASSERT_TRUE(prepare::prepare(fixture.data,
                                     formulation::AnalysisKind::NonlinearStatic).ok);
        const auto& dof_map = registry.ctx().get<DofMap>();
        const int ndof = dof_map.num_total_dofs;
        ASSERT_EQ(ndof, 48);

        // Element 2 (uid 2) is the fatal failure: corrupt its reference geometry.
        registry.get<Component::Position>(fixture.nodes_b[6]).z = -0.7;

        // Element 1 (uid 1) is the retryable failure: flip its trial endpoint corner.
        const int node7_z = dof_map.get_dof_index(fixture.nodes_a[6], 2);
        ASSERT_GE(node7_z, 0);
        state::StateManager& manager = state::StateManager::register_in(registry);
        manager.bind(ndof, 0, 0);
        const Eigen::VectorXd zero = Eigen::VectorXd::Zero(ndof);
        Eigen::VectorXd bad = zero;
        bad[node7_z] = -1.2;
        auto& trial = manager.begin_trial();
        trial.u = bad;
        Eigen::VectorXd internal;
        const auto result = nonlinearstatic::assemble_nonlinear(
            registry, manager.accepted(), &trial, zero, bad, false, false,
            internal, nullptr);
        EXPECT_FALSE(result.eval_ok);
        EXPECT_TRUE(result.fail_fatal);
        EXPECT_EQ(result.fail_kind, element::ElementFailureKind::Geometry);
        EXPECT_EQ(result.fail_count, 2);
        EXPECT_EQ(result.fail_uid, 2);
        EXPECT_NE(result.fail_detail.find("element 2"), std::string::npos)
            << result.fail_detail;
        EXPECT_NE(result.fail_detail.find("reference"), std::string::npos)
            << result.fail_detail;
        EXPECT_NE(result.fail_detail.find("inverted element"),
                  std::string::npos)
            << result.fail_detail;
        manager.discard_trial();
    }
}
