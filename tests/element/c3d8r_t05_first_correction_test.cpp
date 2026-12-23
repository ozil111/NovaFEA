#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <limits>

#include "DataContext.h"
#include "components/mesh_components.h"
#include "dof/DofNumberingSystem.h"
#include "nonlinearstatic/NonlinearAssembly.h"
#include "nonlinearstatic/NonlinearNewton.h"
#include "parser_abaqus/AbaqusParser.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

#include "c3d8r_t05_first_correction_fixture.h"

TEST(C3D8RLargeDeformation, T05SecondIncrementFirstNewtonCorrectionMatchesAbaqus) {
    const auto& samples = t05_first_correction_fixture::nodes;
    constexpr double accepted_time = 0.1;
    constexpr double target_time = 0.2;
    const auto deck = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path()
        / "test_case/implicit/element/c3d8r/large_deformation/T05_LG/T05_LG.inp";

    DataContext data;
    ASSERT_TRUE(AbaqusParser::parse(deck.string(), data)) << deck;
    const auto prepared = prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(prepared.ok) << (prepared.errors.empty() ? "" : prepared.errors.front());

    auto& registry = data.registry;
    DofNumberingSystem::build_dof_map(registry);
    const auto& dof_map = registry.ctx().get<DofMap>();
    ASSERT_EQ(dof_map.num_total_dofs, static_cast<int>(3 * samples.size()));
    const auto constraints =
        nonlinearstatic::ConstraintInfo::build(registry, dof_map.num_total_dofs);
    ASSERT_EQ(constraints.nfree, 96);

    const double unset = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd accepted_u = Eigen::VectorXd::Constant(dof_map.num_total_dofs, unset);
    Eigen::VectorXd expected_correction = accepted_u;
    for (auto [node, label] : registry.view<const Component::NodeUid>().each()) {
        ASSERT_GE(label.value, 1);
        ASSERT_LE(label.value, static_cast<int>(samples.size()));
        const auto& sample = samples[label.value - 1];
        for (int axis = 0; axis < 3; ++axis) {
            const int dof = dof_map.get_dof_index(node, axis);
            ASSERT_GE(dof, 0);
            ASSERT_LT(dof, dof_map.num_total_dofs);
            ASSERT_TRUE(std::isnan(accepted_u[dof]));
            if (constraints.is_constrained[dof]) {
                accepted_u[dof] = 0.0;
                expected_correction[dof] = 0.0;
            } else {
                accepted_u[dof] = sample.accepted_displacement[axis];
                expected_correction[dof] = sample.first_correction[axis];
            }
        }
    }
    ASSERT_TRUE(accepted_u.allFinite());
    ASSERT_TRUE(expected_correction.allFinite());

    // Reconstruct increment 1 histories at the captured accepted configuration
    // so the test isolates the predictor solve of increment 2.
    auto& history = state::StateManager::register_in(registry);
    history.bind(dof_map.num_total_dofs, 0, 0);
    auto& first_trial = history.begin_trial();
    Eigen::VectorXd internal_force;
    const auto assembly = nonlinearstatic::assemble_nonlinear(
        registry, history.accepted(), &first_trial, history.accepted().u, accepted_u,
        /*need_tangent=*/false, /*write_trial=*/true, internal_force, nullptr);
    ASSERT_TRUE(assembly.ok) << assembly.first_error;
    ASSERT_TRUE(assembly.eval_ok);
    ASSERT_EQ(first_trial.elements.size(), 8u);
    first_trial.u = accepted_u;
    first_trial.time = accepted_time;
    first_trial.increment = 1;
    // 增量控制器历史属于已接受状态 (docs/state.md): 增量 1 起点位移为零,
    // 实际步长为 accepted_time。
    first_trial.nonlinear.previous_u = Eigen::VectorXd::Zero(dof_map.num_total_dofs);
    first_trial.nonlinear.previous_dt = accepted_time;
    first_trial.nonlinear.has_previous_increment = true;
    ASSERT_TRUE(history.accept_trial().ok);

    nonlinearstatic::PredictorControl predictor;
    predictor.dt_current = target_time - accepted_time;
    predictor.extrapolate = true;
    nonlinearstatic::ConvergenceCriteria criteria;
    // Return the trial configuration immediately after the first correction.
    // These tolerances are test controls, independent of T05's convergence criteria.
    criteria.residual_ratio = 1.0;
    criteria.correction_ratio = 1.0;
    const auto result = nonlinearstatic::run_newton_attempt(
        registry, constraints, history.accepted(), history.begin_trial(), nullptr, nullptr,
        /*has_general_contact=*/false, /*has_mortar_contact=*/false,
        history.accepted().u, target_time, /*endtime=*/1.0, &criteria, &predictor);
    ASSERT_EQ(result.status, nonlinearstatic::NewtonStatus::kConverged);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.u_trial.size(), accepted_u.size());
    ASSERT_TRUE(result.u_trial.allFinite());

    const Eigen::VectorXd correction = result.u_trial - 2.0 * accepted_u;
    double max_error = 0.0;
    int worst_node = 0;
    int worst_axis = 0;
    int worst_dof = 0;
    for (auto [node, label] : registry.view<const Component::NodeUid>().each()) {
        for (int axis = 0; axis < 3; ++axis) {
            const int dof = dof_map.get_dof_index(node, axis);
            if (constraints.is_constrained[dof]) continue;
            const double error = std::abs(correction[dof] - expected_correction[dof]);
            if (error > max_error) {
                max_error = error;
                worst_node = label.value;
                worst_axis = axis + 1;
                worst_dof = dof;
            }
        }
    }
    EXPECT_LE(max_error, 1.0e-8)
        << "T05 increment 2, first Newton correction at node " << worst_node
        << " DOF " << worst_axis << ": NovaFea " << correction[worst_dof]
        << ", Abaqus " << expected_correction[worst_dof];
}
