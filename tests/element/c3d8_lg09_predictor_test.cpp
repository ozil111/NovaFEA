#include <gtest/gtest.h>

#include <filesystem>

#include "DataContext.h"
#include "components/mesh_components.h"
#include "dof/DofNumberingSystem.h"
#include "nonlinearstatic/NonlinearAssembly.h"
#include "nonlinearstatic/NonlinearNewton.h"
#include "parser_abaqus/AbaqusParser.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

TEST(C3D8LargeDeformation, Lg09SecondIncrementPredictorK253U2MatchesAbaqus) {
    constexpr double dt = 0.05;
    const auto deck = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path()
        / "test_case/implicit/element/c3d8_lg/lg09_mesh50/lg09_mesh50.inp";
    DataContext data;
    ASSERT_TRUE(AbaqusParser::parse(deck.string(), data)) << deck;
    const auto prepared = prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic);
    ASSERT_TRUE(prepared.ok) << (prepared.errors.empty() ? "" : prepared.errors.front());

    auto& registry = data.registry;
    DofNumberingSystem::build_dof_map(registry);
    const auto& dofs = registry.ctx().get<DofMap>();
    const auto constraints =
        nonlinearstatic::ConstraintInfo::build(registry, dofs.num_total_dofs);
    ASSERT_EQ(constraints.nfree, 1346);
    int u2 = -1;
    for (auto [node, label] : registry.view<const Component::NodeUid>().each()) {
        if (label.value == 253) {
            u2 = dofs.get_dof_index(node, 1);
            break;
        }
    }
    ASSERT_GE(u2, 0);
    ASSERT_LT(u2, dofs.num_total_dofs);
    const int row = constraints.old_to_free[u2];
    ASSERT_GE(row, 0);

    // Solve increment 1 so the predictor starts with its committed stress history.
    auto& history = state::StateManager::register_in(registry);
    history.bind(dofs.num_total_dofs, 0, 0);
    auto& first = history.begin_trial();
    const nonlinearstatic::ConvergenceCriteria criteria;
    const auto result = nonlinearstatic::run_newton_attempt(
        registry, constraints, history.accepted(), first, nullptr, nullptr,
        /*has_general_contact=*/false, /*has_mortar_contact=*/false,
        history.accepted().u, dt, /*endtime=*/1.0, &criteria);
    ASSERT_EQ(result.status, nonlinearstatic::NewtonStatus::kConverged);
    ASSERT_EQ(first.elements.size(), 200u);
    first.u = result.u_trial;
    first.time = dt;
    first.increment = 1;
    ASSERT_TRUE(history.accept_trial().ok);

    // Equal DIRECT increments from zero: extrapolate prescribed and free DOFs alike.
    // Use the same stress source as Newton before the first solve of an increment.
    const auto& accepted = history.accepted();
    const Eigen::VectorXd predictor = 2.0 * accepted.u;
    Eigen::VectorXd internal_force;
    AssemblySystem::SparseMatrix tangent;
    const auto assembly = nonlinearstatic::assemble_nonlinear(
        registry, accepted, nullptr, accepted.u, predictor,
        /*need_tangent=*/true, /*write_trial=*/false, internal_force, &tangent,
        c3d8r_lg::GeometryStressSource::RotatedCommittedStress);
    ASSERT_TRUE(assembly.ok) << assembly.first_error;
    ASSERT_TRUE(assembly.geom_ok);
    const auto kff = nonlinearstatic::reduce_to_free(
        tangent, constraints.old_to_free, constraints.nfree);

    // Abaqus/Standard R2019x, Solve_direct #5, before the first correction.
    // abaqus-research 375a1ea, evidence/2026-12-14-lg09-inc2/{a/events.jsonl.gz,verify.py}
    EXPECT_NEAR(kff.coeff(row, row), 1037042.9415192406, 1e-5) << "LG09 inc=2 node 253 U2";
}
