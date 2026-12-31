// linearstatic_runner.cpp
// Linear static solver driver
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */

#include <spdlog/spdlog.h>
#include "AnalysisOutcome.h"
#include "DataContext.h"
#include "assemble/AssemblySystem.h"
#include "components/mesh_components.h"
#include "components/analysis_component.h"
#include "components/load_components.h"
#include "dof/DofNumberingSystem.h"
#include "load/LoadSystem.h"
#include "material/dmatMain.h"
#include "material/mat1/LinearElasticMatrixSystem.h"
#include "components/material_components.h"
#include "components/contact_components.h"
#include "contact/ContactPreprocessor.h"
#include "contact/ImplicitContact.h"
#include "contact/TieMortar.h"
#include "mesh/TopologySystems.h"
#include "prepare/PrepareAnalysis.h"
#include "prepare/SpcConstraints.h"
#include "output/VtkExporter.h"
#include "solve/LdltPivotDiagnostics.h"
#include "solve/LdltPivotLog.h"

#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <array>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static Eigen::VectorXd build_force_vector(entt::registry& registry, int ndof) {
    Eigen::VectorXd F = Eigen::VectorXd::Zero(ndof);
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("LinearStatic: DofMap not found in Context. Build DOF map first.");
        return F;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();

    auto node_view = registry.view<Component::Position>();
    for (auto node_entity : node_view) {
        if (!dof_map.has_node(node_entity)) continue;
        if (!registry.all_of<Component::ExternalForce>(node_entity)) continue;

        const auto& f = registry.get<Component::ExternalForce>(node_entity);
        int ix = dof_map.get_dof_index(node_entity, 0);
        int iy = dof_map.get_dof_index(node_entity, 1);
        int iz = dof_map.get_dof_index(node_entity, 2);
        if (ix >= 0 && ix < ndof) F[ix] += f.fx;
        if (iy >= 0 && iy < ndof) F[iy] += f.fy;
        if (iz >= 0 && iz < ndof) F[iz] += f.fz;
    }
    return F;
}
}  // namespace

analysis::Outcome run_linearstatic_solver(DataContext& data_context) {
    spdlog::info("Starting linear static solver...");
    auto& registry = data_context.registry;

    // 1) Material D matrices
    spdlog::info("Computing material D matrices...");
    {
        auto material_view = registry.view<Component::MaterialModel>();
        size_t material_count = 0;
        for (auto material_entity : material_view) {
            spdlog::info("  Material entity {}: computing D matrix...",
                         static_cast<std::uint64_t>(material_entity));
            dmat_main(registry, material_entity);
            material_count++;
        }
        spdlog::info("Computed D matrices for {} material(s).", material_count);
    }

    // 2) 已准备的离散问题: 自由度映射、接触/Tie 集合、SPC 与约束行都在其中。
    const prepare::SolvePlan* plan = prepare::plan(registry);
    if (plan == nullptr) {
        spdlog::error("LinearStatic: no prepared discrete problem.");
        return analysis::Outcome::failure(
            "LinearStatic: no prepared discrete problem; call prepare() first.");
    }
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("LinearStatic: prepared problem has no DOF map.");
        return analysis::Outcome::failure("LinearStatic: prepared problem has no DOF map.");
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;
    if (ndof <= 0) {
        return analysis::Outcome::failure("LinearStatic: zero DOFs.");
    }

    // 2.5) Tie (bonded) constraints applied by exact DOF elimination: the
    //   surface-to-surface (dual mortar) and node-to-surface rows were
    //   materialized during preparation, before every geometry-dependent
    //   step below.
    bool has_elimination_tie = false;
    {
        auto tie_view = registry.view<Component::ContactTie>();
        for (auto e : tie_view) {
            if (registry.get<Component::ContactTie>(e).method ==
                Component::TieMethod::Elimination) {
                has_elimination_tie = true;
                break;
            }
        }
    }

    // 3) Apply loads at end-time (static)
    double load_time = 1.0;  // default end time
    {
        auto analysis_view = registry.view<Component::AnalysisType, Component::EndTime>();
        for (auto e : analysis_view) {
            load_time = registry.get<Component::EndTime>(e).value;
            break;
        }
    }
    spdlog::info("Applying loads (t={})...", load_time);
    LoadSystem::reset_external_forces(registry);
    LoadSystem::apply_nodal_loads(registry, load_time);
    LoadSystem::apply_surface_pressures(registry, load_time);
    Eigen::VectorXd F = build_force_vector(registry, ndof);

    // 4) Assemble global stiffness K
    spdlog::info("Assembling global stiffness matrix...");
    AssemblySystem::SparseMatrix K;
    
    // AssemblySystem needs TopologyData for (element -> material) mapping.
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("TopologyData not found. Building topology before assembly...");
        TopologySystems::extract_topology(registry);
    }
    AssemblySystem::assemble_stiffness(registry, K);
    if (K.rows() != ndof || K.cols() != ndof) {
        spdlog::error("LinearStatic: Stiffness matrix size mismatch. K is {}x{}, expected {}x{}.",
                      K.rows(), K.cols(), ndof, ndof);
        return analysis::Outcome::failure("LinearStatic: stiffness matrix size mismatch.");
    }

    // 4.5) Tie (bonded) contributions, by ContactTie method:
    //   - "penalty" (default): K += k * G^T G; the position-adjusted
    //     constraint is homogeneous in u, so the linear path needs tangent
    //     blocks only. SPC-reduced DOFs keep their priority: the existing
    //     reduction moves tied-to-SPC column contributions to the RHS.
    //   - "elimination" (surface-to-surface dual mortar, Puso 2004, and
    //     node-to-surface projection weights): no penalty stiffness; the
    //     fixed constraint rows are applied below by DOF elimination
    //     (u = T q + u0, K' = T^T K T), replacing the plain SPC reduction.
    //     (Materialized above in step 2.5, before geometry-dependent work.)

    {
        std::vector<AssemblySystem::Triplet> tie_triplets;
        ImplicitContact::assemble_tie(registry, Eigen::VectorXd::Zero(ndof),
                                      /*F_int=*/nullptr, &tie_triplets);
        if (!tie_triplets.empty()) {
            AssemblySystem::SparseMatrix K_tie(ndof, ndof);
            K_tie.setFromTriplets(tie_triplets.begin(), tie_triplets.end());
            K += K_tie;
            K.makeCompressed();
            spdlog::info("LinearStatic: added tie penalty stiffness ({} triplet(s)).",
                         tie_triplets.size());
        }
    }

    // 5) Constraints (SPC) and reduction / mortar tie elimination
    spdlog::info("Collecting SPC constraints...");
    // The prepared discrete problem carries the SPC binding and the dof-space
    // mortar tie rows; this runner only decides how the values are applied.
    const prepare::SpcInfo& cons = plan->spc_binding;

    // Full solution, initialized to the declared prescribed values.
    Eigen::VectorXd u = Eigen::VectorXd::Map(cons.value.data(), ndof);
    if (has_elimination_tie) {
        // Fixed constraint rows u_s = sum W u_m applied by elimination
        // (tiemortar::solve_with_tie_elimination also handles the SPC
        // reduction and the SPC-priority-over-tie rule internally). The
        // surface-to-surface and node-to-surface rows share one transform.
        // The collections (and any ADJUST relocation) were materialized
        // during preparation, before geometry-dependent computations.
        std::vector<tiemortar::TieRow> rows = plan->tie_mortar_rows;
        rows.insert(rows.end(), plan->tie_node_rows.begin(),
                    plan->tie_node_rows.end());
        std::vector<int> prescribed_dofs;
        Eigen::VectorXd prescribed_vals;
        for (int d = 0; d < ndof; ++d) {
            if (cons.is_constrained[static_cast<size_t>(d)]) {
                prescribed_dofs.push_back(d);
                prescribed_vals.conservativeResize(prescribed_dofs.size());
                prescribed_vals[prescribed_dofs.size() - 1] = cons.value[d];
            }
        }
        spdlog::info("LinearStatic: applying {} tie constraint row(s) "
                     "({} surface-to-surface, {} node-to-surface) by DOF "
                     "elimination.", rows.size(),
                     plan->tie_mortar_rows.size(), plan->tie_node_rows.size());
        solve::PivotReport pivot_report;
        const bool tie_solved = tiemortar::solve_with_tie_elimination(
            K, F, rows, prescribed_dofs, prescribed_vals, u, &pivot_report);
        solve::log_pivot_report(registry, pivot_report, "LinearStatic");
        if (!tie_solved) {
            spdlog::error("LinearStatic: tie elimination solve failed "
                          "(invalid tie rows or singular system).");
            return analysis::Outcome::failure(
                "LinearStatic: tie elimination solve failed (invalid tie rows "
                "or singular system).");
        }
    } else {

    // Free-dof mapping comes from the SPC binding (no second derivation).
    const std::vector<int>& old_to_free = cons.old_to_free;
    const std::vector<int>& free_to_old = cons.free_to_old;
    const int nfree = cons.nfree;
    if (nfree == 0) {
        spdlog::warn("LinearStatic: All DOFs are constrained. Skipping solve.");
    }

    // Build reduced system K_ff and adjusted RHS: F_f - K_fc * u_c
    spdlog::info("Building reduced system (free DOFs = {})...", nfree);
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(static_cast<size_t>(K.nonZeros()));
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nfree);

    // Initialize rhs from F on free dofs
    for (int fi = 0; fi < nfree; ++fi) {
        rhs[fi] = F[free_to_old[fi]];
    }

    // Row-major: efficient row iteration
    for (int i = 0; i < K.outerSize(); ++i) {
        const int fi = old_to_free[i];
        if (fi < 0) {
            continue; // constrained row does not appear in reduced system
        }
        for (AssemblySystem::SparseMatrix::InnerIterator it(K, i); it; ++it) {
            const int j = it.col();
            const double v = it.value();
            const int fj = old_to_free[j];
            if (fj >= 0) {
                triplets.emplace_back(fi, fj, v);
            } else if (cons.is_constrained[static_cast<size_t>(j)]) {
                rhs[fi] -= v * cons.value[j];
            }
        }
    }

    AssemblySystem::SparseMatrix Kff(nfree, nfree);
    Kff.setFromTriplets(triplets.begin(), triplets.end());
    Kff.makeCompressed();

    // 6) Solve (plain SPC-reduced path)
    if (nfree > 0) {
        spdlog::info("Solving linear system...");

        Eigen::SimplicialLDLT<AssemblySystem::SparseMatrix> ldlt;
        ldlt.compute(Kff);

        Eigen::VectorXd uf;
        bool solved = false;
        solve::PivotReport pivot_report;
        if (ldlt.info() == Eigen::Success) {
            // Reduced equation fi maps to global dof free_to_old[fi].
            pivot_report =
                solve::check_ldlt_pivots(ldlt, Kff, free_to_old.data());
            uf = ldlt.solve(rhs);
            solved = (ldlt.info() == Eigen::Success) && uf.allFinite();
        }

        if (!solved) {
            spdlog::warn("SimplicialLDLT failed. Falling back to SparseLU...");
            Eigen::SparseLU<AssemblySystem::SparseMatrix> lu;
            lu.analyzePattern(Kff);
            lu.factorize(Kff);
            if (lu.info() == Eigen::Success) {
                uf = lu.solve(rhs);
                solved = (lu.info() == Eigen::Success) && uf.allFinite();
            }
        }

        // Warnings stay even when a later fallback produces the solution;
        // they describe the LDLT attempt and do not fail the analysis.
        solve::log_pivot_report(registry, pivot_report, "LinearStatic");
        if (!solved) {
            spdlog::error("LinearStatic: Failed to solve the linear system.");
            return analysis::Outcome::failure("LinearStatic: failed to solve the linear system.");
        }

        for (int fi = 0; fi < nfree; ++fi) {
            u[free_to_old[fi]] = uf[fi];
        }
    }
    }  // else (plain SPC path)

    if (!u.allFinite()) {
        spdlog::error("LinearStatic: solution contains non-finite displacement values.");
        return analysis::Outcome::failure(
            "LinearStatic: solution contains non-finite displacement values.");
    }

    // 7) Write back displacement for output. Position stays the reference
    //    configuration: the current configuration is Position + Displacement.
    spdlog::info("Writing displacements back to registry...");
    auto node_view = registry.view<Component::Position>();
    for (auto node_entity : node_view) {
        if (!dof_map.has_node(node_entity)) continue;

        const int ix = dof_map.get_dof_index(node_entity, 0);
        const int iy = dof_map.get_dof_index(node_entity, 1);
        const int iz = dof_map.get_dof_index(node_entity, 2);

        const double dx = (ix >= 0 && ix < ndof) ? u[ix] : 0.0;
        const double dy = (iy >= 0 && iy < ndof) ? u[iy] : 0.0;
        const double dz = (iz >= 0 && iz < ndof) ? u[iz] : 0.0;

        if (!registry.all_of<Component::Displacement>(node_entity)) {
            registry.emplace<Component::Displacement>(node_entity, dx, dy, dz);
        } else {
            auto& disp = registry.get<Component::Displacement>(node_entity);
            disp.dx = dx;
            disp.dy = dy;
            disp.dz = dz;
        }
    }

    // 8) Optional output (single snapshot)
    const bool has_cli_output = !data_context.cli_output_path.empty();
    const bool do_output = (!has_cli_output &&
                            data_context.output_entity != entt::null &&
                            registry.valid(data_context.output_entity));
    if (do_output) {
        std::filesystem::create_directories("result");
        std::ostringstream oss;
        oss << "result/static_" << std::setfill('0') << std::setw(4) << 0 << ".vtk";
        if (!VtkExporter::save(oss.str(), data_context, data_context.output_entity)) {
            spdlog::error("LinearStatic: failed to write output to {}", oss.str());
            return analysis::Outcome::failure(
                "LinearStatic: result output failed: the result frame could not be written.");
        }
        spdlog::info("LinearStatic: Wrote output to {}", oss.str());
    }

    spdlog::info("Linear static solver completed.");
    return analysis::Outcome::success();
}

