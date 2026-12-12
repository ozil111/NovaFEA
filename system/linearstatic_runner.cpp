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

    // 2) DOF map (prepared; rebuilt only for direct callers without a plan)
    spdlog::info("Building DOF map...");
    if (!registry.ctx().contains<DofMap>()) {
        DofNumberingSystem::build_dof_map(registry);
    }
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("LinearStatic: Failed to build DofMap.");
        return analysis::Outcome::failure("LinearStatic: failed to build the DOF map.");
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;
    if (ndof <= 0) {
        spdlog::warn("LinearStatic: Zero DOFs. Nothing to solve.");
        return analysis::Outcome::success();
    }

    // 2.5) Mortar tie preprocessing (dual mortar S2S, Puso 2004): the fixed
    //   constraint weights are assembled from the ORIGINAL geometry and,
    //   with ADJUST (Eq. 26, alpha=1), the tied slave node coordinates are
    //   relocated — a reference-geometry change. Must run before the
    //   geometry-dependent steps below (surface pressures, stiffness).
    bool has_mortar_tie = false;
    {
        auto tie_view = registry.view<Component::ContactTie>();
        for (auto e : tie_view) {
            if (registry.get<Component::ContactTie>(e).mortar_elimination) {
                has_mortar_tie = true;
                break;
            }
        }
    }
    const prepare::SolvePlan* plan = prepare::plan(registry);
    const bool materialized = plan != nullptr && plan->contact_materialized;

    if (has_mortar_tie && !materialized) {
        if (!ContactPreprocessor::build_tie_mortar(registry)) {
            return analysis::Outcome::failure(
                "LinearStatic: mortar tie preprocessing failed (including an ADJUST "
                "move that would invalidate reference element geometry); analysis "
                "and result export aborted.");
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
    //   - "mortar" (dual mortar S2S, Puso 2004): no penalty stiffness; the
    //     fixed constraint rows are applied below by DOF elimination
    //     (u = T q + u0, K' = T^T K T), replacing the plain SPC reduction.
    //     (Materialized above in step 2.5, before geometry-dependent work.)

    {
        if (!materialized && !ContactPreprocessor::build_tie_pairs(registry)) {
            spdlog::error("LinearStatic: tie preprocessing failed.");
            return analysis::Outcome::failure("LinearStatic: tie preprocessing failed.");
        }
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
    // The prepared discrete problem already carries the SPC binding and the
    // dof-space mortar tie rows; direct callers without a plan build them here.
    const prepare::SpcInfo local_spc =
        plan != nullptr ? prepare::SpcInfo{} : prepare::SpcInfo::build(registry, ndof);
    const prepare::SpcInfo& cons = plan != nullptr ? plan->spc_binding : local_spc;

    // Full solution, initialized to the declared prescribed values.
    Eigen::VectorXd u = Eigen::VectorXd::Map(cons.value.data(), ndof);
    if (has_mortar_tie) {
        // Dual mortar S2S tie: fixed constraint rows u_s = sum W u_m applied
        // by elimination (tiemortar::solve_with_tie_elimination also handles
        // the SPC reduction and the SPC-priority-over-tie rule internally).
        // The collection (and any ADJUST relocation) was materialized during
        // preparation, before geometry-dependent computations.
        const std::vector<tiemortar::TieRow> local_rows =
            plan != nullptr ? std::vector<tiemortar::TieRow>{}
                            : ContactPreprocessor::build_tie_mortar_scalar_rows(registry, dof_map);
        const std::vector<tiemortar::TieRow>& rows =
            plan != nullptr ? plan->tie_mortar_rows : local_rows;
        std::vector<int> prescribed_dofs;
        Eigen::VectorXd prescribed_vals;
        for (int d = 0; d < ndof; ++d) {
            if (cons.is_constrained[static_cast<size_t>(d)]) {
                prescribed_dofs.push_back(d);
                prescribed_vals.conservativeResize(prescribed_dofs.size());
                prescribed_vals[prescribed_dofs.size() - 1] = cons.value[d];
            }
        }
        spdlog::info("LinearStatic: applying {} mortar tie constraint row(s) "
                     "by DOF elimination.", rows.size());
        if (!tiemortar::solve_with_tie_elimination(K, F, rows,
                                                   prescribed_dofs,
                                                   prescribed_vals, u)) {
            spdlog::error("LinearStatic: mortar tie elimination solve failed "
                          "(invalid tie rows or singular system).");
            return analysis::Outcome::failure(
                "LinearStatic: mortar tie elimination solve failed (invalid tie rows "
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
        if (ldlt.info() == Eigen::Success) {
            uf = ldlt.solve(rhs);
            solved = (ldlt.info() == Eigen::Success);
        }

        if (!solved) {
            spdlog::warn("SimplicialLDLT failed. Falling back to SparseLU...");
            Eigen::SparseLU<AssemblySystem::SparseMatrix> lu;
            lu.analyzePattern(Kff);
            lu.factorize(Kff);
            if (lu.info() == Eigen::Success) {
                uf = lu.solve(rhs);
                solved = (lu.info() == Eigen::Success);
            }
        }

        if (!solved) {
            spdlog::error("LinearStatic: Failed to solve the linear system.");
            return analysis::Outcome::failure("LinearStatic: failed to solve the linear system.");
        }

        for (int fi = 0; fi < nfree; ++fi) {
            u[free_to_old[fi]] = uf[fi];
        }
    }
    }  // else (plain SPC path)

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
        VtkExporter::save(oss.str(), data_context, data_context.output_entity);
        spdlog::info("LinearStatic: Wrote output to {}", oss.str());
    }

    spdlog::info("Linear static solver completed.");
    return analysis::Outcome::success();
}

