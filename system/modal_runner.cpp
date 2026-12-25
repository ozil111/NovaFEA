// modal_runner.cpp
// Modal (linear perturbation *FREQUENCY) solver driver
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */

#include <spdlog/spdlog.h>
#include "modal_runner.h"
#include "DataContext.h"
#include "assemble/AssemblySystem.h"
#include "components/mesh_components.h"
#include "components/analysis_component.h"
#include "components/contact_components.h"
#include "components/load_components.h"
#include "components/material_components.h"
#include "contact/ContactPreprocessor.h"
#include "contact/ImplicitContact.h"
#include "contact/TieMortar.h"
#include "dof/DofNumberingSystem.h"
#include "mass/MassSystem.h"
#include "prepare/PrepareAnalysis.h"
#include "prepare/SpcConstraints.h"
#include "material/dmatMain.h"
#include "mesh/TopologySystems.h"

#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <iostream>  // Eigen/MetisSupport uses std::cerr without including it
#include <Eigen/MetisSupport>
#if defined(NOVA_PARDISO)
#include <Eigen/PardisoSupport>
#endif

#include <array>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Diagonal lumped-mass matrix over all mapped node DOFs.
static AssemblySystem::SparseMatrix build_diagonal_mass(
    entt::registry& registry, const DofMap& dof_map, int ndof) {
    std::vector<AssemblySystem::Triplet> triplets;
    triplets.reserve(static_cast<size_t>(registry.view<Component::Mass>().size()) * 3);

    auto node_view = registry.view<Component::Mass>();
    for (auto node_entity : node_view) {
        if (!dof_map.has_node(node_entity)) continue;
        const double m = registry.get<Component::Mass>(node_entity).value;
        if (m <= 0.0) continue;
        for (int d = 0; d < 3; ++d) {
            const int gi = dof_map.get_dof_index(node_entity, d);
            if (gi >= 0 && gi < ndof) {
                triplets.emplace_back(gi, gi, m);
            }
        }
    }
    AssemblySystem::SparseMatrix M(ndof, ndof);
    M.setFromTriplets(triplets.begin(), triplets.end());
    return M;
}

// Dense multi-RHS solve: each RHS column decouples in the triangular solves,
// so the columns are distributed across OpenMP threads. The factorization is
// read-only during solve.
template <typename Factor>
static Eigen::MatrixXd solve_parallel(const Factor& factor,
                                      const Eigen::MatrixXd& B) {
    Eigen::MatrixXd X(B.rows(), B.cols());
    const int cols = static_cast<int>(B.cols());
#pragma omp parallel for schedule(dynamic, 1) if (cols > 1)
    for (int j = 0; j < cols; ++j) {
        const Eigen::VectorXd rhs = B.col(j);
        X.col(j) = factor.solve(rhs);
    }
    return X;
}

// Subspace iteration core (Bathe): Z = K^-1 M X, M-orthonormalize,
// Rayleigh-Ritz on the p x p projection. `k_solve` solves K B = rhs for a
// dense multi-RHS block. Returns the ascending lowest num_modes eigenvalues.
static bool subspace_iteration(
    const std::function<Eigen::MatrixXd(const Eigen::MatrixXd&)>& k_solve,
    const AssemblySystem::SparseMatrix& K,
    const AssemblySystem::SparseMatrix& M,
    int num_modes,
    Eigen::VectorXd& eigenvalues_out)
{
    const int n = static_cast<int>(K.rows());
    const int p = std::min(n, num_modes + 12);  // buffer for faster convergence

    std::mt19937 rng(42u);
    std::normal_distribution<double> dist(0.0, 1.0);
    Eigen::MatrixXd X(n, p);
    for (int j = 0; j < p; ++j) {
        for (int i = 0; i < n; ++i) {
            X(i, j) = dist(rng);
        }
    }

    const int max_iter = 300;
    const double tol = 1e-7;
    Eigen::VectorXd lam = Eigen::VectorXd::Zero(p);
    bool converged = false;
    double last_delta = std::numeric_limits<double>::infinity();
    int last_iter = 0;

    for (int iter = 1; iter <= max_iter; ++iter) {
        last_iter = iter;
        // Z0 = K^-1 (M X): inverse iteration emphasizes the lowest modes.
        Eigen::MatrixXd R = M * X;
        Eigen::MatrixXd Z0 = k_solve(R);
        // Numerical guard: purge non-finite columns.
        if (!Z0.allFinite()) {
            spdlog::error("Modal: subspace iteration diverged at step {}.", iter);
            return false;
        }

        // M-orthonormalize via Cholesky of C = Z0^T M Z0.
        Eigen::MatrixXd C = Z0.transpose() * (M * Z0);
        Eigen::LLT<Eigen::MatrixXd> llt(C);
        if (llt.info() != Eigen::Success) {
            spdlog::error("Modal: mass projection lost positive definiteness "
                          "(zero/negative mass on free DOFs?) at step {}.", iter);
            return false;
        }
        Eigen::MatrixXd LiT =
            llt.matrixL().transpose().solve(Eigen::MatrixXd::Identity(p, p));
        Eigen::MatrixXd Z = Z0 * LiT;  // now Z^T M Z = I

        // Rayleigh-Ritz on the p x p projection. K Z0 equals the solve RHS R
        // (K K^-1 M X = M X), so Z^T K Z = LiT^T (Z0^T R) LiT without forming
        // the sparse product K * Z.
        Eigen::MatrixXd Kp = LiT.transpose() * (Z0.transpose() * R) * LiT;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Kp);
        if (es.info() != Eigen::Success) {
            spdlog::error("Modal: Rayleigh-Ritz eigensolve failed at step {}.", iter);
            return false;
        }
        const Eigen::VectorXd& lam_new = es.eigenvalues();  // ascending
        if (!lam_new.allFinite()) return false;
        X = Z * es.eigenvectors();

        // Convergence on the requested lowest modes.
        double delta = 0.0;
        for (int i = 0; i < num_modes; ++i) {
            const double denom = std::max(std::abs(lam_new[i]), 1e-300);
            delta = std::max(delta,
                             std::abs(lam_new[i] - lam[i]) / denom);
        }
        lam = lam_new;
        last_delta = delta;
        if (iter > 1 && delta < tol) {
            converged = true;
            break;
        }
    }

    if (!converged) {
        spdlog::error("Modal: subspace iteration reached {} steps without "
                     "convergence (last relative change {:.3e}); results are "
                     "unconverged.", max_iter, last_delta);
        return false;
    }

    spdlog::info("Modal: subspace iteration converged in step {} "
                 "(last relative change {:.3e}).",
                 last_iter, last_delta);
    eigenvalues_out = lam.head(num_modes);
    return true;
}

// Generalized symmetric eigenproblem K phi = lambda M phi for the lowest
// num_modes eigenvalues. Factorizes K once (MKL PardisoLLT when available,
// then PardisoLDLT; SimplicialLDLT with METIS ordering and AMD / SparseLU
// fallbacks, same policy family as tie elimination and linearstatic_runner)
// and runs subspace iteration with it.
static bool generalized_subspace_eigen(
    const AssemblySystem::SparseMatrix& K,
    const AssemblySystem::SparseMatrix& M,
    int num_modes,
    Eigen::VectorXd& eigenvalues_out)
{
    const int n = static_cast<int>(K.rows());
    if (n <= 0 || K.cols() != n || M.rows() != n || M.cols() != n) {
        spdlog::error("Modal: inconsistent K/M sizes ({}x{}, {}x{}).",
                      K.rows(), K.cols(), M.rows(), M.cols());
        return false;
    }
    if (num_modes <= 0) {
        spdlog::error("Modal: non-positive eigenvalue request {}.", num_modes);
        return false;
    }
    if (num_modes > n) {
        spdlog::warn("Modal: requesting {} modes from a {}-DOF system; capped.",
                     num_modes, n);
        num_modes = n;
    }

#if defined(NOVA_PARDISO)
    {
        Eigen::PardisoLLT<AssemblySystem::SparseMatrix> pardiso;
        // The reduced K is symmetric positive definite after SPC/tie
        // elimination. Skip Pardiso iterative refinement: each subspace RHS is
        // only projected (Rayleigh-Ritz), and refinement multiplied the solve
        // cost several-fold without changing the extracted modes beyond
        // round-off.
        pardiso.pardisoParameterArray()[7] = 0;
        pardiso.analyzePattern(K);
        if (pardiso.info() == Eigen::Success) {
            pardiso.factorize(K);
            if (pardiso.info() == Eigen::Success) {
                return subspace_iteration(
                    [&pardiso](const Eigen::MatrixXd& B) {
                        return Eigen::MatrixXd(pardiso.solve(B));
                    },
                    K, M, num_modes, eigenvalues_out);
            }
        }
        spdlog::warn("Modal: PardisoLLT failed (info={}); "
                     "falling back to PardisoLDLT/SimplicialLDLT.",
                     static_cast<int>(pardiso.info()));
    }
    {
        Eigen::PardisoLDLT<AssemblySystem::SparseMatrix> pardiso;
        pardiso.analyzePattern(K);
        if (pardiso.info() == Eigen::Success) {
            pardiso.factorize(K);
            if (pardiso.info() == Eigen::Success) {
                return subspace_iteration(
                    [&pardiso](const Eigen::MatrixXd& B) {
                        return Eigen::MatrixXd(pardiso.solve(B));
                    },
                    K, M, num_modes, eigenvalues_out);
            }
        }
        spdlog::warn("Modal: PardisoLDLT failed (info={}); "
                     "falling back to SimplicialLDLT.",
                     static_cast<int>(pardiso.info()));
    }
#endif

    Eigen::SimplicialLDLT<AssemblySystem::SparseMatrix, Eigen::Lower,
                          Eigen::MetisOrdering<int>>
        ldlt;
    ldlt.compute(K);
    if (ldlt.info() == Eigen::Success) {
        return subspace_iteration(
            [&ldlt](const Eigen::MatrixXd& B) {
                return solve_parallel(ldlt, B);
            },
            K, M, num_modes, eigenvalues_out);
    }

    Eigen::SimplicialLDLT<AssemblySystem::SparseMatrix> ldlt_amd;
    ldlt_amd.compute(K);
    if (ldlt_amd.info() == Eigen::Success) {
        return subspace_iteration(
            [&ldlt_amd](const Eigen::MatrixXd& B) {
                return solve_parallel(ldlt_amd, B);
            },
            K, M, num_modes, eigenvalues_out);
    }

    spdlog::warn("Modal: SimplicialLDLT factorization failed; "
                 "falling back to SparseLU.");
    Eigen::SparseLU<AssemblySystem::SparseMatrix> lu;
    lu.analyzePattern(K);
    lu.factorize(K);
    if (lu.info() != Eigen::Success) {
        spdlog::error("Modal: K factorization failed (LDLT and SparseLU).");
        return false;
    }
    return subspace_iteration(
        [&lu](const Eigen::MatrixXd& B) { return lu.solve(B); },
        K, M, num_modes, eigenvalues_out);
}

static bool write_frequency_csv(const std::string& path,
                                const Eigen::VectorXd& eigenvalues) {
    std::ofstream out(path);
    if (!out.is_open()) {
        spdlog::error("Modal: cannot open {}", path);
        return false;
    }
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "mode,eigenvalue,frequency_rad,frequency_hz\n";
    for (int i = 0; i < eigenvalues.size(); ++i) {
        const double lam = std::max(eigenvalues[i], 0.0);
        const double omega = std::sqrt(lam);
        out << (i + 1) << ',' << lam << ',' << omega << ','
            << (omega / (2.0 * M_PI)) << '\n';
    }
    spdlog::info("Modal: wrote {} ({} modes)", path, eigenvalues.size());
    return true;
}

}  // namespace

analysis::Outcome run_modal_solver(DataContext& data_context) {
    spdlog::info("Starting modal solver...");

    auto& registry = data_context.registry;

    // 1) Material D matrices
    spdlog::info("Computing material D matrices...");
    {
        auto material_view = registry.view<Component::MaterialModel>();
        size_t material_count = 0;
        for (auto material_entity : material_view) {
            dmat_main(registry, material_entity);
            material_count++;
        }
        spdlog::info("Computed D matrices for {} material(s).", material_count);
    }

    // 2) 已准备的离散问题: 自由度映射、接触/Tie 集合、SPC 与约束行都在其中。
    const prepare::SolvePlan* plan = prepare::plan(registry);
    if (plan == nullptr) {
        spdlog::error("Modal: no prepared discrete problem.");
        return analysis::Outcome::failure(
            "Modal: no prepared discrete problem; call prepare() first.");
    }
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("Modal: prepared problem has no DOF map.");
        return analysis::Outcome::failure("Modal: prepared problem has no DOF map.");
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;
    if (ndof <= 0) {
        spdlog::warn("Modal: Zero DOFs. Nothing to solve.");
        return analysis::Outcome::failure(
            "Modal: zero DOFs; no frequency results were produced.");
    }

    // 3) Mortar tie (dual mortar S2S, Puso 2004): constraint weights and any
    //   ADJUST reference-geometry relocation were materialized during
    //   preparation, before the geometry-dependent steps below.
    bool has_mortar_tie = false;
    {
        auto tie_view = registry.view<Component::ContactTie>();
        for (auto e : tie_view) {
            const auto& tie = registry.get<Component::ContactTie>(e);
            // Node-to-surface elimination is rejected at preparation for this
            // analysis, so only the surface-to-surface rows can appear here.
            if (tie.method == Component::TieMethod::Elimination &&
                tie.type == Component::TieType::SurfaceToSurface) {
                has_mortar_tie = true;
                break;
            }
        }
    }

    // 4) Topology (element -> material mapping for stiffness and mass kernels)
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("TopologyData not found. Building topology before assembly...");
        TopologySystems::extract_topology(registry);
    }

    // 5) Lumped mass (diagonal). Same element lumping as the explicit path:
    //    row sums of the consistent mass matrix (Abaqus convention).
    MassSystem::compute_lumped_mass(registry);
    const AssemblySystem::SparseMatrix M_full = build_diagonal_mass(registry, dof_map, ndof);
    const double total_mass = M_full.diagonal().sum();
    spdlog::info("Modal: total lumped mass = {:.6e}", total_mass);
    if (total_mass <= 0.0) {
        spdlog::error("Modal: zero total mass (missing *DENSITY?); cannot "
                      "extract frequencies.");
        return analysis::Outcome::failure(
            "Modal: zero total mass (missing *DENSITY?).");
    }

    // 6) Assemble global stiffness K (+ tie penalty stiffness)
    spdlog::info("Assembling global stiffness matrix...");
    AssemblySystem::SparseMatrix K;
    AssemblySystem::assemble_stiffness(registry, K);
    if (K.rows() != ndof || K.cols() != ndof) {
        spdlog::error("Modal: Stiffness matrix size mismatch. K is {}x{}, expected {}x{}.",
                      K.rows(), K.cols(), ndof, ndof);
        return analysis::Outcome::failure("Modal: stiffness matrix size mismatch.");
    }

    {
        std::vector<AssemblySystem::Triplet> tie_triplets;
        ImplicitContact::assemble_tie(registry, Eigen::VectorXd::Zero(ndof),
                                      /*F_int=*/nullptr, &tie_triplets);
        if (!tie_triplets.empty()) {
            AssemblySystem::SparseMatrix K_tie(ndof, ndof);
            K_tie.setFromTriplets(tie_triplets.begin(), tie_triplets.end());
            K += K_tie;
            K.makeCompressed();
            spdlog::info("Modal: added tie penalty stiffness ({} triplet(s)).",
                         tie_triplets.size());
        }
    }

    // 7) Constraints (SPC). Nonzero prescribed values act as zero for the
    //    linear perturbation extraction (red-phase simplification).
    spdlog::info("Collecting SPC constraints...");
    const prepare::SpcInfo& cons = plan->spc_binding;

    // 8) Requested mode count (from the dispatched analysis entity, matching
    //    main_novafea.cpp; inactive analysis entries are ignored)
    int num_modes = 6;
    {
        if (data_context.analysis_entity != entt::null
            && registry.valid(data_context.analysis_entity)
            && registry.all_of<Component::NumEigenvalues>(data_context.analysis_entity)) {
            num_modes = registry.get<Component::NumEigenvalues>(
                data_context.analysis_entity).value;
        }
        if (num_modes <= 0) {
            spdlog::warn("Modal: non-positive eigenvalue request {}; using 6.",
                         num_modes);
            num_modes = 6;
        }
    }
    spdlog::info("Modal: requesting {} lowest mode(s).", num_modes);

    // 9) Reduce K and M to the constraint manifold and solve
    Eigen::VectorXd eigenvalues;
    bool solved = false;
    if (has_mortar_tie) {
        // Dual mortar S2S tie: K' = T^T K T and M' = T^T M T on the retained
        // DOFs (non-prescribed, non-slave). SPC priority and the substitution
        // of acyclic chained ties follow tiemortar::solve_with_tie_elimination.
        const std::vector<tiemortar::TieRow>& rows = plan->tie_mortar_rows;
        std::vector<int> prescribed_dofs;
        for (int d = 0; d < ndof; ++d) {
            if (cons.is_constrained[static_cast<size_t>(d)]) {
                prescribed_dofs.push_back(d);
            }
        }
        spdlog::info("Modal: applying {} mortar tie constraint row(s) "
                     "by DOF elimination.", rows.size());

        tiemortar::TieEliminationTransform transform;
        if (!transform.init(ndof, rows, prescribed_dofs)) {
            spdlog::error("Modal: mortar tie elimination transform failed "
                          "(cyclic chain or invalid rows).");
            return analysis::Outcome::failure(
                "Modal: mortar tie elimination transform failed (cyclic chain or "
                "invalid rows).");
        }
        const AssemblySystem::SparseMatrix K_red = transform.apply_tangent(K);
        const AssemblySystem::SparseMatrix M_red = transform.apply_tangent(M_full);
        spdlog::info("Modal: reduced system (retained DOFs = {}).",
                     transform.nretained());
        solved = generalized_subspace_eigen(K_red, M_red, num_modes, eigenvalues);
    } else {
        std::vector<int> free_to_old;
        free_to_old.reserve(static_cast<size_t>(ndof));
        for (int i = 0; i < ndof; ++i) {
            if (!cons.is_constrained[static_cast<size_t>(i)]) {
                free_to_old.push_back(i);
            }
        }
        const int nfree = static_cast<int>(free_to_old.size());
        spdlog::info("Modal: building reduced system (free DOFs = {})...", nfree);
        if (nfree == 0) {
            spdlog::warn("Modal: All DOFs are constrained. Nothing to solve.");
            return analysis::Outcome::failure(
                "Modal: all DOFs constrained; no frequency results were produced.");
        }

        std::vector<AssemblySystem::Triplet> k_triplets;
        k_triplets.reserve(static_cast<size_t>(K.nonZeros()));
        // Build free-free K and M by index maps (row-major iteration).
        std::vector<int> old_to_free(static_cast<size_t>(ndof), -1);
        for (int fi = 0; fi < nfree; ++fi) {
            old_to_free[static_cast<size_t>(free_to_old[static_cast<size_t>(fi)])] = fi;
        }
        for (int i = 0; i < K.outerSize(); ++i) {
            const int fi = old_to_free[static_cast<size_t>(i)];
            if (fi < 0) continue;
            for (AssemblySystem::SparseMatrix::InnerIterator it(K, i); it; ++it) {
                const int fj = old_to_free[static_cast<size_t>(it.col())];
                if (fj >= 0) {
                    k_triplets.emplace_back(fi, fj, it.value());
                }
            }
        }
        AssemblySystem::SparseMatrix K_ff(nfree, nfree);
        K_ff.setFromTriplets(k_triplets.begin(), k_triplets.end());
        K_ff.makeCompressed();

        std::vector<AssemblySystem::Triplet> m_triplets;
        m_triplets.reserve(static_cast<size_t>(nfree));
        for (int fi = 0; fi < nfree; ++fi) {
            const int gi = free_to_old[static_cast<size_t>(fi)];
            const double m = M_full.coeff(gi, gi);
            if (m > 0.0) {
                m_triplets.emplace_back(fi, fi, m);
            }
        }
        AssemblySystem::SparseMatrix M_ff(nfree, nfree);
        M_ff.setFromTriplets(m_triplets.begin(), m_triplets.end());

        solved = generalized_subspace_eigen(K_ff, M_ff, num_modes, eigenvalues);
    }

    if (!solved) {
        spdlog::error("Modal: eigen extraction failed; result export aborted.");
        return analysis::Outcome::failure("Modal: eigen extraction failed.");
    }

    // 10) Frequency CSV (matches extern/extractODB/extract_frequency_csv.py:
    //     mode,eigenvalue,frequency_rad,frequency_hz, %.17g numbers).
    if (!data_context.cli_output_csv_prefix.empty()) {
        const std::string path = data_context.cli_output_csv_prefix + "_frequency.csv";
        if (!write_frequency_csv(path, eigenvalues)) {
            return analysis::Outcome::failure(
                "Modal: failed to write frequency CSV '" + path + "'.");
        }
    }

    // Log the extracted frequencies for quick comparison.
    for (int i = 0; i < eigenvalues.size(); ++i) {
        const double omega = std::sqrt(std::max(eigenvalues[i], 0.0));
        spdlog::info("Modal: mode {} eigenvalue={:.6e} f={:.6e} Hz", i + 1,
                     eigenvalues[i], omega / (2.0 * M_PI));
    }

    spdlog::info("Modal solver completed.");
    return analysis::Outcome::success();
}
