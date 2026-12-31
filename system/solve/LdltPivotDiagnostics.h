// system/solve/LdltPivotDiagnostics.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <cmath>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

// LDLT pivot decay diagnostic shared by the SPC-reduced linear static path
// and the tie-elimination solve.
//
// For the matrix K actually handed to the solver and the permutation P used
// by this decomposition, PKP^T = L D L^T.  Each equation is checked by
//
//     R_i = |(PKP^T)_ii| / |D_ii|
//
// where (PKP^T)_ii is the original diagonal of the same degree of freedom
// (a symmetric permutation leaves the diagonal in place, so it is read from
// K at the original equation index).  R_i is a pivot-decay indicator, not a
// condition number: it depends on the elimination order and cannot be used to
// decide where to add a constraint.
//
// A failed factorization must not be read (partial factors are meaningless);
// zero and non-finite pivots are reported separately, never divided by.
namespace solve {

// Ratios are reported in three bands: below ill_conditioned nothing is
// flagged, [ill_conditioned, singular) is an ill-conditioning warning and
// >= singular is a numerical singularity warning.  Thresholds are calibrated
// by tests/solve/ldlt_pivot_diagnostics_test.cpp.
inline constexpr double kPivotIllConditionedRatio = 1.0e10;
inline constexpr double kPivotSingularRatio = 1.0e12;

enum class PivotSeverity { IllConditioned, Singular };

enum class PivotAnomaly {
    Ratio,                     // finite nonzero pivot, ratio threshold exceeded
    ZeroPivot,                 // D_ii == 0 (no division performed)
    NonFinitePivot,            // D_ii is NaN/Inf
    NonFiniteOriginalDiagonal  // original diagonal is NaN/Inf
};

struct PivotFinding {
    int equation = -1;          // original (unpermuted) equation index
    int global_dof = -1;        // global dof, -1 when no mapping was supplied
    double original_diag = 0.0; // (PKP^T)_ii = K_ii
    double pivot = 0.0;         // D_ii after elimination
    double ratio = 0.0;         // |diag| / |D|, +inf for a zero pivot, NaN for non-finite
    PivotSeverity severity = PivotSeverity::Singular;
    PivotAnomaly anomaly = PivotAnomaly::Ratio;
};

struct PivotReport {
    bool available = false;  // false when factorization failed or input invalid
    int n_equations = 0;
    double max_ratio = 0.0;  // largest finite ratio seen (calibration evidence)
    int max_ratio_equation = -1;
    std::vector<PivotFinding> findings;  // only equations above a threshold

    bool has_singular() const;
    bool has_ill_conditioned() const;
};

/**
 * @brief Check the LDLT pivots of one successful decomposition
 * @param n                    number of equations
 * @param pivot_diagonal       D_ii in the decomposition (permuted) order
 * @param permutation          permutation[k] = original equation index of the
 *                             k-th permuted equation; nullptr = identity
 * @param original_diagonal    diagonal of K in the original equation order
 * @param equation_to_global_dof  optional mapping equation -> global dof
 * @return findings sorted by elimination (permuted) order; available=false
 *         when the input is invalid.  The caller must only pass factors of a
 *         successful factorization.
 */
PivotReport check_ldlt_pivots(
    int n,
    const double* pivot_diagonal,
    const int* permutation,
    const double* original_diagonal,
    const int* equation_to_global_dof = nullptr,
    double ill_conditioned_ratio = kPivotIllConditionedRatio,
    double singular_ratio = kPivotSingularRatio);

/**
 * @brief Convenience wrapper over an Eigen SimplicialLDLT factorization
 * @details Reads no factor when ldlt.info() != Eigen::Success.  The equation
 *          mapping must match the equation numbering passed to the
 *          factorization (the reduced SPC system or the retained tie system).
 */
template <typename Factorization, typename MatrixType>
PivotReport check_ldlt_pivots(
    const Factorization& ldlt,
    const MatrixType& matrix,
    const int* equation_to_global_dof = nullptr,
    double ill_conditioned_ratio = kPivotIllConditionedRatio,
    double singular_ratio = kPivotSingularRatio) {
    if (ldlt.info() != Eigen::Success) {
        return PivotReport{};
    }
    const int n = static_cast<int>(matrix.rows());
    if (n <= 0 || matrix.cols() != n) {
        return PivotReport{};
    }
    const Eigen::VectorXd pivot_diagonal = ldlt.vectorD();
    if (pivot_diagonal.size() != n) {
        return PivotReport{};
    }
    std::vector<double> original_diagonal(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        original_diagonal[static_cast<size_t>(i)] = matrix.coeff(i, i);
    }
    // Eigen's permutationP() maps the original equation index to its permuted
    // position; the diagnostic needs the reverse (permuted position -> original
    // equation), which is permutationPinv().
    std::vector<int> permutation(static_cast<size_t>(n));
    const auto& p = ldlt.permutationPinv();
    if (p.size() == n) {
        for (int k = 0; k < n; ++k) {
            permutation[static_cast<size_t>(k)] =
                static_cast<int>(p.indices()[k]);
        }
    } else {
        for (int k = 0; k < n; ++k) {
            permutation[static_cast<size_t>(k)] = k;
        }
    }
    return check_ldlt_pivots(n, pivot_diagonal.data(), permutation.data(),
                             original_diagonal.data(), equation_to_global_dof,
                             ill_conditioned_ratio, singular_ratio);
}

}  // namespace solve
