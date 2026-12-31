// system/solve/LdltPivotDiagnostics.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#include "solve/LdltPivotDiagnostics.h"

#include <limits>

namespace solve {

bool PivotReport::has_singular() const {
    for (const auto& finding : findings) {
        if (finding.severity == PivotSeverity::Singular) {
            return true;
        }
    }
    return false;
}

bool PivotReport::has_ill_conditioned() const {
    for (const auto& finding : findings) {
        if (finding.severity == PivotSeverity::IllConditioned) {
            return true;
        }
    }
    return false;
}

PivotReport check_ldlt_pivots(
    int n,
    const double* pivot_diagonal,
    const int* permutation,
    const double* original_diagonal,
    const int* equation_to_global_dof,
    double ill_conditioned_ratio,
    double singular_ratio) {
    PivotReport report;
    if (n <= 0 || pivot_diagonal == nullptr || original_diagonal == nullptr) {
        return report;
    }
    report.available = true;
    report.n_equations = n;
    bool have_max = false;
    for (int k = 0; k < n; ++k) {
        const int equation = permutation != nullptr ? permutation[k] : k;
        if (equation < 0 || equation >= n) {
            continue;  // malformed permutation: leave this entry unchecked
        }
        const double pivot = pivot_diagonal[k];
        const double diag = original_diagonal[equation];
        PivotFinding finding;
        finding.equation = equation;
        finding.global_dof =
            equation_to_global_dof != nullptr ? equation_to_global_dof[equation] : -1;
        finding.original_diag = diag;
        finding.pivot = pivot;

        bool flagged = false;
        if (!std::isfinite(diag)) {
            finding.anomaly = PivotAnomaly::NonFiniteOriginalDiagonal;
            finding.ratio = std::numeric_limits<double>::quiet_NaN();
            finding.severity = PivotSeverity::Singular;
            flagged = true;
        } else if (!std::isfinite(pivot)) {
            finding.anomaly = PivotAnomaly::NonFinitePivot;
            finding.ratio = std::numeric_limits<double>::quiet_NaN();
            finding.severity = PivotSeverity::Singular;
            flagged = true;
        } else if (pivot == 0.0) {
            finding.anomaly = PivotAnomaly::ZeroPivot;
            finding.ratio = diag == 0.0 ? std::numeric_limits<double>::quiet_NaN()
                                        : std::numeric_limits<double>::infinity();
            finding.severity = PivotSeverity::Singular;
            flagged = true;
        } else {
            const double ratio = std::abs(diag) / std::abs(pivot);
            finding.ratio = ratio;
            if (!have_max || ratio > report.max_ratio) {
                report.max_ratio = ratio;
                report.max_ratio_equation = equation;
                have_max = true;
            }
            if (ratio >= singular_ratio) {
                finding.anomaly = PivotAnomaly::Ratio;
                finding.severity = PivotSeverity::Singular;
                flagged = true;
            } else if (ratio >= ill_conditioned_ratio) {
                finding.anomaly = PivotAnomaly::Ratio;
                finding.severity = PivotSeverity::IllConditioned;
                flagged = true;
            }
        }
        if (flagged) {
            report.findings.push_back(finding);
        }
    }
    return report;
}

}  // namespace solve
