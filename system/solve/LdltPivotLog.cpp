// system/solve/LdltPivotLog.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#include "solve/LdltPivotLog.h"

#include <cmath>
#include <string>

#include <spdlog/spdlog.h>

#include "DofMap.h"
#include "components/mesh_components.h"

namespace solve {

std::vector<DofLabel> build_global_dof_labels(entt::registry& registry, int ndof) {
    std::vector<DofLabel> labels(static_cast<size_t>(ndof > 0 ? ndof : 0));
    if (ndof <= 0 || !registry.ctx().contains<DofMap>()) {
        return labels;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    if (dof_map.num_total_dofs != ndof) {
        return labels;
    }
    for (auto node : registry.view<Component::Position>()) {
        if (!dof_map.has_node(node)) {
            continue;
        }
        int node_id = -1;
        if (const auto* uid = registry.try_get<Component::NodeUid>(node)) {
            node_id = uid->value;
        } else if (const auto* legacy = registry.try_get<Component::OriginalID>(node)) {
            node_id = legacy->value;
        }
        for (int component = 0; component < dof_map.dofs_per_node; ++component) {
            const int dof = dof_map.get_dof_index(node, component);
            if (dof >= 0 && dof < ndof) {
                labels[static_cast<size_t>(dof)].node = node_id;
                labels[static_cast<size_t>(dof)].component = component;
            }
        }
    }
    return labels;
}

void log_pivot_report(entt::registry& registry, const PivotReport& report,
                      const char* context) {
    if (!report.available) {
        return;
    }
    if (report.max_ratio_equation >= 0) {
        spdlog::debug("{}: LDLT pivot check over {} equation(s): max ratio {:.6e} "
                      "(equation {})",
                      context, report.n_equations, report.max_ratio,
                      report.max_ratio_equation);
    }
    if (report.findings.empty()) {
        return;
    }
    std::vector<DofLabel> labels;
    if (registry.ctx().contains<DofMap>()) {
        labels = build_global_dof_labels(
            registry, registry.ctx().get<DofMap>().num_total_dofs);
    }

    int singular_count = 0;
    int ill_conditioned_count = 0;
    for (const PivotFinding& finding : report.findings) {
        DofLabel label;
        if (finding.global_dof >= 0 &&
            finding.global_dof < static_cast<int>(labels.size())) {
            label = labels[static_cast<size_t>(finding.global_dof)];
        }
        std::string location;
        if (label.node >= 0) {
            location = "node " + std::to_string(label.node) + " dof U" +
                       std::to_string(label.component + 1);
        } else if (finding.global_dof >= 0) {
            location = "global dof " + std::to_string(finding.global_dof);
        } else {
            location = "equation " + std::to_string(finding.equation);
        }

        if (finding.severity == PivotSeverity::Singular) {
            ++singular_count;
        } else {
            ++ill_conditioned_count;
        }
        const char* kind = finding.severity == PivotSeverity::Singular
                               ? "numerical singularity warning"
                               : "ill-conditioning warning";
        switch (finding.anomaly) {
            case PivotAnomaly::Ratio:
                spdlog::warn("{}: {}: {} pivot ratio {:.6e} "
                             "(|diag|={:.6e}, |D|={:.6e}); displacement may be "
                             "non-unique",
                             context, kind, location, finding.ratio,
                             std::abs(finding.original_diag),
                             std::abs(finding.pivot));
                break;
            case PivotAnomaly::ZeroPivot:
                spdlog::warn("{}: {}: {} has a zero LDLT pivot "
                             "(|diag|={:.6e}); displacement may be non-unique",
                             context, kind, location,
                             std::abs(finding.original_diag));
                break;
            case PivotAnomaly::NonFinitePivot:
                spdlog::warn("{}: {}: {} has a non-finite LDLT pivot "
                             "(|diag|={:.6e}); displacement may be non-unique",
                             context, kind, location,
                             std::abs(finding.original_diag));
                break;
            case PivotAnomaly::NonFiniteOriginalDiagonal:
                spdlog::warn("{}: {}: {} has a non-finite original diagonal; "
                             "displacement may be non-unique",
                             context, kind, location);
                break;
        }
    }
    if (report.findings.size() > 1) {
        spdlog::warn("{}: LDLT pivot check flagged {} numerically singular "
                     "and {} ill-conditioned equation(s)",
                     context, singular_count, ill_conditioned_count);
    }
}

}  // namespace solve
