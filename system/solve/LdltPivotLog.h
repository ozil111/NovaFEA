// system/solve/LdltPivotLog.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <vector>

#include <entt/entt.hpp>

#include "solve/LdltPivotDiagnostics.h"

// Reporting side of the LDLT pivot diagnostic: maps global dofs back to user
// node labels through the DofMap and logs one warning per flagged equation.
// Kept separate from LdltPivotDiagnostics so the numerical core and the tie
// elimination header stay free of registry dependencies.
namespace solve {

struct DofLabel {
    int node = -1;       // user node id (Component::NodeUid)
    int component = -1;  // 0..dofs_per_node-1
};

/// global dof -> (user node id, component). Empty entries when no DofMap.
std::vector<DofLabel> build_global_dof_labels(entt::registry& registry, int ndof);

/// Logs the findings of one pivot check (no-op when the report is empty or
/// unavailable). The debug line also reports the largest finite ratio.
void log_pivot_report(entt::registry& registry, const PivotReport& report,
                      const char* context);

}  // namespace solve
