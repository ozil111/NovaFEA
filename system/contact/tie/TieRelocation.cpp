// system/contact/tie/TieRelocation.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Reference-geometry initialization (Puso 2004, Eq. 26, alpha = 1): tied slave
// nodes are moved onto the mortar-weighted master position. Moved verbatim out
// of contact/TieMortar.cpp.

#include <algorithm>
#include <unordered_set>

#include "contact/TieMortar.h"

namespace tiemortar {

bool relocate_slave_nodes(const TieWeights& w,
                          std::vector<mortar::Vec3>& positions,
                          RelocationStats& stats) {
    // Validate first: on any caller error the positions stay unmodified.
    std::unordered_set<int> seen_slave;
    for (const TieWeightRow& row : w.rows) {
        if (row.masters.empty()) {
            return false;
        }
        if (row.slave < 0 ||
            static_cast<size_t>(row.slave) >= positions.size()) {
            return false;
        }
        if (!seen_slave.insert(row.slave).second) {
            return false;  // duplicate slave row
        }
        for (int m : row.masters) {
            if (m < 0 || static_cast<size_t>(m) >= positions.size()) {
                return false;
            }
        }
    }

    stats = RelocationStats{};
    for (const TieWeightRow& row : w.rows) {
        mortar::Vec3 target = mortar::Vec3::Zero();
        for (size_t i = 0; i < row.masters.size(); ++i) {
            target += row.weights[i] *
                     positions[static_cast<size_t>(row.masters[i])];
        }
        stats.max_move = std::max(
            stats.max_move, (target - positions[static_cast<size_t>(row.slave)]).norm());
        positions[static_cast<size_t>(row.slave)] = target;  // Eq. 26, alpha=1
        ++stats.relocated;
    }
    return true;
}

}  // namespace tiemortar
