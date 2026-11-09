// TiePairData.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <array>
#include <vector>
#include <entt/entt.hpp>

/**
 * @brief Materialized runtime tie data (derived data, stored in registry.ctx())
 * @details Built once by ContactPreprocessor from the ContactTie definition
 *          entities. All geometry is frozen in the reference configuration:
 *          projection, face-node weights and the initial slave/master offset
 *          never change during the solve, so the tie constraint is smooth
 *          for Newton's method. No solver state is stored here.
 */
struct TiePairData {
    /**
     * @brief One tied slave node on its frozen master face
     * @details position-adjusted penalty constraint (Abaqus *TIE semantics):
     *   g(u) = (x_s + u_s) - sum_i w_i (x_m,i + u_m,i) - initial_offset = 0.
     *   penalty = stiffness_scale * E_ref * h_char with E_ref the slave-side
     *   material Young's modulus and h_char the master parent element
     *   characteristic length (parallelepiped volume^(1/3); exact for
     *   rectangular hex8: |det(x2-x1, x4-x1, x5-x1)|^(1/3), tet4:
     *   (|det(x2-x1, x3-x1, x4-x1)|/6)^(1/3)).
     */
    struct Pair {
        entt::entity slave_node = entt::null;
        std::array<entt::entity, 4> master_nodes{};
        std::array<double, 4> weights{};
        std::array<double, 3> initial_offset{};
        double penalty = 0.0;
    };

    int ctid = 0;                     ///< source ContactID (diagnostics)
    double position_tolerance = 0.0;  ///< resolved (effective) tolerance
    std::vector<Pair> pairs;
    std::vector<entt::entity> untied_nodes;  ///< candidates beyond tolerance
};

/** Collection of all materialized tie definitions (registry.ctx() storage). */
struct TiePairCollection {
    std::vector<TiePairData> ties;
};
