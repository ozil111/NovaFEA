// system/prepare/SpcConstraints.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <vector>

#include <Eigen/Dense>
#include <entt/entt.hpp>

/**
 * @brief Single-point constraints of one analysis, shared by all implicit paths
 * @details Model semantics (P1/P4): the SPC collection is data derived from the
 *          model (node sets, DOF mask, prescribed value, amplitude curve) and is
 *          the same for linear static, nonlinear static and modal extraction.
 *          This type is the one collector; the runners decide how the values are
 *          applied:
 *            - linear static: uses `value` directly (load applied at end time);
 *            - nonlinear static: evaluates `value` at t_new (RAMP by t/endtime, or
 *              the amplitude curve) through prescribed_displacements();
 *            - modal: uses only `is_constrained` (homogeneous constraints).
 *          Keeping these application rules with each runner is intentional: the
 *          collectors were identical, the time semantics were not.
 */
namespace prepare {

struct SpcInfo {
    std::vector<char> is_constrained;  // 0/1 flags, size = ndof
    std::vector<double> value;         // declared prescribed value per dof
    std::vector<entt::entity> curve;   // per-dof amplitude curve (null = linear ramp)

    // Free-dof mapping: constrained dof -> -1, otherwise compacted index.
    std::vector<int> old_to_free;
    std::vector<int> free_to_old;
    int nfree = 0;

    /// Collect the SPCs of the model (requires the DofMap in ctx()).
    static SpcInfo build(entt::registry& registry, int ndof);

    /**
     * @brief Prescribed displacement vector at t_new
     * @details Value scaled by the per-dof amplitude curve, otherwise by
     *          lambda = t_new/endtime (Abaqus default RAMP). Linear static uses
     *          `value` directly instead, because its load is applied at the end
     *          time without increment scaling.
     */
    Eigen::VectorXd prescribed_displacements(entt::registry& registry,
                                             double t_new, double lambda) const;
};

}  // namespace prepare
