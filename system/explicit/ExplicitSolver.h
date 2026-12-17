// ExplicitSolver.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <vector>

#include <entt/entt.hpp>

#include "state/StateManager.h"

struct DofMap;

/**
 * @class ExplicitSolver
 * @brief System for explicit time integration using central difference method
 * @details Implements central difference method for explicit dynamics:
 *   1. Compute acceleration: a = M^-1 * (f_ext - f_int + f_contact) from the
 *      nodal force components of the accepted configuration.
 *   2. Apply the prepared single-point constraints (homogeneous): the
 *      acceleration of a constrained dof is zero.
 *   3. Update velocity (half-step): v_{t+1/2} = v_{t-1/2} + a_t * dt
 *   4. Update displacement: u_{t+1} = u_t + v_{t+1/2} * dt
 *
 * The integrator advances the candidate state of the state layer
 * (state::AcceptedState::u / v / a); the nodal components are output mirrors
 * written by the driver after the commit (docs/state.md). Position is the
 * reference configuration and is never written here.
 */
class ExplicitSolver {
public:
    /**
     * @brief Advance the candidate state by one time step
     * @param registry EnTT registry (nodal mass and force components)
     * @param dof_map node-entity -> global dof mapping
     * @param is_constrained prepared SPC binding, one flag per global dof
     * @param trial candidate state; u / v / a are advanced in place
     * @param dt Time step size
     */
    static bool integrate(entt::registry& registry, const DofMap& dof_map,
                          const std::vector<char>& is_constrained,
                          state::AcceptedState& trial, double dt);

    /**
     * @brief Compute stable time step (optional, for future use)
     * @param registry EnTT registry
     * @return Estimated stable time step based on CFL condition
     */
    static double compute_stable_timestep(entt::registry& registry);
};
