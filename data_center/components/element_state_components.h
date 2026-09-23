// element_state_components.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <entt/entt.hpp>

/**
 * @namespace Component
 * @brief Element history state components for nonlinear (NLGEOM) elements
 * @details
 *   C3D8LGState mirrors the effective subset of the 60 SVARS used by the
 *   UEL C3D8 implicit large-deformation algorithm (uel_implicit.for, MAT_MODEL=0):
 *     svars(7:12)  -> stress[6]     Cauchy stress (spatial frame)
 *     svars(13:18) -> alpha_eas[6]  accumulated EAS variables
 *     svars(20)    -> stab_energy   accumulated stabilisation energy
 *     svars(25:48) -> x0[24]        initial coordinates (node-major A*3+i)
 *     svars(49:60) -> hg_force_q[12] measure-weighted history generalized
 *                                     hourglass force Q = detJ_center(X_start) * F_HG
 *                                     (mode-major (mode*3+dof))
 *   The trial component is a staging buffer written by every assembly pass;
 *   it is copied onto C3D8LGState only after a converged load increment
 *   (matching the UEL NEED_STATE_UPDATE contract).
 */
namespace Component {

    struct C3D8LGState {
        double stress[6] = {};       // Cauchy stress (spatial), Voigt 11,22,33,12,23,13
        double alpha_eas[6] = {};    // accumulated EAS variables
        double hg_force_q[12] = {};  // Q = detJ_start * F_HG, mode-major
        double x0[24] = {};          // initial coordinates, node-major (A*3+i)
        double stab_energy = 0.0;    // accumulated stabilisation energy
        double le_strain[6] = {};    // spatial log strain (output only)
        double evol = 0.0;           // current volume detJ_np1 * WG (output only)
        bool initialized = false;    // false until first increment records x0
    };

    struct C3D8LGTrialState {
        C3D8LGState state;
        bool valid = false;
    };

} // namespace Component
