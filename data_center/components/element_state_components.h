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

    /**
     * C3D8 (full integration) 大变形逐积分点历史状态：8 个高斯点各自
     * 独立的 Cauchy 应力与空间对数应变历史（LG00-LG12 设计 gap#1）。
     *   - stress[ip][c] / le_strain[ip][c]: Voigt 11,22,33,12,23,13，
     *     LE 剪分量为工程剪；IP 编号顺序与 Abaqus 六面体一致
     *     (ζ 外层、η 中层、ξ 内层)，与小应变 C3D8 核共用同一张高斯表。
     *   - evol: 当前构形体积 Σ detJ_end·w（输出用）。
     * trial 组件语义同 C3D8LGTrialState：装配阶段写 trial，增量收敛后
     * 由 runner 提交到 C3D8FullLGState。
     */
    struct C3D8FullLGState {
        double stress[8][6] = {};      // Cauchy stress per IP (spatial)
        double le_strain[8][6] = {};   // spatial log strain per IP (output only)
        double evol = 0.0;             // current volume (output only)
        bool initialized = false;
    };

    struct C3D8FullLGTrialState {
        C3D8FullLGState state;
        bool valid = false;
    };

} // namespace Component
