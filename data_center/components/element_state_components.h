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
 *   Transactional ownership (docs/state.md): these structs are payloads only.
 *   The accepted copy is owned by state::AcceptedState; a candidate is written
 *   into state::AcceptedState::trial() by assembly and becomes accepted only at
 *   the single commit boundary (matching the UEL NEED_STATE_UPDATE contract).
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

    /**
     * C3D8 (full integration) 大变形逐积分点历史状态：8 个高斯点各自
     * 独立的 Cauchy 应力与空间对数应变历史（LG00-LG12 设计 gap#1）。
     *   - stress[ip][c] / le_strain[ip][c]: Voigt 11,22,33,12,23,13，
     *     LE 剪分量为工程剪；IP 编号顺序与 Abaqus 六面体一致
     *     (ζ 外层、η 中层、ξ 内层)，与小应变 C3D8 核共用同一张高斯表。
     *   - evol: 当前构形体积 Σ detJ_end·w（输出用）。
     * 与 C3D8LGState 一样只是载荷载体，试算/接受由状态层管理。
     */
    struct C3D8FullLGState {
        double stress[8][6] = {};      // Cauchy stress per IP (spatial)
        double le_strain[8][6] = {};   // spatial log strain per IP (output only)
        double evol = 0.0;             // current volume (output only)
        bool initialized = false;
    };

    /**
     * C3D8I 大变形逐积分点历史状态：除 8 个高斯点的 Cauchy 应力外，还必须
     * 保存累计的**总变形梯度**（含不相容模式）。
     *   - stress[ip][c] / le_strain[ip][c]: Voigt 11,22,33,12,23,13，
     *     LE 剪分量为工程剪；IP 编号顺序与 Abaqus 六面体一致。
     *   - fbar[ip][9]: 累计总变形梯度 F̄ = Π_k ΔF̄^(k)（row-major），
     *     ΔF̄ = ΔF + ΔF̃ 含不相容模式贡献。Abaqus 理论要求 LE 由该 F̄ 得到；
     *     只用节点位移构造的 F = I + ∇_X u 会保留本应被体积增强模式抵消的
     *     局部体积变化。它是继续计算所必需的历史量，不能由已接受位移重建
     *     （增量定义在各自构形上）。
     *   - evol: 当前构形体积 Σ detJ_end·w（输出用）。
     * 与其他状态结构一样只是载荷载体，试算/接受由状态层管理。
     */
    struct C3D8ILGState {
        double stress[8][6] = {};      // Cauchy stress per IP (spatial)
        double fbar[8][9] = {};        // accumulated total deformation gradient per IP
        double le_strain[8][6] = {};   // spatial log strain per IP (output only)
        double evol = 0.0;             // current volume (output only)
        bool initialized = false;
    };

    /**
     * C3D10 (二阶四面体) 大变形逐积分点历史状态：4 个高斯点各自的
     * Cauchy 应力与空间对数应变历史。
     *   - stress[ip][c] / le_strain[ip][c]: Voigt 11,22,33,12,23,13，
     *     LE 剪分量为工程剪；IP 编号与 Tet10StiffnessMatrix.cpp 的高斯表一致
     *     （第 k 个积分点 = 第 k 个体积坐标取 b）。
     *   - evol: 当前构形体积 Σ w·detJ_end（输出用）。
     * 与其他状态结构一样只是载荷载体，试算/接受由状态层管理。
     */
    struct C3D10LGState {
        double stress[4][6] = {};      // Cauchy stress per IP (spatial)
        double le_strain[4][6] = {};   // spatial log strain per IP (output only)
        double evol = 0.0;             // current volume (output only)
        bool initialized = false;
    };

    /**
     * C3D20 (二阶六面体) 大变形逐积分点历史状态：27 个高斯点 (3×3×3) 各自的
     * Cauchy 应力与空间对数应变历史。
     *   - stress[ip][c] / le_strain[ip][c]: Voigt 11,22,33,12,23,13，
     *     LE 剪分量为工程剪；IP 编号与 Hex20StiffnessMatrix.cpp 的高斯表一致
     *     （ζ 外层、η 中层、ξ 内层，ip = iz*9 + iy*3 + ix）。
     *   - evol: 当前构形体积 Σ w·detJ_end（输出用）。
     * 与其他状态结构一样只是载荷载体，试算/接受由状态层管理。
     */
    struct C3D20LGState {
        double stress[27][6] = {};     // Cauchy stress per IP (spatial)
        double le_strain[27][6] = {};  // spatial log strain per IP (output only)
        double evol = 0.0;             // current volume (output only)
        bool initialized = false;
    };

} // namespace Component
