// system/element/c3d8/C3D8Hyperelastic.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"
#include "components/material_components.h"
#include "element/ElementFailure.h"

// -------------------------------------------------------------------
// C3D8 full-integration hyperelastic element kernel (TL, 8 Gauss points).
// Planned public interface for C3D8 + ReducedPolynomial / Hyperfoam support
// (Obsidian novafea2026122901_c3d8单元对超弹材料支持.md).
//
// Candidate kinematics per integration point:
//   F_i = d x / d X at Gauss point i,  J_i = det F_i
//   J_bar = V / V0,  F_bar_i = (J_bar / J_i)^(1/3) F_i
// Material response and spatial tangent come from the shared material
// kernels; internal force and tangent are assembled through the shared
// spatial operators. Trial state carries per-IP Cauchy stress, LE and EVOL
// in the existing C3D8FullLGState payload.
//
// First registered tests: tests/element/c3d8_hyperelastic_test.cpp.
// Wired into prepare/assembly through NonlinearKernel::C3D8FullHyperelastic and
// C3D8FullHyperfoam; trial state uses the existing C3D8FullLGState payload.
// -------------------------------------------------------------------

namespace c3d8_hyper {

struct C3D8HyperElementResult {
    element::ElementFailure evaluation_failure;  // 单元求值失败（几何/运动学/材料等）
    bool eval_ok = false;  // false -> 调用方按 evaluation_failure 处置
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    double ke[24 * 24] = {};     // row-major 切线刚度 K_t
    double f_int[24] = {};       // 内力（正号，node-major）
    Component::C3D8FullLGState trial;  // 8 IP 收敛候选状态（stress/LE/EVOL）
};

/**
 * @brief C3D8 全积分 Reduced Polynomial 超弹大变形单元内核
 * @param coords0 初始坐标，node-major（A*3+i），24 个 double
 * @param u_trial 增量终点试位移（总位移），node-major
 * @param params  Reduced Polynomial 材料参数（C_i0/D_i）
 * @param need_tangent 是否计算切线
 */
C3D8HyperElementResult compute_c3d8_hyperelastic_element(
    const double* coords0,
    const double* u_trial,
    const Component::ReducedPolynomialParams& params,
    bool need_tangent);

/**
 * @brief C3D8 全积分 Hyperfoam 超弹大变形单元内核
 * @param coords0 初始坐标，node-major（A*3+i），24 个 double
 * @param u_trial 增量终点试位移（总位移），node-major
 * @param params  Hyperfoam 材料参数（mu/alpha/nu 有序项）
 * @param need_tangent 是否计算切线
 */
C3D8HyperElementResult compute_c3d8_hyperfoam_element(
    const double* coords0,
    const double* u_trial,
    const Component::HyperfoamParams& params,
    bool need_tangent);

}  // namespace c3d8_hyper
