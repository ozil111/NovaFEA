// C3D8RHyper53.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"
#include "components/material_components.h"
#include "element/ElementFailure.h"
#include "material/mat102/ReducedPolynomialKernel.h"

// -------------------------------------------------------------------
// **C3D8R 超弹 (NLGEOM) 单元内核 — Puso (2000) §5.3 总位移超弹**
// 移植自 extern/vuel/src/uel_implicit_puso53*.for 的 MAT_MODEL=1 生产路径
// （uel_constants.for 生产开关组合：USE_TRUE_VOLUME_MEANFIELD +
//  USE_HYPER53_STATE_FORMULA(T036/T041) + USE_HYPER53_STAB_REPLAY_TOTAL +
//  USE_CURRENT_J_PUSH + USE_DIAGONAL_J0_INV；ASQBI / QUAD_HG_TERM /
//  MULTIPOINT_JACOBIAN / STAB_* 实验分支均为关闭状态，不移植）。
// 与 UEL 的语义映射：
//   UEL rhs    = -f_int
//   UEL amatrx = ke = K_meanfield(解析, 对称化) + K_hg(§5.1 回放内核)
//   UEL SVARS  = C3D8LGState（trial 由调用方在增量收敛后提交；
//                svars 49:60 恒零 → hg_force_q 保持零）
//   UEL pnewdt = eval_ok == false 时由调用方执行 cutback
// 本构：Abaqus 减缩多项式 N=1..3
//   W = sum_i C_i0*(I1_bar-3)^i + sum_i (1/D_i)*(J-1)^(2i)
// -------------------------------------------------------------------

namespace c3d8r_hyper53 {

// 材料参数结构由独立材料内核 mat102_rpoly 拥有（本构公式与参数标量化
// 见 material/mat102/ReducedPolynomialKernel.h）；单元内核只消费标量响应。
using Hyper53Params = mat102_rpoly::Scalars;

struct C3D8Hyper53ElementResult {
    element::ElementFailure evaluation_failure;  // 单元求值失败（几何/运动学/凝聚等）
    bool eval_ok = false;  // false -> 调用方按 evaluation_failure 处置（可缩步或终止）
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    double ke[24 * 24] = {};     // row-major 切线刚度 K_t
    double f_int[24] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    Component::C3D8LGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/**
 * @brief 计算 C3D8R 单元的超弹大变形 (NLGEOM) 内力、切线与 trial 状态
 * @details Reduced Polynomial 总拉格朗日均值场：几何量由 C3D8RGeometry
 *          提供，材料响应与空间材料矩阵由 mat102_rpoly 提供，内力与切线
 *          通过公共空间算子装配；保留 current_volume_delta 的小变形体积
 *          精度处理。
 * @param coords0  初始坐标，node-major（A*3+i），24 个 double
 * @param u_trial  增量终点试位移（总位移），node-major
 * @param u_n      增量起点总位移（收敛值），node-major
 * @param state_n  增量起点的收敛状态（对应 UEL SVARS）
 * @param mat      减缩多项式超弹参数（对应 UEL props(3:11)）
 * @param invert_method  EAS K_aa 求逆方式：0=全逆，1=对角逆（props(2)）
 * @param need_tangent   是否计算切线（Newton 残差阶段可为 false）
 * @return 结果结构体；eval_ok=false 时其余输出无意义
 */
C3D8Hyper53ElementResult compute_c3d8r_hyper53_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8LGState& state_n,
    const Hyper53Params& mat,
    int invert_method,
    bool need_tangent);

// Optional per-evaluation diagnostics. Never part of the accepted state.
struct HyperfoamHourglassDiagnostics {
    double bulk = 0.0;
    double shear = 0.0;
    double force[24] = {};
};

/**
 * @brief 计算 C3D8R 单元的 Hyperfoam 大变形 (NLGEOM) 内力、切线与 trial 状态
 * @details 总拉格朗日单点均值场（参考构形 B-bar 均值梯度），本构由
 *          hyperfoam_mat 按体积修正总变形梯度 F* 求值；均值场内力与切线由
 *          C3D8RGeometry 与公共空间算子 (internal_force / material_tangent /
 *          geometric_tangent / pressure_tangent) 装配；沙漏稳定化沿用
 *          Puso §5.1 递推内核，模量取上一接受构形 Hyperfoam 等效线弹值。
 */
C3D8Hyper53ElementResult compute_c3d8r_hyperfoam_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8LGState& state_n,
    const Component::HyperfoamParams& params,
    int invert_method,
    bool need_tangent,
    HyperfoamHourglassDiagnostics* diagnostics = nullptr);

}  // namespace c3d8r_hyper53
