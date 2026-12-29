// ReducedPolynomialKernel.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/material_components.h"

#include <Eigen/Dense>

// -------------------------------------------------------------------
// **减缩多项式超弹独立材料内核 (typeid 102)**
// 本构 (Abaqus *HYPERELASTIC, REDUCED POLYNOMIAL, N=1..3):
//   W = sum_i C_i0*(I1_bar-3)^i + sum_i (1/D_i)*(J-1)^(2i)
// 从 element/c3d8r/C3D8RHyper53.cpp 匿名命名空间原样搬移
// (uel_implicit_puso53_const.for 的 HYPER53_VOLUME_RESPONSE* 与
//  T036/T041 沙漏尺度状态公式), 数值语义逐位一致。
// 单元内核只负责运动学 (B-bar、体积算子、EAS 稳定化), 本构标量
// 响应全部经由本内核提供, 以便后续材料律与单元解耦扩展。
// -------------------------------------------------------------------

namespace mat102_rpoly {

// 标量化材料参数 (C_i0/D_i 展平, 对应 UEL props(3:11))
struct Scalars {
    double c10 = 0.0;   // C10（N>=1）
    double c20 = 0.0;   // C20（N>=2，否则 0）
    double c30 = 0.0;   // C30（N>=3，否则 0）
    double d1 = 0.0;    // D1（N>=1）
    double d2 = 0.0;    // D2（N>=2，否则 0）
    double d3 = 0.0;    // D3（N>=3，否则 0）
    double e_hg = 0.0;  // 沙漏尺度回退杨氏模量（UEL props(10)）；<=0 时由
                        // mu0=2*C10、K0=2/D1 推导
    double nu_hg = 0.3; // 沙漏尺度回退泊松比（UEL props(11)）
};

// 由数据层组件 (ReducedPolynomialParams) 构造标量化参数
Scalars make_scalars(const Component::ReducedPolynomialParams& params);

// Fortran HYPER53_VOLUME_RESPONSE_JM1（体积响应，直接消费 JM1 = J_vol-1）
// 输出: pressure = dp/dJ, dp_dj = d2p/dJ2, w_vol = 体积应变能密度
void volume_response_jm1(double jm1, const Scalars& m,
                         double& pressure, double& dp_dj, double& w_vol);

// Fortran HYPER53_VOLUME_RESPONSE（J_vol 形式薄包装）
void volume_response(double j_vol, const Scalars& m,
                     double& pressure, double& dp_dj, double& w_vol);

// 偏量响应导数: w1 = dW/dI1_bar, w11 = d2W/dI1_bar^2 (在 I1_bar - 3 = trb_c 处)
void distortional_moduli(double trb_c, const Scalars& m, double& w1, double& w11);

// T036/T041 状态公式: 由增量起点收敛状态推导沙漏尺度模量 (E, nu)。
// 输入为单元运动学标量: trb_prev = tr(B_bar_prev)、bbar_prev_ii 为
// B_bar_prev 的三个对角分量、jv_prev = V_prev/V0。
// 成功时覆写 e_state/nu_state 并返回 true; mu_h/k_h 无效时返回 false
// (调用方保持原值并走 fallback_hourglass_moduli)。
bool hourglass_state_moduli(double trb_prev, const double bbar_prev_ii[3],
                            double jv_prev, const Scalars& m,
                            double& e_state, double& nu_state);

// 沙漏尺度回退模量: e_hg > 0 时直接采用 e_hg/nu_hg;
// 否则由 mu0 = 2*C10、K0 = 2/D1 推导。
void fallback_hourglass_moduli(const Scalars& m, double& e_state, double& nu_state);

// 空间材料状态：由参考均值变形梯度 F_bar、j_bar = det(F_bar)、几何体积比
// J_V = j_vol 与位移形式体积增量 jv_m1 = (V-V0)/V0 (保留小变形压力精度)
// 求 Cauchy/Kirchhoff 应力。偏量项沿用 j_bar^(-2/3) F_bar F_bar^T 的
// 体积归一化口径（与历史 UEL 内核逐位一致）。
struct SpatialState {
    double J = 0.0;                 // J_V（几何体积比）
    double pressure = 0.0;          // p = dU/dJ
    double dp_dj = 0.0;             // dp/dJ
    double w1 = 0.0;                // dW_iso/dI1_bar
    double w11 = 0.0;               // d2W_iso/dI1_bar^2
    double trb_c = 0.0;             // tr(bbar)
    Eigen::Matrix3d bbar = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d deviatoric_bbar = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d sigma = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d tau = Eigen::Matrix3d::Zero();
};

SpatialState spatial_state(const Eigen::Matrix3d& f_bar, double j_bar,
                           double j_vol, double jv_m1, const Scalars& m);

// 与公共几何切线配套的 Kirchhoff 应力 Jaumann 率空间材料矩阵 D
// (Voigt [11,22,33,12,23,13]，工程剪)。由空间材料状态的解析线性化得到。
Eigen::Matrix<double, 6, 6> spatial_tangent(const SpatialState& state);

}  // namespace mat102_rpoly
