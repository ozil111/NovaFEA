// system/element/large_deformation/SpatialTangent.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "element/GeometryStressSource.h"
#include "element/large_deformation/HughesWinget.h"

/**
 * @brief 终点构形的公共解析几何切线 (初始应力刚度) 算子
 * @details 记 p = tr(σ)/3、s = σ − p·I, 几何切线按偏应力贡献与压力贡献拆分:
 *
 *              K_AB^geo = w · [ G(g_A, g_B, s) + p · L_AB ]
 *
 *          其中
 *
 *              G(a,b,S) = ½[ (aᵀSb)·I − (aᵀb)·S − b·(Sa)ᵀ − (Sb)·aᵀ ]
 *
 *          L_AB = ∂²lnV/∂x_A∂x_B 是体积对数的二阶导数块:
 *            - C3D8R / C3D8 使用单元总体积的二阶导数 (单元提供);
 *            - 普通全积分单元 (C3D8I 外部自由度 / C3D10) 使用积分点局部体积,
 *              此时 L_AB = −g_B·g_Aᵀ, 整块退化为 w·G(g_A, g_B, σ)。
 *
 *          职责划分 (P4): 单元负责提供梯度、权重、应力与 L_AB; 本模块只做纯
 *          数值计算。几何切线的应力来源仍由分析流程 (Newton) 决定, 本模块只
 *          提供统一的选择规则。
 */
namespace element::large_deformation {

/**
 * @brief 几何应力块 G(a,b,S)
 * @param a, b 节点 A、B 的空间梯度
 * @param s    对称应力张量
 */
Mat3 geometric_stress_block(const Vec3& a, const Vec3& b, const Mat3& s);

/**
 * @brief 偏应力几何贡献 w·G(a,b,s)
 * @param a, b              节点 A、B 的偏应变梯度 g_A、g_B
 * @param deviatoric_stress 偏应力 s = σ − p·I
 * @param w                 积分权重
 */
Mat3 geometric_tangent_block(const Vec3& a, const Vec3& b,
                             const Mat3& deviatoric_stress, double w);

/**
 * @brief 压力几何贡献 (w·p)·L_AB
 * @param weighted_pressure     已含权重的压力 Σ w·p（或单点 w·p）
 * @param volume_log_hessian   体积对数二阶导数块 L_AB
 */
Mat3 pressure_tangent_block(double weighted_pressure,
                            const Mat3& volume_log_hessian);

/**
 * @brief 全积分单元的局部体积对数二阶导数块 L_AB = −g_B·g_Aᵀ
 */
Mat3 local_volume_log_hessian(const Vec3& a, const Vec3& b);

/**
 * @brief 几何切线应力来源的统一选择规则
 * @param source                    分析流程请求的应力来源
 * @param trial_stress              含弹性增量的完整试算应力
 * @param rotated_committed_stress  旋转后的收敛应力 dR σ_n dRᵀ
 * @return 几何切线使用的应力; 内力与材料切线始终使用完整试算应力
 */
const Mat3& select_geometry_stress(GeometryStressSource source,
                                   const Mat3& trial_stress,
                                   const Mat3& rotated_committed_stress);

}  // namespace element::large_deformation
