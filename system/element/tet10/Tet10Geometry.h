// system/element/tet10/Tet10Geometry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "element/ElementGeometryCheck.h"

/**
 * @brief C3D10 10 节点二次四面体几何声明
 * @details 体积坐标 (L1..L4) 与参数坐标 (xi,eta,zeta)=(L2,L3,L4)，
 *          4 点高斯表、边中点映射、形函数导数与检查采样点以此为唯一来源。
 */
namespace element::tet10 {

constexpr double kGaussA = 0.13819660112501050798;  // (5-sqrt(5))/20
constexpr double kGaussB = 0.58541019662496845446;  // (5+sqrt(5))/20
constexpr double kGaussWeight = 1.0 / 24.0;

// (L1,L2,L3,L4)：第 k 个积分点 = 第 k 个体积坐标取 b。
inline constexpr double kGaussL[4][4] = {
    {kGaussB, kGaussA, kGaussA, kGaussA},
    {kGaussA, kGaussB, kGaussA, kGaussA},
    {kGaussA, kGaussA, kGaussB, kGaussA},
    {kGaussA, kGaussA, kGaussA, kGaussB}};

// 边中点节点（局部 5..10，0 基 4..9）对应的 (L_p,L_q)。
inline constexpr int kMidEdge[6][2] = {
    {0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};

void shape_derivatives_L(const double (&L)[4], double (&dNdL)[10][4]);

/// Natural derivatives wrt (xi,eta,zeta)=(L2,L3,L4).
void shape_derivatives(double xi, double eta, double zeta,
                       double* dNdxi, double* dNdeta, double* dNdzeta);

const geometry_check::GeometrySpec& geometry_spec();

}  // namespace element::tet10
