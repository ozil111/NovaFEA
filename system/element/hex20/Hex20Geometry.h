// system/element/hex20/Hex20Geometry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "element/ElementGeometryCheck.h"

/**
 * @brief C3D20 20 节点二次六面体 (Serendipity) 几何声明
 * @details 节点参数坐标、3x3x3 高斯表、形函数导数与检查采样点以此为唯一来源。
 */
namespace element::hex20 {

inline constexpr double kNodeXi[20] = {
    -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0,
    -1.0, 1.0, 1.0, -1.0};
inline constexpr double kNodeEta[20] = {
    -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0,
    -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0,
    -1.0, -1.0, 1.0, 1.0};
inline constexpr double kNodeZeta[20] = {
    -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0,
    -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0,
    0.0, 0.0, 0.0, 0.0};

constexpr double kGaussP = 0.77459666924148337704;  // sqrt(3/5)
inline constexpr double kGaussPt[3] = {-kGaussP, 0.0, kGaussP};
inline constexpr double kGaussWt[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

void shape_derivatives(double xi, double eta, double zeta,
                       double* dNdxi, double* dNdeta, double* dNdzeta);

const geometry_check::GeometrySpec& geometry_spec();

}  // namespace element::hex20
