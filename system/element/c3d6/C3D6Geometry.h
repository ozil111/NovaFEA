// system/element/c3d6/C3D6Geometry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "element/ElementGeometryCheck.h"

/**
 * @brief C3D6 6 节点楔形 (penta) 几何声明
 * @details 参数坐标 (r,s,t) = (xi,eta,zeta)，三角形重心与轴向 2 点高斯，
 *          形函数导数与检查采样点以此为唯一来源。
 */
namespace element::wedge6 {

constexpr double kGauss = 0.57735026918962576451;  // 1/sqrt(3)
constexpr double kCentroid = 1.0 / 3.0;
constexpr double kWeight = 0.5;

void shape_functions_and_derivatives(
    double r, double s, double t,
    double (&N)[6],
    double (&dNdr)[6], double (&dNds)[6], double (&dNdt)[6]);

const geometry_check::GeometrySpec& geometry_spec();

}  // namespace element::wedge6
