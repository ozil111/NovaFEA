// system/element/hex8/Hex8Geometry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "element/ElementGeometryCheck.h"

/**
 * @brief 8 节点三线性六面体几何声明 (C3D8 / C3D8R / C3D8I 共用)
 * @details 节点参数坐标、2x2x2 高斯点、形函数导数与几何检查采样点均以本
 *          声明为唯一来源, 各六面体内核与统一几何检查共同消费。
 */
namespace element::hex8 {

constexpr double kGauss = 0.57735026918962576451;  // 1/sqrt(3)

inline constexpr double kXiNode[8] = {-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0};
inline constexpr double kEtaNode[8] = {-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0};
inline constexpr double kZetaNode[8] = {-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0};

// 2x2x2 高斯点，顺序与 Abaqus 六面体积分点编号一致 (zeta 外层/eta 中层/xi 内层)。
inline constexpr double kGpXi[8] = {-kGauss, kGauss, -kGauss, kGauss,
                                    -kGauss, kGauss, -kGauss, kGauss};
inline constexpr double kGpEta[8] = {-kGauss, -kGauss, kGauss, kGauss,
                                     -kGauss, -kGauss, kGauss, kGauss};
inline constexpr double kGpZeta[8] = {-kGauss, -kGauss, -kGauss, -kGauss,
                                      kGauss, kGauss, kGauss, kGauss};

void shape_derivatives(double xi, double eta, double zeta,
                       double* dNdxi, double* dNdeta, double* dNdzeta);

const geometry_check::GeometrySpec& geometry_spec();

}  // namespace element::hex8
