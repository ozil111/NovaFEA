// system/element/tet4/Tet4Geometry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "element/ElementGeometryCheck.h"

/**
 * @brief C3D4 4 节点线性四面体几何声明
 * @details 线性四面体 Jacobian 为常量，采样点只需重心一次有向体积检查。
 *          参数坐标 (xi,eta,zeta)=(L2,L3,L4)。
 */
namespace element::tet4 {

void shape_derivatives(double xi, double eta, double zeta,
                       double* dNdxi, double* dNdeta, double* dNdzeta);

const geometry_check::GeometrySpec& geometry_spec();

}  // namespace element::tet4
