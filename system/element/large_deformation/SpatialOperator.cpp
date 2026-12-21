// system/element/large_deformation/SpatialOperator.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */

#include "element/large_deformation/SpatialOperator.h"

namespace element::large_deformation {

Vec3 internal_force(const Mat3& sigma, const Vec3& deviatoric_gradient,
                    const Vec3& volumetric_gradient, double w) {
    const double pressure = (sigma(0, 0) + sigma(1, 1) + sigma(2, 2)) / 3.0;
    const Mat3 deviatoric = sigma - pressure * Mat3::Identity();
    return w * (deviatoric * deviatoric_gradient
                + pressure * volumetric_gradient);
}

Eigen::Matrix<double, 6, 3> bbar_columns(const Vec3& g, const Vec3& v) {
    Eigen::Matrix<double, 6, 3> b = Eigen::Matrix<double, 6, 3>::Zero();
    for (int a = 0; a < 3; ++a) {
        const double iso = (v(a) - g(a)) / 3.0;
        b(0, a) = iso;
        b(1, a) = iso;
        b(2, a) = iso;
        b(a, a) += g(a);
    }
    b(3, 0) = g(1);
    b(3, 1) = g(0);
    b(4, 1) = g(2);
    b(4, 2) = g(1);
    b(5, 0) = g(2);
    b(5, 2) = g(0);
    return b;
}

Mat3 material_tangent_block(const Vec3& g_a, const Vec3& v_a,
                            const Vec3& g_b, const Vec3& v_b,
                            const Mat6& d, double w) {
    const Eigen::Matrix<double, 6, 3> ba = bbar_columns(g_a, v_a);
    const Eigen::Matrix<double, 6, 3> bb = bbar_columns(g_b, v_b);
    return w * (ba.transpose() * (d * bb));
}

}  // namespace element::large_deformation
