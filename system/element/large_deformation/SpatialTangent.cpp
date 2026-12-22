// system/element/large_deformation/SpatialTangent.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */

#include "element/large_deformation/SpatialTangent.h"

namespace element::large_deformation {

Mat3 geometric_stress_block(const Vec3& a, const Vec3& b, const Mat3& s) {
    const Vec3 sa = s * a;
    const Vec3 sb = s * b;
    const double ab = a.dot(b);
    return 0.5 * (a.dot(sb) * Mat3::Identity() - ab * s
                  - b * sa.transpose() - sb * a.transpose());
}

Mat3 geometric_tangent_block(const Vec3& a, const Vec3& b,
                             const Mat3& deviatoric_stress, double w) {
    return w * geometric_stress_block(a, b, deviatoric_stress);
}

Mat3 pressure_tangent_block(double weighted_pressure,
                            const Mat3& volume_log_hessian) {
    return weighted_pressure * volume_log_hessian;
}

Mat3 local_volume_log_hessian(const Vec3& a, const Vec3& b) {
    return -(b * a.transpose());
}

const Mat3& select_geometry_stress(GeometryStressSource source,
                                   const Mat3& trial_stress,
                                   const Mat3& rotated_committed_stress) {
    return source == GeometryStressSource::RotatedCommittedStress
        ? rotated_committed_stress
        : trial_stress;
}

}  // namespace element::large_deformation
