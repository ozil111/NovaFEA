// system/element/large_deformation/HughesWinget.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */

#include "element/large_deformation/HughesWinget.h"

namespace element::large_deformation {

Vec6 symmetric_strain_increment(const Mat3& h) {
    Vec6 v;
    v << h(0, 0), h(1, 1), h(2, 2),
        h(0, 1) + h(1, 0),
        h(1, 2) + h(2, 1),
        h(0, 2) + h(2, 0);
    return v;
}

Vec6 stress_to_voigt(const Mat3& s) {
    Vec6 v;
    v << s(0, 0), s(1, 1), s(2, 2), s(0, 1), s(1, 2), s(0, 2);
    return v;
}

Mat3 stress_from_voigt(const Vec6& s) {
    Mat3 t;
    t(0, 0) = s(0);
    t(1, 1) = s(1);
    t(2, 2) = s(2);
    t(0, 1) = s(3);
    t(1, 0) = s(3);
    t(1, 2) = s(4);
    t(2, 1) = s(4);
    t(0, 2) = s(5);
    t(2, 0) = s(5);
    return t;
}

Mat3 cayley_rotation(const Mat3& h) {
    const Mat3 dw = 0.5 * (h - h.transpose());
    const Mat3 amat = Mat3::Identity() - 0.5 * dw;
    const Mat3 bmat = Mat3::Identity() + 0.5 * dw;
    return amat.inverse() * bmat;
}

HughesWingetUpdate update_stress(const Mat3& rotation,
                                 const Vec6& strain_increment,
                                 const Mat3& committed_stress,
                                 const Mat6& d) {
    HughesWingetUpdate update;
    update.rotation = rotation;
    update.strain_increment = strain_increment;
    // 旋转后的收敛应力（不含本增量弹性增量），供几何切线按来源选用。
    update.rotated_stress = rotation * committed_stress * rotation.transpose();
    const Vec6 ds = d * strain_increment;
    Mat3& sig = update.trial_stress;
    sig = update.rotated_stress;
    sig(0, 0) += ds(0);
    sig(1, 1) += ds(1);
    sig(2, 2) += ds(2);
    sig(0, 1) += ds(3);
    sig(1, 0) += ds(3);
    sig(1, 2) += ds(4);
    sig(2, 1) += ds(4);
    sig(0, 2) += ds(5);
    sig(2, 0) += ds(5);
    return update;
}

HughesWingetUpdate update_stress(const Mat3& midpoint_gradient,
                                 const Mat3& committed_stress,
                                 const Mat6& d) {
    return update_stress(cayley_rotation(midpoint_gradient),
                         symmetric_strain_increment(midpoint_gradient),
                         committed_stress, d);
}

}  // namespace element::large_deformation
