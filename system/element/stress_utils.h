// system/element/stress_utils.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include <Eigen/Dense>
#include <cmath>

/**
 * @brief Compute von Mises equivalent stress from a Voigt stress vector.
 * @param s Voigt stress components in internal order: [xx, yy, zz, xy, yz, xz]
 * @return von Mises equivalent stress
 */
inline double compute_von_mises(const Eigen::Vector<double, 6>& s) {
    const double sxx = s[0], syy = s[1], szz = s[2];
    const double sxy = s[3], syz = s[4], sxz = s[5];
    return std::sqrt(0.5 * ((sxx - syy) * (sxx - syy)
                          + (syy - szz) * (syy - szz)
                          + (szz - sxx) * (szz - sxx))
                   + 3.0 * (sxy * sxy + syz * syz + sxz * sxz));
}
