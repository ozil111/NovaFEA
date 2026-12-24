// system/element/tet4/Tet4Geometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "Tet4Geometry.h"

namespace element::tet4 {

void shape_derivatives(double xi, double eta, double zeta,
                       double* dNdxi, double* dNdeta, double* dNdzeta) {
    (void)xi;
    (void)eta;
    (void)zeta;
    dNdxi[0] = -1.0; dNdxi[1] = 1.0; dNdxi[2] = 0.0; dNdxi[3] = 0.0;
    dNdeta[0] = -1.0; dNdeta[1] = 0.0; dNdeta[2] = 1.0; dNdeta[3] = 0.0;
    dNdzeta[0] = -1.0; dNdzeta[1] = 0.0; dNdzeta[2] = 0.0; dNdzeta[3] = 1.0;
}

namespace {

using geometry_check::SamplePoint;

const SamplePoint kSamples[1] = {
    {"centroid (constant oriented volume)", 0.25, 0.25, 0.25},
};

void spec_shape_derivatives(double xi, double eta, double zeta,
                            double* dNdxi, double* dNdeta, double* dNdzeta) {
    shape_derivatives(xi, eta, zeta, dNdxi, dNdeta, dNdzeta);
}

const geometry_check::GeometrySpec kSpec{
    "C3D4", 4, kSamples, 1, &spec_shape_derivatives};

}  // namespace

const geometry_check::GeometrySpec& geometry_spec() { return kSpec; }

}  // namespace element::tet4
