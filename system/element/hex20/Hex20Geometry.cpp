// system/element/hex20/Hex20Geometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "Hex20Geometry.h"

namespace element::hex20 {

void shape_derivatives(double xi, double eta, double zeta,
                       double* dNdxi, double* dNdeta, double* dNdzeta) {
    for (int a = 0; a < 20; ++a) {
        const double pa = kNodeXi[a];
        const double pb = kNodeEta[a];
        const double pc = kNodeZeta[a];
        if (pa != 0.0 && pb != 0.0 && pc != 0.0) {
            const double u1 = 1.0 + xi * pa;
            const double u2 = 1.0 + eta * pb;
            const double u3 = 1.0 + zeta * pc;
            const double L = xi * pa + eta * pb + zeta * pc - 2.0;
            dNdxi[a] = 0.125 * pa * u2 * u3 * (L + u1);
            dNdeta[a] = 0.125 * pb * u1 * u3 * (L + u2);
            dNdzeta[a] = 0.125 * pc * u1 * u2 * (L + u3);
        } else if (pa == 0.0) {
            dNdxi[a] = 0.25 * (-2.0 * xi) * (1.0 + eta * pb) * (1.0 + zeta * pc);
            dNdeta[a] = 0.25 * (1.0 - xi * xi) * pb * (1.0 + zeta * pc);
            dNdzeta[a] = 0.25 * (1.0 - xi * xi) * (1.0 + eta * pb) * pc;
        } else if (pb == 0.0) {
            dNdxi[a] = 0.25 * pa * (1.0 - eta * eta) * (1.0 + zeta * pc);
            dNdeta[a] = 0.25 * (1.0 + xi * pa) * (-2.0 * eta) * (1.0 + zeta * pc);
            dNdzeta[a] = 0.25 * (1.0 + xi * pa) * (1.0 - eta * eta) * pc;
        } else {
            dNdxi[a] = 0.25 * pa * (1.0 + eta * pb) * (1.0 - zeta * zeta);
            dNdeta[a] = 0.25 * (1.0 + xi * pa) * pb * (1.0 - zeta * zeta);
            dNdzeta[a] = 0.25 * (1.0 + xi * pa) * (1.0 + eta * pb) * (-2.0 * zeta);
        }
    }
}

namespace {

using geometry_check::SamplePoint;

const SamplePoint kSamples[35] = {
    {"Gauss point 1", kGaussPt[0], kGaussPt[0], kGaussPt[0]},
    {"Gauss point 2", kGaussPt[1], kGaussPt[0], kGaussPt[0]},
    {"Gauss point 3", kGaussPt[2], kGaussPt[0], kGaussPt[0]},
    {"Gauss point 4", kGaussPt[0], kGaussPt[1], kGaussPt[0]},
    {"Gauss point 5", kGaussPt[1], kGaussPt[1], kGaussPt[0]},
    {"Gauss point 6", kGaussPt[2], kGaussPt[1], kGaussPt[0]},
    {"Gauss point 7", kGaussPt[0], kGaussPt[2], kGaussPt[0]},
    {"Gauss point 8", kGaussPt[1], kGaussPt[2], kGaussPt[0]},
    {"Gauss point 9", kGaussPt[2], kGaussPt[2], kGaussPt[0]},
    {"Gauss point 10", kGaussPt[0], kGaussPt[0], kGaussPt[1]},
    {"Gauss point 11", kGaussPt[1], kGaussPt[0], kGaussPt[1]},
    {"Gauss point 12", kGaussPt[2], kGaussPt[0], kGaussPt[1]},
    {"Gauss point 13", kGaussPt[0], kGaussPt[1], kGaussPt[1]},
    {"Gauss point 14", kGaussPt[1], kGaussPt[1], kGaussPt[1]},
    {"Gauss point 15", kGaussPt[2], kGaussPt[1], kGaussPt[1]},
    {"Gauss point 16", kGaussPt[0], kGaussPt[2], kGaussPt[1]},
    {"Gauss point 17", kGaussPt[1], kGaussPt[2], kGaussPt[1]},
    {"Gauss point 18", kGaussPt[2], kGaussPt[2], kGaussPt[1]},
    {"Gauss point 19", kGaussPt[0], kGaussPt[0], kGaussPt[2]},
    {"Gauss point 20", kGaussPt[1], kGaussPt[0], kGaussPt[2]},
    {"Gauss point 21", kGaussPt[2], kGaussPt[0], kGaussPt[2]},
    {"Gauss point 22", kGaussPt[0], kGaussPt[1], kGaussPt[2]},
    {"Gauss point 23", kGaussPt[1], kGaussPt[1], kGaussPt[2]},
    {"Gauss point 24", kGaussPt[2], kGaussPt[1], kGaussPt[2]},
    {"Gauss point 25", kGaussPt[0], kGaussPt[2], kGaussPt[2]},
    {"Gauss point 26", kGaussPt[1], kGaussPt[2], kGaussPt[2]},
    {"Gauss point 27", kGaussPt[2], kGaussPt[2], kGaussPt[2]},
    {"corner 1", kNodeXi[0], kNodeEta[0], kNodeZeta[0]},
    {"corner 2", kNodeXi[1], kNodeEta[1], kNodeZeta[1]},
    {"corner 3", kNodeXi[2], kNodeEta[2], kNodeZeta[2]},
    {"corner 4", kNodeXi[3], kNodeEta[3], kNodeZeta[3]},
    {"corner 5", kNodeXi[4], kNodeEta[4], kNodeZeta[4]},
    {"corner 6", kNodeXi[5], kNodeEta[5], kNodeZeta[5]},
    {"corner 7", kNodeXi[6], kNodeEta[6], kNodeZeta[6]},
    {"corner 8", kNodeXi[7], kNodeEta[7], kNodeZeta[7]},
};

void spec_shape_derivatives(double xi, double eta, double zeta,
                            double* dNdxi, double* dNdeta, double* dNdzeta) {
    shape_derivatives(xi, eta, zeta, dNdxi, dNdeta, dNdzeta);
}

const geometry_check::GeometrySpec kSpec{
    "C3D20", 20, kSamples, 35, &spec_shape_derivatives};

}  // namespace

const geometry_check::GeometrySpec& geometry_spec() { return kSpec; }

}  // namespace element::hex20
