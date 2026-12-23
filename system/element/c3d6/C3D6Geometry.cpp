// system/element/c3d6/C3D6Geometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "C3D6Geometry.h"

namespace element::wedge6 {

void shape_functions_and_derivatives(
    double r, double s, double t,
    double (&N)[6],
    double (&dNdr)[6], double (&dNds)[6], double (&dNdt)[6]) {
    const double L[3] = {1.0 - r - s, r, s};
    const double dLdr[3] = {-1.0, 1.0, 0.0};
    const double dLds[3] = {-1.0, 0.0, 1.0};
    for (int i = 0; i < 3; ++i) {
        N[i] = L[i] * (1.0 - t) / 2.0;
        dNdr[i] = dLdr[i] * (1.0 - t) / 2.0;
        dNds[i] = dLds[i] * (1.0 - t) / 2.0;
        dNdt[i] = -L[i] / 2.0;
        N[3 + i] = L[i] * (1.0 + t) / 2.0;
        dNdr[3 + i] = dLdr[i] * (1.0 + t) / 2.0;
        dNds[3 + i] = dLds[i] * (1.0 + t) / 2.0;
        dNdt[3 + i] = L[i] / 2.0;
    }
}

namespace {

using geometry_check::SamplePoint;

// 三角形顶点参数坐标 (r,s) 与上下层面 t=±1 的六角点。
inline constexpr double kCornerR[6] = {0.0, 1.0, 0.0, 0.0, 1.0, 0.0};
inline constexpr double kCornerS[6] = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
inline constexpr double kCornerT[6] = {-1.0, -1.0, -1.0, 1.0, 1.0, 1.0};

const SamplePoint kSamples[9] = {
    {"centroid", kCentroid, kCentroid, 0.0},
    {"axial integration point 1", kCentroid, kCentroid, -kGauss},
    {"axial integration point 2", kCentroid, kCentroid, kGauss},
    {"corner 1", kCornerR[0], kCornerS[0], kCornerT[0]},
    {"corner 2", kCornerR[1], kCornerS[1], kCornerT[1]},
    {"corner 3", kCornerR[2], kCornerS[2], kCornerT[2]},
    {"corner 4", kCornerR[3], kCornerS[3], kCornerT[3]},
    {"corner 5", kCornerR[4], kCornerS[4], kCornerT[4]},
    {"corner 6", kCornerR[5], kCornerS[5], kCornerT[5]},
};

void spec_shape_derivatives(double xi, double eta, double zeta,
                            double* dNdxi, double* dNdeta, double* dNdzeta) {
    double N[6], dNdr[6], dNds[6], dNdt[6];
    shape_functions_and_derivatives(xi, eta, zeta, N, dNdr, dNds, dNdt);
    for (int a = 0; a < 6; ++a) {
        dNdxi[a] = dNdr[a];
        dNdeta[a] = dNds[a];
        dNdzeta[a] = dNdt[a];
    }
}

const geometry_check::GeometrySpec kSpec{
    "C3D6", 6, kSamples, 9, &spec_shape_derivatives};

}  // namespace

const geometry_check::GeometrySpec& geometry_spec() { return kSpec; }

}  // namespace element::wedge6
