// system/element/tet10/Tet10Geometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "Tet10Geometry.h"

namespace element::tet10 {

void shape_derivatives_L(const double (&L)[4], double (&dNdL)[10][4]) {
    for (int a = 0; a < 10; ++a)
        for (int i = 0; i < 4; ++i) dNdL[a][i] = 0.0;
    for (int i = 0; i < 4; ++i) dNdL[i][i] = 4.0 * L[i] - 1.0;
    for (int e = 0; e < 6; ++e) {
        const int p = kMidEdge[e][0];
        const int q = kMidEdge[e][1];
        dNdL[4 + e][p] = 4.0 * L[q];
        dNdL[4 + e][q] = 4.0 * L[p];
    }
}

void shape_derivatives(double xi, double eta, double zeta,
                       double* dNdxi, double* dNdeta, double* dNdzeta) {
    const double L[4] = {1.0 - xi - eta - zeta, xi, eta, zeta};
    double dNdL[10][4];
    shape_derivatives_L(L, dNdL);
    for (int a = 0; a < 10; ++a) {
        dNdxi[a] = -dNdL[a][0] + dNdL[a][1];
        dNdeta[a] = -dNdL[a][0] + dNdL[a][2];
        dNdzeta[a] = -dNdL[a][0] + dNdL[a][3];
    }
}

namespace {

using geometry_check::SamplePoint;

// 顶点体积坐标 (L1,L2,L3,L4)，参数坐标 (xi,eta,zeta)=(L2,L3,L4)。
inline constexpr double kVertexL[4][4] = {
    {1.0, 0.0, 0.0, 0.0},
    {0.0, 1.0, 0.0, 0.0},
    {0.0, 0.0, 1.0, 0.0},
    {0.0, 0.0, 0.0, 1.0}};

// 采样点 = 重心 + 4 高斯点 + 4 顶点 (无重复)；坐标全部来自上面的声明。
const SamplePoint kSamples[9] = {
    {"centroid", 0.25, 0.25, 0.25},
    {"Gauss point 1", kGaussL[0][1], kGaussL[0][2], kGaussL[0][3]},
    {"Gauss point 2", kGaussL[1][1], kGaussL[1][2], kGaussL[1][3]},
    {"Gauss point 3", kGaussL[2][1], kGaussL[2][2], kGaussL[2][3]},
    {"Gauss point 4", kGaussL[3][1], kGaussL[3][2], kGaussL[3][3]},
    {"vertex 1", kVertexL[0][1], kVertexL[0][2], kVertexL[0][3]},
    {"vertex 2", kVertexL[1][1], kVertexL[1][2], kVertexL[1][3]},
    {"vertex 3", kVertexL[2][1], kVertexL[2][2], kVertexL[2][3]},
    {"vertex 4", kVertexL[3][1], kVertexL[3][2], kVertexL[3][3]},
};

void spec_shape_derivatives(double xi, double eta, double zeta,
                            double* dNdxi, double* dNdeta, double* dNdzeta) {
    shape_derivatives(xi, eta, zeta, dNdxi, dNdeta, dNdzeta);
}

const geometry_check::GeometrySpec kSpec{
    "C3D10", 10, kSamples, 9, &spec_shape_derivatives};

}  // namespace

const geometry_check::GeometrySpec& geometry_spec() { return kSpec; }

}  // namespace element::tet10
