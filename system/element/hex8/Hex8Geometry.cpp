// system/element/hex8/Hex8Geometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "Hex8Geometry.h"

namespace element::hex8 {

void shape_derivatives(double xi, double eta, double zeta,
                       double* dNdxi, double* dNdeta, double* dNdzeta) {
    for (int a = 0; a < 8; ++a) {
        const double xa = kXiNode[a];
        const double ya = kEtaNode[a];
        const double za = kZetaNode[a];
        dNdxi[a] = 0.125 * xa * (1.0 + eta * ya) * (1.0 + zeta * za);
        dNdeta[a] = 0.125 * ya * (1.0 + xi * xa) * (1.0 + zeta * za);
        dNdzeta[a] = 0.125 * za * (1.0 + xi * xa) * (1.0 + eta * ya);
    }
}

namespace {

using geometry_check::SamplePoint;

// 采样点 = 中心 + 8 高斯点 + 8 角点的并集 (无重复)，坐标全部来自上面的节点/
// 高斯声明，检查点不另行复制数值。
const SamplePoint kSamples[17] = {
    {"center", 0.0, 0.0, 0.0},
    {"Gauss point 1", kGpXi[0], kGpEta[0], kGpZeta[0]},
    {"Gauss point 2", kGpXi[1], kGpEta[1], kGpZeta[1]},
    {"Gauss point 3", kGpXi[2], kGpEta[2], kGpZeta[2]},
    {"Gauss point 4", kGpXi[3], kGpEta[3], kGpZeta[3]},
    {"Gauss point 5", kGpXi[4], kGpEta[4], kGpZeta[4]},
    {"Gauss point 6", kGpXi[5], kGpEta[5], kGpZeta[5]},
    {"Gauss point 7", kGpXi[6], kGpEta[6], kGpZeta[6]},
    {"Gauss point 8", kGpXi[7], kGpEta[7], kGpZeta[7]},
    {"corner 1", kXiNode[0], kEtaNode[0], kZetaNode[0]},
    {"corner 2", kXiNode[1], kEtaNode[1], kZetaNode[1]},
    {"corner 3", kXiNode[2], kEtaNode[2], kZetaNode[2]},
    {"corner 4", kXiNode[3], kEtaNode[3], kZetaNode[3]},
    {"corner 5", kXiNode[4], kEtaNode[4], kZetaNode[4]},
    {"corner 6", kXiNode[5], kEtaNode[5], kZetaNode[5]},
    {"corner 7", kXiNode[6], kEtaNode[6], kZetaNode[6]},
    {"corner 8", kXiNode[7], kEtaNode[7], kZetaNode[7]},
};

void spec_shape_derivatives(double xi, double eta, double zeta,
                            double* dNdxi, double* dNdeta, double* dNdzeta) {
    shape_derivatives(xi, eta, zeta, dNdxi, dNdeta, dNdzeta);
}

const geometry_check::GeometrySpec kSpec{
    "Hex8", 8, kSamples, 17, &spec_shape_derivatives};

}  // namespace

const geometry_check::GeometrySpec& geometry_spec() { return kSpec; }

}  // namespace element::hex8
