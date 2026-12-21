// SPDX-License-Identifier: MPL-2.0
#include <gtest/gtest.h>
#include "element/tet10/Tet10LargeDeformation.h"

namespace {
constexpr double x[30] = {0,0,0, 1,0,0, 0,1,0, 0,0,1,
                          .5,0,0, .5,.5,0, 0,.5,0, 0,0,.5, .5,0,.5, 0,.5,.5};
constexpr double zero[30] = {};

TEST(Tet10LG, StressFreeTangent) {
    const auto r = tet10_lg::compute_tet10_lg_element(x, zero, zero, {}, 21e6, .3, true);
    ASSERT_TRUE(r.geom_ok && r.tangent_valid);
    // N8 = 4(1-x-y-z)z. Integral of grad(N8)^2 by axis = (4,4,4)/15.
    const double mu = 21e6 / 2.6;
    const double lambda = 1.5 * mu;
    for (int i : {21, 22}) {
        EXPECT_NEAR(r.ke[30*i+i], (4*lambda + 16*mu)/15, 5e-8);
    }
}

TEST(Tet10LG, FirstUpdatedTangent) {
    // abaqus-research base 375a1ea6, evidence/2026-12-21-tet10-fx-solve/events.jsonl
    // First solve output in node order, then second solve input restricted to free DOFs.
    constexpr double u[30] = {0,0,0, 0,0,0, 0,0,0,
        0.0045896654827122605, 0.000722091786567134, 0.0011316597435434355,
        0,0,0, 0,0,0, 0,0,0,
        0.0012667389079525624, 1.0956595027391245e-05, 0.0008135271807838181,
        0.0011224770734252411, 0.0004575682780486829, -0.00024769730901210053,
        0.0006816045592278211, 7.304396684927627e-05, 0.0002829149358858591};
    const auto r = tet10_lg::compute_tet10_lg_element(x, u, zero, {}, 21e6, .3, true);
    ASSERT_TRUE(r.geom_ok && r.tangent_valid);
    EXPECT_NEAR(r.ke[30*23+23], 11790355.323290981, 5e-8);
    EXPECT_NEAR(r.ke[30*23+21], 2659916.1352100414, 5e-8);
    for (int i=0; i<30; ++i)
        for (int j=0; j<i; ++j)
            EXPECT_DOUBLE_EQ(r.ke[30*i+j], r.ke[30*j+i]);
}
}  // namespace
