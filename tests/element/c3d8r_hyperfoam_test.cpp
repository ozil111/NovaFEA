/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <gtest/gtest.h>

#include "element/c3d8r/C3D8RHyper53.h"

namespace {

TEST(C3D8RHyperfoam, WarpComp50UsesGeometricVolumeForStressAndLogStrain) {
    // hyperfoam_v4_c3d8r_warp_comp50, Abaqus/Standard Step-1, t=1.
    // Replay *_abaqus_disp.csv at all nodes to isolate the volume treatment
    // from the free lateral displacement solution and hourglass forces.
    constexpr double x0[24] = {
        0, 0, 0,  1, 0, 0,  1,    1, 0,  0, 1, 0,
        0, 0, 1,  1, 0, 1,  1.15, 1, 1,  0, 1, 1,
    };
    constexpr double a = 0.13114292919635773;
    constexpr double b = 0.14944814145565033;
    constexpr double c = 0.12048996239900589;
    constexpr double d = 0.15707427263259888;
    constexpr double u[24] = {
        0, 0, 0,  -0.5, 0, 0,  -0.5, a, 0,  0, b, 0,
        0, 0, b,  -0.5, 0, a,  -0.5, c, c,  0, d, d,
    };
    const double u_n[24] = {};
    Component::HyperfoamParams params;
    params.terms.push_back({1.0, 2.0, 0.2});
    const auto result = c3d8r_hyper53::compute_c3d8r_hyperfoam_element(
        x0, u, u_n, Component::C3D8LGState{}, params,
        /*invert_method=*/1, /*need_tangent=*/false);
    ASSERT_TRUE(result.eval_ok);

    // *_abaqus_elements.csv, element 1, IP 1. ODB fields and displacements
    // are single precision. Exact 2x2x2 integration of the displaced brick
    // gives 0.6992787629158123, whereas V0 * det(F_bar) gives 0.699199485.
    constexpr double tol = 1e-7;
    EXPECT_NEAR(result.trial.evol, 0.69927877187728882, tol);

    // Internal order 11,22,33,12,23,13. LE uses engineering shear.
    constexpr double stress[] = {
        -1.5308098793029785, -0.0011669585946947336, -0.0011669585946947336,
        0.020401660352945328, -9.4006303697824478e-05, 0.020401660352945328,
    };
    constexpr double le[] = {
        -0.65678894519805908, 0.13113458454608917, 0.13113458454608917,
        0.021016694605350494, -0.00018794767674989998, 0.021016694605350494,
    };
    constexpr const char* components[] = {"11", "22", "33", "12", "23", "13"};
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(result.trial.stress[i], stress[i], tol) << "S" << components[i];
        EXPECT_NEAR(result.trial.le_strain[i], le[i], tol) << "LE" << components[i];
    }
}

}  // namespace
