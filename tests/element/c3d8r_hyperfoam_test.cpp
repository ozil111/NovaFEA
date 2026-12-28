/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>

#include "element/c3d8r/C3D8RHyper53.h"

namespace {

using Dofs = std::array<double, 24>;

constexpr double x0[24] = {
    0, 0, 0,  1, 0, 0,  1,    1, 0,  0, 1, 0,
    0, 0, 1,  1, 0, 1,  1.15, 1, 1,  0, 1, 1,
};

// Argument 4 minus argument 11, using Y/Z symmetry of this case.
constexpr Dofs displacement(double ux, double y3, double y4, double y7, double y8) {
    return Dofs{
        0, 0, 0,   ux, 0, 0,   ux, y3, 0,   0, y4, 0,
        0, 0, y4,  ux, 0, y3,  ux, y7, y7,  0, y8, y8,
    };
}

TEST(C3D8RHyperfoam, WarpComp50UsesGeometricVolumeForStressAndLogStrain) {
    // hyperfoam_v4_c3d8r_warp_comp50, Abaqus/Standard Step-1, t=1.
    // Replay *_abaqus_disp.csv at all nodes to isolate the volume treatment
    // from the free lateral displacement solution and hourglass forces.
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

TEST(C3D8RHyperfoam, WarpComp50HourglassModuliUseLastAcceptedConfiguration) {
    // abaqus-research@e39e2493c10956f866364954915354f90cb61073
    // evidence/2026-12-28-hyperfoam-moduli/events.jsonl, element 1.
    // H3 ends increment 1. H4 and H5 are trials within increment 2.
    const auto h3 = displacement(-0.05, 0.009615401582095728, 0.010458412450429222,
                                 0.008095695292412275, 0.01136224343806802);
    const auto h4 = displacement(-0.10, 0.019230803164191235, 0.020916824900858222,
                                 0.01619139058482455, 0.022724486876136263);
    const auto h5 = displacement(-0.10, 0.019723753055433058, 0.021617975749570695,
                                 0.016784155463172912, 0.023398079127959326);
    Component::HyperfoamParams params;
    params.terms.push_back({1.0, 2.0, 0.2});
    const double zero[24] = {};
    c3d8r_hyper53::HyperfoamHourglassDiagnostics initial;
    const auto accepted = c3d8r_hyper53::compute_c3d8r_hyperfoam_element(
        x0, h3.data(), zero, Component::C3D8LGState{}, params, 1, false, &initial);
    ASSERT_TRUE(accepted.eval_ok);
    EXPECT_NEAR(3 * initial.bulk, 4.0, 1e-12);
    EXPECT_NEAR(2 * initial.shear, 2.0, 1e-12);

    // M5 output (seq 328) consumed at H4/H5 (seq 359/384). Analytic
    // alpha=2 replay differs from native 2G by 7.4e-12 at this state.
    for (const auto* trial : {&h4, &h5}) {
        const bool first = trial == &h4;
        SCOPED_TRACE(first ? "H4" : "H5");
        c3d8r_hyper53::HyperfoamHourglassDiagnostics hg;
        const auto result = c3d8r_hyper53::compute_c3d8r_hyperfoam_element(
            x0, trial->data(), h3.data(), accepted.trial, params, 1, first, &hg);
        ASSERT_TRUE(result.eval_ok);
        EXPECT_NEAR(3 * hg.bulk, 4.124232650855072, 1e-10);
        EXPECT_NEAR(2 * hg.shear, 2.101259532948119, 1e-10);
        if (!first) continue;

        // H4, negative of argument 1 on return (seq 361), node-major.
        constexpr double force[] = {
             0.001522603070957114,  -0.00036169218362509754, -0.00036169218362509716,
            -0.0007516015135971541,  0.0005931965476515467,   0.0005931965476515444,
            -0.0005500606137069863, -0.0005937644878934991,   0.00046819586747972165,
            -0.00021490359061394128, 0.0003599879237410942,  -0.0007037291370192453,
            -0.00021490359061394318,-0.0007037291370192462,   0.0003599879237410963,
            -0.0005500606137069843,  0.0004681958674797208,  -0.0005937644878934994,
             0.0016337664583688867, -0.00041466954860682874, -0.0004146695486068274,
            -0.0008748396070869921,  0.0006524750182723101,   0.0006524750182723069,
        };
        for (int i = 0; i < 24; ++i) {
            EXPECT_NEAR(hg.force[i], force[i], 1e-12)
                << "node " << i / 3 + 1 << " DOF " << i % 3 + 1;
        }
    }
}

// abaqus-research/evidence/2026-12-28-hyperfoam-mean-force/events.jsonl
// SHA256 ad9288d5e136820da53fe91a1ae9e8cf9fc2c202286ed267aea451452e90f7d4
// H11 is the accepted configuration at the start of the last increment.
constexpr Dofs h11 = displacement(-0.45625, 0.1134853154394453, 0.1315636273195087,
                                  0.102906439711046, 0.1391858176160856);
constexpr Dofs h13 = displacement(-0.5, 0.1311429339973975, 0.1494481399400174,
                                  0.1204899593083357, 0.1570742757170307);

struct WarpComp50Replay {
    Component::HyperfoamParams material;
    Dofs previous{};
    Component::C3D8LGState state{};

    WarpComp50Replay() { material.terms.push_back({1.0, 2.0, 0.2}); }

    auto evaluate(const Dofs& u, bool tangent,
                  c3d8r_hyper53::HyperfoamHourglassDiagnostics* hg = nullptr) const {
        return c3d8r_hyper53::compute_c3d8r_hyperfoam_element(
            x0, u.data(), previous.data(), state, material, 1, tangent, hg);
    }

    bool accept(const Dofs& u) {
        const auto result = evaluate(u, false);
        if (!result.eval_ok) return false;
        previous = u;
        state = result.trial;
        return true;
    }
};

TEST(C3D8RHyperfoam, WarpComp50MeanForceMatchesAbaqusAtFirstDiffAndEndpoint) {
    constexpr Dofs h2 = displacement(-0.05, 0.0094073334763094, 0.0101151417368932,
                                     0.007837413207688, 0.0110312313566043);
    // Positive internal force = abts1 RHS on entry minus RHS on return.
    // Node-major XYZ, H2 seq 272 -> 281 and H13 seq 525 -> 534.
    constexpr Dofs force2 = {
         2.9640155335341020e-02,  5.4803516651293982e-05,  5.4803516651294714e-05,
        -3.0477158764032994e-02,  5.4461545105774902e-04,  5.4461545105774826e-04,
        -3.0063960045270940e-02,  7.4792771951010775e-05,  4.5666762204397417e-04,
         3.0061736010329534e-02, -4.3024813224069571e-04, -6.1803330775365354e-05,
         3.0061736010329531e-02, -6.1803330775364867e-05, -4.3024813224069500e-04,
        -3.0063960045270944e-02,  4.5666762204397716e-04,  7.4792771951011074e-05,
        -2.9646313256626079e-02, -5.2563988041688360e-05, -5.2563988041689011e-05,
         3.0487764755200864e-02, -5.8626391064628294e-04, -5.8626391064628012e-04,
    };
    constexpr Dofs force13 = {
         5.0282897327143639e-01, -6.4106262754236804e-03, -6.4106262754236830e-03,
        -4.9231144854346737e-01,  4.6607049376616427e-03,  4.6607049376616461e-03,
        -4.9699999586342197e-01,  6.8431719668104714e-03,  8.1884842729386086e-03,
         4.9793044473835085e-01, -5.3949849541474731e-03, -6.0661311667821426e-03,
         4.9793044473835085e-01, -6.0661311667821391e-03, -5.3949849541474765e-03,
        -4.9699999586342197e-01,  8.1884842729386051e-03,  6.8431719668104749e-03,
        -5.0354944093323450e-01,  6.8004111832679678e-03,  6.8004111832679712e-03,
         4.9117101845540750e-01, -8.6210299643253909e-03, -8.6210299643254048e-03,
    };

    WarpComp50Replay replay;
    auto check = [&](const Dofs& u, const Dofs& expected) {
        c3d8r_hyper53::HyperfoamHourglassDiagnostics hg;
        const auto result = replay.evaluate(u, false, &hg);
        ASSERT_TRUE(result.eval_ok);
        for (int i = 0; i < 24; ++i) {
            EXPECT_NEAR(result.f_int[i] - hg.force[i], expected[i], 1e-12)
                << "node " << i / 3 + 1 << " DOF " << i % 3 + 1;
        }
    };
    {
        SCOPED_TRACE("H2");
        check(h2, force2);
    }
    ASSERT_TRUE(replay.accept(h11));
    SCOPED_TRACE("H13");
    check(h13, force13);
}

TEST(C3D8RHyperfoam, WarpComp50TangentDifferentiatesTotalInternalForce) {
    WarpComp50Replay replay;
    ASSERT_TRUE(replay.accept(h11));
    const auto result = replay.evaluate(h13, true);
    ASSERT_TRUE(result.eval_ok);
    ASSERT_TRUE(result.tangent_valid);

    // Perturb one corner off the symmetry plane. Keep H11 fixed for both trials.
    constexpr int column = 3 * (7 - 1) + 1;
    constexpr double step = 1e-6;
    Dofs plus = h13, minus = h13;
    plus[column] += step;
    minus[column] -= step;
    const auto rp = replay.evaluate(plus, false);
    const auto rm = replay.evaluate(minus, false);
    ASSERT_TRUE(rp.eval_ok && rm.eval_ok);
    for (int i = 0; i < 24; ++i) {
        const double fd = (rp.f_int[i] - rm.f_int[i]) / (2 * step);
        EXPECT_NEAR(result.ke[24 * i + column], fd, 1e-7)
            << "node " << i / 3 + 1 << " DOF " << i % 3 + 1;
    }
}

TEST(C3D8RHyperfoam, FullTangentMatchesAllInternalForceDirections) {
    WarpComp50Replay replay;
    ASSERT_TRUE(replay.accept(h11));
    const auto result = replay.evaluate(h13, true);
    ASSERT_TRUE(result.eval_ok);
    ASSERT_TRUE(result.tangent_valid);

    constexpr double step = 1e-6;
    for (int column = 0; column < 24; ++column) {
        Dofs plus = h13, minus = h13;
        plus[column] += step;
        minus[column] -= step;
        const auto rp = replay.evaluate(plus, false);
        const auto rm = replay.evaluate(minus, false);
        ASSERT_TRUE(rp.eval_ok && rm.eval_ok);
        double column_error = 0.0;
        for (int row = 0; row < 24; ++row) {
            const double fd = (rp.f_int[row] - rm.f_int[row]) / (2 * step);
            column_error = std::max(
                column_error, std::abs(result.ke[24 * row + column] - fd));
        }
        EXPECT_LT(column_error, 1e-7) << "column " << column;
    }
}

TEST(C3D8RHyperfoam, ReducedPolynomialTangentMatchesAllForceDirections) {
    mat102_rpoly::Scalars material{};
    material.c10 = 0.457;
    material.d1 = 0.022;
    const Component::C3D8LGState state;
    const auto result = c3d8r_hyper53::compute_c3d8r_hyper53_element(
        x0, h13.data(), h11.data(), state, material, 1, true);
    ASSERT_TRUE(result.eval_ok);
    ASSERT_TRUE(result.tangent_valid);

    constexpr double step = 1e-6;
    for (int column = 0; column < 24; ++column) {
        Dofs plus = h13, minus = h13;
        plus[column] += step;
        minus[column] -= step;
        const auto rp = c3d8r_hyper53::compute_c3d8r_hyper53_element(
            x0, plus.data(), h11.data(), state, material, 1, false);
        const auto rm = c3d8r_hyper53::compute_c3d8r_hyper53_element(
            x0, minus.data(), h11.data(), state, material, 1, false);
        ASSERT_TRUE(rp.eval_ok && rm.eval_ok);
        double column_error = 0.0;
        for (int row = 0; row < 24; ++row) {
            const double fd = (rp.f_int[row] - rm.f_int[row]) / (2 * step);
            column_error = std::max(
                column_error, std::abs(result.ke[24 * row + column] - fd));
        }
        EXPECT_LT(column_error, 1e-6) << "column " << column;
    }
}

}  // namespace
