// tests/element/tet4_operator_regression_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "components/element_state_components.h"
#include "components/material_components.h"
#include "element/tet4/Tet4ElementOperators.h"
#include "element/tet4/Tet4HughesWinget.h"
#include "element/tet4/Tet4HyperfoamMaterial.h"
#include "element/tet4/Tet4TL.h"
#include "element/tet4/Tet4UL.h"
#include "material/hyperfoam/HyperfoamKernel.h"

namespace {

using Eigen::Matrix3d;
using Eigen::Vector3d;

const double kCoords0[12] = {
    0.0, 0.0, 0.0,
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0};

// Non-orthogonal tetrahedron used for operator/material independence checks.
const double kNonOrthoCoords0[12] = {
    0.0, 0.0, 0.0,
    1.2, 0.1, 0.05,
    0.15, 0.95, 0.2,
    0.05, 0.1, 1.1};

void affine_u(const double* coords, const Matrix3d& F, double* u) {
    const Matrix3d H = F - Matrix3d::Identity();
    for (int a = 0; a < 4; ++a) {
        const Vector3d X(coords[3 * a], coords[3 * a + 1], coords[3 * a + 2]);
        const Vector3d ua = H * X;
        u[3 * a] = ua(0);
        u[3 * a + 1] = ua(1);
        u[3 * a + 2] = ua(2);
    }
}

void expect_array_near(const double* actual, const double* expected, int n,
                       double tol = 1.0e-11) {
    for (int i = 0; i < n; ++i) {
        const double scale = std::max(1.0, std::abs(expected[i]));
        EXPECT_NEAR(actual[i], expected[i], tol * scale) << "index " << i;
    }
}

void expect_trial_near(const Component::C3D8LGState& trial, const double* stress,
                       const double* le, double evol) {
    expect_array_near(trial.stress, stress, 6, 1.0e-12);
    expect_array_near(trial.le_strain, le, 6, 1.0e-12);
    EXPECT_NEAR(trial.evol, evol, 1.0e-12);
    EXPECT_TRUE(trial.initialized);
}

Component::HyperfoamParams hyperfoam_params() {
    Component::HyperfoamParams p;
    p.terms.push_back(Component::HyperfoamTerm{1.0, 2.0, 0.2});
    p.terms.push_back(Component::HyperfoamTerm{0.5, 4.0, 0.35});
    return p;
}

// Independent gradient computation from node coordinates (test reference).
void independent_gradients(const double* x, double grad[4][3], double* volume) {
    Matrix3d T;
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) T(i, d) = x[3 * i + d] - x[9 + d];
    }
    *volume = std::abs(T.determinant()) / 6.0;
    const Matrix3d ti = T.inverse();
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) grad[i][d] = ti(d, i);
    }
    for (int d = 0; d < 3; ++d) grad[3][d] = -(grad[0][d] + grad[1][d] + grad[2][d]);
}

// ---------------------------------------------------------------------------
// Recorded results of the pre-refactor implementations (Tet4LargeDeformation
// and Tet4Hyperfoam). The refactored UL/TL operators must preserve them.
// ---------------------------------------------------------------------------
constexpr double kHwFint[12] = {
    18.358809895102166, 0.3795485253053311, 12.51651343456357, -24.202055011707685,
    10.546278719663583, -3.4580126900765693, 9.26897524783793, -17.49090983261438,
    6.712106228588282, -3.4257301312324118, 6.565082587645467, -15.770606973075285,
};
constexpr double kHwStress[6] = {
    -159.00964755560406, -118.21042312734642, -115.5886888481612, 55.30418780640277,
    38.25187487942295, -13.9706586009749,
};
constexpr double kHwLe[6] = {
    -0.12895626349335368, -0.10414970908432725, -0.04423772550767391, 0.19478546836382646,
    0.14497281309392707, -0.0806267904206219,
};
constexpr double kHwEvol = 0.126299;
constexpr double kHwKe[144] = {
    311.6082837452298, 116.01296671874998, 140.05029170135936, -216.74469993680094,
    -52.9898707523392, -77.64114763644406, -35.08226634946524, -62.85248082249474,
    10.330370509657198, -59.7813174567972, -0.17061513812424356, -72.73951456895242,
    116.01296671874998, 248.7603775421235, 104.96574754513102, -45.06547913460621,
    -41.98113059975259, 13.844307751165847, -79.56218638436461, -163.02341619730305,
    -67.17654495108988, 8.614698807135085, -43.75583074463127, -51.63351034013438,
    140.05029170135936, 104.96574754513102, 277.3553077430912, -70.34186501032909,
    2.740800262538432, -63.91186957471605, 8.538860536668976, -58.480903966891944,
    -33.00669318815555, -78.24728722133347, -49.2256438355077, -180.43674497777846,
    -216.74469993680094, -45.06547913460621, -70.34186501032909, 223.62637179541218,
    -23.399531302478685, 6.894425391939757, -19.068282730481883, 71.10257284708126,
    -2.5822264694704944, 12.186610866839276, -2.6375624110619147, 66.02966608709845,
    -52.9898707523392, -41.98113059975259, 2.740800262538432, -23.399531302478685,
    66.04617984670391, -2.341494714182355, 85.43582664392748, -30.364779611046252,
    5.045211245433844, -9.046424596150402, 6.299730366039594, -5.444516794001852,
    -77.64114763644406, 13.844307751165847, -63.91186957471605, 6.894425391939757,
    -2.341494714182355, 63.19763012099267, -9.399272522761056, 3.1380252338109886,
    -10.147182498689947, 80.14599476067195, -14.640838270297031, 10.861421953496528,
    -35.08226634946524, -79.56218638436461, 8.538860536668976, -19.068282730481883,
    85.43582664392748, -9.399272522761056, 61.63611998472579, -11.046853218677283,
    1.0650886007749736, -7.485570902737846, 5.173212954190949, -0.20467661424333317,
    -62.85248082249474, -163.02341619730305, -58.480903966891944, 71.10257284708126,
    -30.364779611046252, 3.1380252338109886, -11.046853218677283, 210.51886600991077,
    -12.600912695657888, 2.796761194467517, -17.130670205888386, 67.94379142887229,
    10.330370509657198, -67.17654495108988, -33.00669318815555, -2.5822264694704944,
    5.045211245433844, -10.147182498689947, 1.0650886007749736, -12.600912695657888,
    60.6246040206396, -8.813232640741898, 74.73224639667697, -17.470728332051564,
    -59.7813174567972, 8.614698807135085, -78.24728722133347, 12.186610866839276,
    -9.046424596150402, 80.14599476067195, -7.485570902737846, 2.796761194467517,
    -8.813232640741898, 55.0802774939438, -2.3650354051774745, 6.9145250958147155,
    -0.17061513812424356, -43.75583074463127, -49.2256438355077, -2.6375624110619147,
    6.299730366039594, -14.640838270297031, 5.173212954190949, -17.130670205888386,
    74.73224639667697, -2.3650354051774745, 54.586770585927276, -10.865764295793738,
    -72.73951456895242, -51.63351034013438, -180.43674497777846, 66.02966608709845,
    -5.444516794001852, 10.861421953496528, -0.20467661424333317, 67.94379142887229,
    -17.470728332051564, 6.9145250958147155, -10.865764295793738, 187.04605135112942,
};
constexpr double kHwBigFint[12] = {
    18.358809892468035, 0.37954852478254136, 12.516513432921446, -24.202055009084493,
    10.546278718682291, -3.458012690369579, 9.268975249259828, -17.490909831543707,
    6.712106229225997, -3.4257301326433676, 6.565082588078871, -15.77060697177787,
};
constexpr double kHwBigKe[144] = {
    311.6082562558606, 116.01284511257643, 140.05026353823268, -216.74467998393823,
    -52.98984446188585, -77.64112412119934, -35.08226627939774, -62.85252510081794,
    10.330352338852355, -59.781309989753865, -0.17060916388774805, -72.73955698096358,
    116.01284511257643, 248.7602971316849, 104.9656783611398, -45.065430093865324,
    -41.981124823434, 13.844330020053896, -79.5621340955076, -163.02337330892584,
    -67.17652861219688, 8.614719083686222, -43.755828555179725, -51.633472473068764,
    140.05026353823268, 104.9656783611398, 277.35524479763956, -70.3416829146106,
    2.7407159415854894, -63.91184392409758, 8.538785509559622, -58.480813285846274,
    -33.00675674071206, -78.24736612665112, -49.22568950001893, -180.43671942276336,
    -216.74467998393823, -45.065430093865324, -70.3416829146106, 223.6263496716311,
    -23.399518474837727, 6.89444123107873, -19.06827755587036, 71.10262777157935,
    -2.582214498488588, 12.186607862219876, -2.6375671238072234, 66.02971630105338,
    -52.98984446188585, -41.981124823434, 2.7407159415854894, -23.399518474837727,
    66.046176408659, -2.3415040028131218, 85.43577668138825, -30.364799657996116,
    5.045196296833753, -9.046413751375802, 6.299729297700389, -5.444527785185086,
    -77.64112412119934, 13.844330020053896, -63.91184392409758, 6.89444123107873,
    -2.3415040028131218, 63.197646445820666, -9.399274398095821, 3.138041254663941,
    -10.147181677134201, 80.1459572815367, -14.640824291648492, 10.861435851408835,
    -35.08226627939774, -79.5621340955076, 8.538785509559622, -19.06827755587036,
    85.43577668138825, -9.399274398095821, 61.63611379630867, -11.046869322161879,
    1.0650813208772147, -7.485569958740732, 5.173207700965498, -0.20468589502540446,
    -62.85252510081794, -163.02337330892584, -58.480813285846274, 71.10262777157935,
    -30.364799657996116, 3.138041254663941, -11.046869322161879, 210.5189153615049,
    -12.600882602683319, 2.7967666512591896, -17.130681720670598, 67.94385080701868,
    10.330352338852355, -67.17652861219688, -33.00675674071206, -2.582214498488588,
    5.045196296833753, -10.147181677134201, 1.0650813208772147, -12.600882602683319,
    60.62458124896889, -8.81321916080142, 74.73219801503606, -17.47072023210556,
    -59.781309989753865, 8.614719083686222, -78.24736612665112, 12.186607862219876,
    -9.046413751375802, 80.1459572815367, -7.485569958740732, 2.7967666512591896,
    -8.81321916080142, 55.08027208730297, -2.365031413521703, 6.914526574268423,
    -0.17060916388774805, -43.755828555179725, -49.22568950001893, -2.6375671238072234,
    6.299729297700389, -14.640824291648492, 5.173207700965498, -17.130681720670598,
    74.73219801503606, -2.365031413521703, 54.586768635164994, -10.865768143049323,
    -72.73955698096358, -51.633472473068764, -180.43671942276336, 66.02971630105338,
    -5.444527785185086, 10.861435851408835, -0.20468589502540446, 67.94385080701868,
    -17.47072023210556, 6.914526574268423, -10.865768143049323, 187.04609979861422,
};
constexpr double kHfFint[12] = {
    0.20139665422188985, 0.09269969280238262, 0.1529747639858723, -0.2284172808630665,
    0.06984358921207598, -0.026652228823684745, 0.0531681133074655, -0.20804574644707033,
    0.04592984095540162, -0.026147486666288855, 0.04550246443261173, -0.17225237611758917,
};
constexpr double kHfStress[6] = {
    -1.534791320300351, -1.4461260761838763, -1.279031516184721, 0.2781636830062001,
    0.22490975779697378, -0.10114735007139175,
};
constexpr double kHfLe[6] = {
    -0.12895626349335368, -0.10414970908432725, -0.04423772550767391, 0.19478546836382646,
    0.14497281309392704, -0.08062679042062189,
};
constexpr double kHfEvol = 0.126299;
constexpr double kHfKe[144] = {
    2.294051202207549, 1.255601374131022, 1.403372316339982, -1.8242908743549269,
    -0.25374099448560905, -0.48811229596100725, -0.1600271627547858, -1.053226749696636,
    0.10088281686447362, -0.30973316511404186, 0.05136636996857604, -1.0161428370165735,
    1.2556013744235286, 1.703898449089477, 1.125923781623676, -0.8005957818380615,
    -0.07673807027178885, 0.013021837518873355, -0.4375218932832947, -1.461914842021769,
    -0.37759612607865595, -0.01748369895618802, -0.1652455371491959, -0.7613494928499828,
    1.4033723164874508, 1.1259237814713456, 2.005400082265137, -0.9943228754390462,
    0.11388027422826219, -0.29676861209456024, 0.09041113643192795, -0.9320867537160529,
    -0.15326988080029724, -0.4994605771643282, -0.307717302049997, -1.5553615894172752,
    -1.8242908743419626, -0.8005957816808695, -0.9943228753401935, 1.8379844593995578,
    -0.2036536796958894, 0.06078758646093597, -0.08135774440546784, 1.0806619967114586,
    -0.08185359068421617, 0.06766415937866264, -0.07641253502193623, 1.015388879597505,
    -0.25374099471005324, -0.07673807020129556, 0.11388027427930905, -0.20365367983525545,
    0.26252163046677846, -0.003788063741523409, 0.49233800117906423, -0.19740638866181265,
    0.02781042073321552, -0.034943327004858145, 0.011622828329077555, -0.1379026312953092,
    -0.48811229633879455, 0.013021837541358283, -0.29676861211967853, 0.06078758649820828,
    -0.0037880637407131414, 0.24044101603082924, -0.03414020911318527, 0.04887210809812146,
    0.0014057251670629304, 0.4614649186144719, -0.05810588185379675, 0.054921870920976126,
    -0.16002716270779027, -0.4375218935077389, 0.09041113646798486, -0.08135774446542764,
    0.4923380011871669, -0.034140209114400674, 0.24079794887311814, -0.07837896333817768,
    0.004607212743681187, 0.0005869582887560137, 0.0235628553909562, -0.06087814008430109,
    -1.053226749714462, -1.461914841761673, -0.9320867536479903, 1.0806619967422486,
    -0.1974063885273082, 0.048872108077257066, -0.07837896328794107, 1.752931170744502,
    -0.10356177164841575, 0.05094371629580624, -0.09360994000339147, 0.9867764172823499,
    0.10088281694509525, -0.377596126254484, -0.15326988074519904, -0.0818535907348579,
    0.02781042073200012, 0.0014057251670629304, 0.004607212735983644, -0.10356177172052958,
    0.2489772990322766, -0.02363643892029243, 0.4533474769918305, -0.09711314346588938,
    -0.309733165156986, -0.01748369894504684, -0.4994605774689888, 0.06766415942221453,
    -0.03494332700668125, 0.4614649186108257, 0.0005869582885534468, 0.050943716321734805,
    -0.023636438923938633, 0.24148204744601548, 0.001483309661998854, 0.0616320975049902,
    0.05136637000139188, -0.16524553712691356, -0.3077173022549947, -0.07641253506731122,
    0.011622828333939161, -0.05810588185379675, 0.0235628553909562, -0.09360994006092047,
    0.4533474769938562, 0.001483309664429657, 0.24723264882432008, -0.08752429313705797,
    -1.0161428370927388, -0.7613494927576122, -1.5553615893994492, 1.0153888796769113,
    -0.13790263121914403, 0.0549218708966681, -0.060878140054726325, 0.9867764173390686,
    -0.09711314339944743, 0.06163209747055382, -0.0875242930884419, 1.5975528619621884,
};

}  // namespace

TEST(Tet4OperatorRegression, HughesWingetPreservesRecordedResults) {
    Matrix3d F_n;
    F_n << 0.97, 0.04, -0.02,
           0.01, 0.93, 0.03,
          -0.02, 0.01, 0.99;
    Matrix3d F_t;
    F_t << 0.88, 0.12, -0.03,
           0.05, 0.91, 0.07,
          -0.04, 0.06, 0.96;
    std::array<double, 12> u_n{}, u_t{};
    affine_u(kCoords0, F_n, u_n.data());
    affine_u(kCoords0, F_t, u_t.data());

    Component::C3D8LGState state_n;
    state_n.initialized = true;
    state_n.stress[0] = 12.5;
    state_n.stress[1] = -3.25;
    state_n.stress[2] = 4.75;
    state_n.stress[3] = 1.125;
    state_n.stress[4] = -0.625;
    state_n.stress[5] = 2.375;

    const tet4_hw::HughesWingetUpdate update(
        kCoords0, u_n.data(), state_n, 1000.0, 0.3);

    const auto no_tangent = tet4_ul::compute_tet4_ul_element(
        kCoords0, u_t.data(), u_n.data(), update, false);
    ASSERT_TRUE(no_tangent.eval_ok);
    EXPECT_FALSE(no_tangent.tangent_valid);
    expect_array_near(no_tangent.f_int, kHwFint, 12);
    expect_trial_near(no_tangent.trial, kHwStress, kHwLe, kHwEvol);

    const auto with_tangent = tet4_ul::compute_tet4_ul_element(
        kCoords0, u_t.data(), u_n.data(), update, true);
    ASSERT_TRUE(with_tangent.eval_ok);
    EXPECT_TRUE(with_tangent.tangent_valid);
    expect_array_near(with_tangent.f_int, kHwFint, 12);
    expect_array_near(with_tangent.ke, kHwKe, 144, 1.0e-9);
    expect_trial_near(with_tangent.trial, kHwStress, kHwLe, kHwEvol);

    // Large-coordinate case exercises the accepted-configuration FD floor.
    double coords_big[12];
    for (int i = 0; i < 12; ++i) coords_big[i] = kCoords0[i];
    for (int a = 0; a < 4; ++a) {
        coords_big[3 * a] += 1.0e6;
        coords_big[3 * a + 1] += -2.0e6;
        coords_big[3 * a + 2] += 3.0e6;
    }
    const tet4_hw::HughesWingetUpdate update_big(
        coords_big, u_n.data(), state_n, 1000.0, 0.3);
    const auto big = tet4_ul::compute_tet4_ul_element(
        coords_big, u_t.data(), u_n.data(), update_big, true);
    ASSERT_TRUE(big.eval_ok);
    expect_array_near(big.f_int, kHwBigFint, 12, 1.0e-11);
    expect_array_near(big.ke, kHwBigKe, 144, 1.0e-9);
}

TEST(Tet4OperatorRegression, HughesWingetFlipReportsTrialMidpointFailure) {
    Matrix3d F_flip = Matrix3d::Identity();
    F_flip(0, 0) = -1.0;
    F_flip(1, 1) = -1.0;
    std::array<double, 12> u_flip{}, u_zero{};
    affine_u(kCoords0, F_flip, u_flip.data());

    const tet4_hw::HughesWingetUpdate update(
        kCoords0, u_zero.data(), Component::C3D8LGState{}, 1000.0, 0.3);
    const auto result = tet4_ul::compute_tet4_ul_element(
        kCoords0, u_flip.data(), u_zero.data(), update, true);
    EXPECT_FALSE(result.eval_ok);
    EXPECT_TRUE(result.evaluation_failure.failed);
    EXPECT_EQ(result.evaluation_failure.configuration,
              element::Configuration::TrialMidpoint);
    EXPECT_FALSE(result.evaluation_failure.fatal());

    // Rejecting the trial leaves no perturbed state behind: the next valid
    // trial recomputes to the same result.
    Matrix3d F_t;
    F_t << 0.88, 0.12, -0.03,
           0.05, 0.91, 0.07,
          -0.04, 0.06, 0.96;
    std::array<double, 12> u_t{};
    affine_u(kCoords0, F_t, u_t.data());
    const auto good1 = tet4_ul::compute_tet4_ul_element(
        kCoords0, u_t.data(), u_zero.data(), update, true);
    const auto good2 = tet4_ul::compute_tet4_ul_element(
        kCoords0, u_t.data(), u_zero.data(), update, true);
    ASSERT_TRUE(good1.eval_ok);
    ASSERT_TRUE(good2.eval_ok);
    expect_array_near(good1.f_int, good2.f_int, 12, 0.0);
    expect_array_near(good1.ke, good2.ke, 144, 0.0);
}

TEST(Tet4OperatorRegression, TotalLagrangeHyperfoamPreservesRecordedResults) {
    Matrix3d F_t;
    F_t << 0.88, 0.12, -0.03,
           0.05, 0.91, 0.07,
          -0.04, 0.06, 0.96;
    std::array<double, 12> u_t{};
    affine_u(kCoords0, F_t, u_t.data());
    const auto params = hyperfoam_params();
    const tet4_hyperfoam::HyperfoamMaterial model(params);

    const auto no_tangent = tet4_tl::compute_tet4_tl_element(
        kCoords0, u_t.data(), model, false);
    ASSERT_TRUE(no_tangent.eval_ok);
    EXPECT_FALSE(no_tangent.tangent_valid);
    expect_array_near(no_tangent.f_int, kHfFint, 12, 1.0e-12);
    expect_trial_near(no_tangent.trial, kHfStress, kHfLe, kHfEvol);

    const auto with_tangent = tet4_tl::compute_tet4_tl_element(
        kCoords0, u_t.data(), model, true);
    ASSERT_TRUE(with_tangent.eval_ok);
    EXPECT_TRUE(with_tangent.tangent_valid);
    expect_array_near(with_tangent.f_int, kHfFint, 12, 1.0e-12);
    expect_array_near(with_tangent.ke, kHfKe, 144, 1.0e-9);
    expect_trial_near(with_tangent.trial, kHfStress, kHfLe, kHfEvol);
}

TEST(Tet4OperatorRegression, TotalLagrangeFlipHasZeroStressWithoutMidpointCheck) {
    Matrix3d F_flip = Matrix3d::Identity();
    F_flip(0, 0) = -1.0;
    F_flip(1, 1) = -1.0;
    std::array<double, 12> u_flip{};
    affine_u(kCoords0, F_flip, u_flip.data());
    const auto params = hyperfoam_params();
    const tet4_hyperfoam::HyperfoamMaterial model(params);

    const auto result = tet4_tl::compute_tet4_tl_element(
        kCoords0, u_flip.data(), model, false);
    ASSERT_TRUE(result.eval_ok);
    for (int c = 0; c < 6; ++c) EXPECT_NEAR(result.trial.stress[c], 0.0, 1.0e-14);
    for (int i = 0; i < 12; ++i) EXPECT_NEAR(result.f_int[i], 0.0, 1.0e-14);
}

TEST(Tet4OperatorRegression, TotalLagrangeNonPositiveVolumeFailsAsMaterialEndpoint) {
    Matrix3d F_bad = Matrix3d::Identity();
    F_bad(0, 0) = -1.0;
    std::array<double, 12> u_bad{};
    affine_u(kCoords0, F_bad, u_bad.data());
    const auto params = hyperfoam_params();
    const tet4_hyperfoam::HyperfoamMaterial model(params);

    const auto result = tet4_tl::compute_tet4_tl_element(
        kCoords0, u_bad.data(), model, true);
    EXPECT_FALSE(result.eval_ok);
    EXPECT_TRUE(result.evaluation_failure.failed);
    EXPECT_EQ(result.evaluation_failure.kind,
              element::ElementFailureKind::Material);
    EXPECT_EQ(result.evaluation_failure.configuration,
              element::Configuration::TrialEndpoint);
    EXPECT_FALSE(result.evaluation_failure.fatal());
}

TEST(Tet4OperatorRegression, UlAndTlInternalForcesAgreeForSameStress) {
    // Compression + shear + rigid rotation.
    Matrix3d F0;
    F0 << 0.80, 0.20, -0.05,
          0.05, 0.90, 0.12,
          0.02, -0.04, 1.05;
    const Matrix3d R = Eigen::AngleAxisd(
        0.7, Vector3d(0.3, 0.5, 0.8).normalized()).toRotationMatrix();
    const Matrix3d F = R * F0;

    std::array<double, 12> u{};
    affine_u(kNonOrthoCoords0, F, u.data());
    double x_end[12];
    for (int i = 0; i < 12; ++i) x_end[i] = kNonOrthoCoords0[i] + u[i];

    // Independent node-coordinate gradients.
    double grad_ref[4][3], grad_cur[4][3];
    double v0 = 0.0, v = 0.0;
    independent_gradients(kNonOrthoCoords0, grad_ref, &v0);
    independent_gradients(x_end, grad_cur, &v);

    tet4_lg::ReferenceConfiguration ref;
    tet4_lg::CurrentConfiguration cur;
    element::ElementFailure failure;
    ASSERT_TRUE(tet4_lg::build_reference_configuration(
        kNonOrthoCoords0, &ref, &failure));
    ASSERT_TRUE(tet4_lg::build_current_configuration(x_end, &cur, &failure));
    EXPECT_NEAR(ref.volume, v0, 1.0e-14);
    EXPECT_NEAR(cur.volume, v, 1.0e-14);
    for (int a = 0; a < 4; ++a) {
        for (int d = 0; d < 3; ++d) {
            EXPECT_NEAR(ref.grad[a][d], grad_ref[a][d], 1.0e-13);
            EXPECT_NEAR(cur.grad[a][d], grad_cur[a][d], 1.0e-13);
        }
    }

    // Same Hyperfoam material point supplies sigma to UL and P to TL.
    const auto params = hyperfoam_params();
    const auto mat = hyperfoam_mat::evaluate(F, params.terms);
    ASSERT_TRUE(mat.ok);

    double f_ul[12] = {};
    double f_tl[12] = {};
    tet4_ul::compute_internal_force(cur, mat.sigma, f_ul);
    tet4_tl::compute_internal_force(ref, mat.P, f_tl);

    for (int i = 0; i < 12; ++i) {
        const double scale = std::max(1.0, std::abs(f_ul[i]));
        EXPECT_NEAR(f_ul[i], f_tl[i], 1.0e-12 * scale) << "dof " << i;
    }

    // Equilibrium: zero resultant force and moment about the current config.
    Vector3d sum_f = Vector3d::Zero();
    Vector3d sum_m = Vector3d::Zero();
    for (int a = 0; a < 4; ++a) {
        const Vector3d fa(f_ul[3 * a], f_ul[3 * a + 1], f_ul[3 * a + 2]);
        sum_f += fa;
        const Vector3d x(x_end[3 * a], x_end[3 * a + 1], x_end[3 * a + 2]);
        sum_m += x.cross(fa);
    }
    EXPECT_LT(sum_f.norm(), 1.0e-13);
    EXPECT_LT(sum_m.norm(), 1.0e-13);
}
