// tests/element/element_geometry_check_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// Unified anti-inversion geometry check: single-point Jacobian criterion,
// element-declared sampling points, corner counterexample and unit scaling.

#include <gtest/gtest.h>

#include <array>
#include <vector>

#include "element/ElementFailure.h"
#include "element/ElementGeometryCheck.h"
#include "element/c3d6/C3D6Geometry.h"
#include "element/hex20/Hex20Geometry.h"
#include "element/hex8/Hex8Geometry.h"
#include "element/tet10/Tet10Geometry.h"
#include "element/tet4/Tet4Geometry.h"

namespace {

using element::geometry_check::FailureKind;
using element::geometry_check::GeometrySpec;
using element::geometry_check::check_element;
using element::geometry_check::check_jacobian;

// Abaqus Hex8 node ordering on [-L/2, L/2]^3, node-major 3 doubles.
std::array<double, 24> hex_cube(double L = 1.0) {
    const double signs[8][3] = {
        {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
        {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};
    std::array<double, 24> x{};
    for (int a = 0; a < 8; ++a)
        for (int i = 0; i < 3; ++i)
            x[static_cast<size_t>(3 * a + i)] = 0.5 * L * signs[a][i];
    return x;
}

std::array<double, 12> tet4_unit(double L = 1.0) {
    const double base[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    std::array<double, 12> x{};
    for (int a = 0; a < 4; ++a)
        for (int i = 0; i < 3; ++i)
            x[static_cast<size_t>(3 * a + i)] = L * base[a][i];
    return x;
}

std::array<double, 18> wedge6_unit(double L = 1.0) {
    const double base[6][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
                               {0, 0, 1}, {1, 0, 1}, {0, 1, 1}};
    std::array<double, 18> x{};
    for (int a = 0; a < 6; ++a)
        for (int i = 0; i < 3; ++i)
            x[static_cast<size_t>(3 * a + i)] = L * base[a][i];
    return x;
}

std::array<double, 30> tet10_unit(double L = 1.0) {
    const double base[10][3] = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
        {0.5, 0, 0}, {0.5, 0.5, 0}, {0, 0.5, 0},
        {0, 0, 0.5}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    std::array<double, 30> x{};
    for (int a = 0; a < 10; ++a)
        for (int i = 0; i < 3; ++i)
            x[static_cast<size_t>(3 * a + i)] = L * base[a][i];
    return x;
}

std::array<double, 60> hex20_unit(double L = 1.0) {
    const double base[20][3] = {
        {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
        {0.5, 0, 0}, {1, 0.5, 0}, {0.5, 1, 0}, {0, 0.5, 0},
        {0.5, 0, 1}, {1, 0.5, 1}, {0.5, 1, 1}, {0, 0.5, 1},
        {0, 0, 0.5}, {1, 0, 0.5}, {1, 1, 0.5}, {0, 1, 0.5}};
    std::array<double, 60> x{};
    for (int a = 0; a < 20; ++a)
        for (int i = 0; i < 3; ++i)
            x[static_cast<size_t>(3 * a + i)] = L * base[a][i];
    return x;
}

double sample_det(const GeometrySpec& spec, const double* coords,
                  const element::geometry_check::SamplePoint& sample) {
    std::array<double, 20> dxi{}, deta{}, dzeta{};
    spec.shape_derivatives(sample.xi, sample.eta, sample.zeta,
                           dxi.data(), deta.data(), dzeta.data());
    Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
    for (int a = 0; a < spec.node_count; ++a) {
        const Eigen::Vector3d p(coords[3 * a], coords[3 * a + 1], coords[3 * a + 2]);
        J.col(0) += p * dxi[static_cast<size_t>(a)];
        J.col(1) += p * deta[static_cast<size_t>(a)];
        J.col(2) += p * dzeta[static_cast<size_t>(a)];
    }
    return J.determinant();
}

}  // namespace

// Corner counterexample from the design note: move cube vertex (1,1,1) to
// (1,1,-0.2). Center and all eight 2x2x2 Gauss points stay positive; corner 7
// is inverted. The declared sampling set must catch it.
TEST(ElementGeometryCheck, Hex8CornerCounterexampleIsRejected) {
    const auto& spec = element::hex8::geometry_spec();
    // Centered unit cube: (1,1,1) in [0,1]^3 is node 7 at z=+0.5 -> z=-0.7.
    auto coords = hex_cube(1.0);
    coords[3 * 6 + 2] = -0.7;

    for (int s = 0; s < 9; ++s) {
        EXPECT_GT(sample_det(spec, coords.data(), spec.samples[s]), 0.0) << s;
    }
    // Both r=s=1 corners (zeta=-1 and zeta=+1) are inverted; the declaration
    // visits corner 3 first.
    EXPECT_LT(sample_det(spec, coords.data(), spec.samples[11]), 0.0);
    EXPECT_LT(sample_det(spec, coords.data(), spec.samples[15]), 0.0);

    const auto result = check_element(spec, coords.data());
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(result.kind, FailureKind::Reversed);
    ASSERT_NE(result.point_label, nullptr);
    EXPECT_STREQ(result.point_label, "corner 3");
    EXPECT_DOUBLE_EQ(result.xi, 1.0);
    EXPECT_DOUBLE_EQ(result.eta, 1.0);
    EXPECT_DOUBLE_EQ(result.zeta, -1.0);
}

TEST(ElementGeometryCheck, ReversedConnectionsAreRejected) {
    auto hex = hex_cube(1.0);
    constexpr int perm[8] = {0, 3, 2, 1, 4, 7, 6, 5};
    std::array<double, 24> swapped{};
    for (int a = 0; a < 8; ++a)
        for (int i = 0; i < 3; ++i)
            swapped[static_cast<size_t>(3 * a + i)] =
                hex[static_cast<size_t>(3 * perm[a] + i)];
    const auto hex_result = check_element(element::hex8::geometry_spec(), swapped.data());
    EXPECT_FALSE(hex_result.ok);
    EXPECT_EQ(hex_result.kind, FailureKind::Reversed);

    auto tet = tet4_unit();
    std::swap(tet[3 * 1 + 0], tet[3 * 2 + 0]);
    std::swap(tet[3 * 1 + 1], tet[3 * 2 + 1]);
    std::swap(tet[3 * 1 + 2], tet[3 * 2 + 2]);
    const auto tet_result = check_element(element::tet4::geometry_spec(), tet.data());
    EXPECT_FALSE(tet_result.ok);
    EXPECT_EQ(tet_result.kind, FailureKind::Reversed);
}

TEST(ElementGeometryCheck, ZeroVolumeAndZeroScaleAreRejected) {
    auto flat = hex_cube(1.0);
    for (int a = 0; a < 8; ++a) flat[static_cast<size_t>(3 * a + 2)] = 0.0;
    const auto flat_result = check_element(element::hex8::geometry_spec(), flat.data());
    EXPECT_FALSE(flat_result.ok);
    EXPECT_EQ(flat_result.kind, FailureKind::Degenerate);

    std::array<double, 24> collapsed{};
    const auto collapsed_result =
        check_element(element::hex8::geometry_spec(), collapsed.data());
    EXPECT_FALSE(collapsed_result.ok);
    EXPECT_EQ(collapsed_result.kind, FailureKind::Degenerate);
    ASSERT_NE(collapsed_result.point_label, nullptr);
    EXPECT_STREQ(collapsed_result.point_label, "element characteristic scale");

    auto wedge = wedge6_unit(1.0);
    for (int a = 3; a < 6; ++a) wedge[static_cast<size_t>(3 * a + 2)] = 0.0;
    const auto wedge_result = check_element(element::wedge6::geometry_spec(), wedge.data());
    EXPECT_FALSE(wedge_result.ok);
    EXPECT_EQ(wedge_result.kind, FailureKind::Degenerate);
}

TEST(ElementGeometryCheck, NormalElementsSurviveUnitScaling) {
    for (double scale : {1.0e-5, 1.0, 1.0e5}) {
        SCOPED_TRACE(scale);
        const auto hex = hex_cube(scale);
        const auto tet4 = tet4_unit(scale);
        const auto wedge = wedge6_unit(scale);
        const auto tet10 = tet10_unit(scale);
        const auto hex20 = hex20_unit(scale);
        EXPECT_TRUE(check_element(element::hex8::geometry_spec(), hex.data()).ok);
        EXPECT_TRUE(check_element(element::tet4::geometry_spec(), tet4.data()).ok);
        EXPECT_TRUE(check_element(element::wedge6::geometry_spec(), wedge.data()).ok);
        EXPECT_TRUE(check_element(element::tet10::geometry_spec(), tet10.data()).ok);
        EXPECT_TRUE(check_element(element::hex20::geometry_spec(), hex20.data()).ok);
    }
}

TEST(ElementGeometryCheck, QuadraticMidsideOnlyDistortionIsRejected) {
    auto tet10 = tet10_unit(1.0);
    // Move midside node 5 (mid 1-2) far past corner 1; corners unchanged.
    tet10[3 * 4 + 0] = -2.0;
    const auto tet_result =
        check_element(element::tet10::geometry_spec(), tet10.data());
    EXPECT_FALSE(tet_result.ok);

    auto hex20 = hex20_unit(1.0);
    // Move midside node 9 (mid 1-2) far past corner 1; corners unchanged.
    hex20[3 * 8 + 0] = -2.0;
    const auto hex_result =
        check_element(element::hex20::geometry_spec(), hex20.data());
    EXPECT_FALSE(hex_result.ok);
}

TEST(ElementGeometryCheck, RelativeHadamardCriterionIsUnitInvariant) {
    // Positive detJ but near-collinear Jacobian columns: rejected as near-singular.
    auto hex = hex_cube(1.0);
    for (int a = 0; a < 8; ++a) {
        hex[static_cast<size_t>(3 * a + 0)] += 1.0e13 * hex[static_cast<size_t>(3 * a + 1)];
    }
    const auto result = check_element(element::hex8::geometry_spec(), hex.data());
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(result.kind, FailureKind::NearSingular);

    Eigen::Matrix3d J;
    J << 1.0, 0.0, 0.0,
         1.0e13, 1.0, 0.0,
         0.0, 0.0, 1.0;
    EXPECT_FALSE(check_jacobian(J).ok);
    // A very thin but orthogonal brick has ratio 1 and is accepted.
    Eigen::Matrix3d thin = Eigen::Matrix3d::Zero();
    thin(0, 0) = 1.0e6;
    thin(1, 1) = 1.0e-6;
    thin(2, 2) = 1.0e-6;
    EXPECT_TRUE(check_jacobian(thin).ok);
}

TEST(ElementGeometryCheck, DeclarationsBeyondMaxGeometryNodesAreUnsupported) {
    const auto& hex = element::hex8::geometry_spec();
    const int too_many_nodes = element::geometry_check::kMaxGeometryNodes + 1;
    const GeometrySpec too_many{"too many nodes", too_many_nodes,
                                hex.samples, hex.sample_count,
                                hex.shape_derivatives};
    std::vector<double> raw(static_cast<size_t>(3 * too_many_nodes), 0.0);
    const auto raw_result = check_element(too_many, raw.data());
    EXPECT_FALSE(raw_result.ok);
    EXPECT_EQ(raw_result.kind, FailureKind::Unsupported);
    EXPECT_STREQ(raw_result.point_label, "too many nodes");

    std::vector<Eigen::Vector3d> coords(
        static_cast<size_t>(too_many_nodes), Eigen::Vector3d::Zero());
    const auto vec_result = check_element(too_many, coords);
    EXPECT_FALSE(vec_result.ok);
    EXPECT_EQ(vec_result.kind, FailureKind::Unsupported);
    EXPECT_STREQ(vec_result.point_label, "too many nodes");
}

TEST(ElementGeometryCheck, DiagnosticsReportNormalizedPhysicalAndRelativeDetJ) {
    auto coords = hex_cube(2.0);
    coords[3 * 6 + 2] = -1.4;  // scaled version of the corner counterexample
    const auto result = check_element(element::hex8::geometry_spec(), coords.data());
    ASSERT_FALSE(result.ok);
    const std::string text = element::geometry_check::describe_check_failure(result);
    const auto value_after = [&](const char* key) {
        const size_t pos = text.find(key);
        EXPECT_NE(pos, std::string::npos) << key << " missing in: " << text;
        return std::stod(text.substr(pos + std::string(key).size()));
    };
    const double normalized = value_after("normalized_detJ=");
    const double physical = value_after("physical_detJ=");
    const double relative = value_after("relative_detJ=");
    EXPECT_NEAR(normalized, result.det, 1.0e-6 * std::abs(result.det));
    const double physical_expected =
        result.det * result.scale * result.scale * result.scale;
    EXPECT_NEAR(physical, physical_expected,
                1.0e-4 * std::max(1.0, std::abs(physical_expected)));
    EXPECT_NEAR(relative, result.det_ratio,
                1.0e-5 * std::max(1.0, std::abs(result.det_ratio)));

    // The normalized value is scale invariant; physical detJ scales with L^3.
    auto coords_unit = hex_cube(1.0);
    coords_unit[3 * 6 + 2] = -0.7;
    const auto unit_result =
        check_element(element::hex8::geometry_spec(), coords_unit.data());
    ASSERT_FALSE(unit_result.ok);
    EXPECT_NEAR(result.det, unit_result.det,
                1.0e-12 * std::abs(unit_result.det));
    EXPECT_NEAR(result.det * result.scale * result.scale * result.scale,
                8.0 * unit_result.det * unit_result.scale * unit_result.scale
                    * unit_result.scale,
                1.0e-12 * std::abs(result.det * result.scale * result.scale
                                   * result.scale));
}

TEST(ElementFailure, ConfigurationMapsToDisposition) {
    using element::Configuration;
    using element::disposition_for;
    EXPECT_EQ(disposition_for(Configuration::Reference), element::FailureDisposition::Fatal);
    EXPECT_EQ(disposition_for(Configuration::AcceptedStart), element::FailureDisposition::Fatal);
    EXPECT_EQ(disposition_for(Configuration::TrialMidpoint), element::FailureDisposition::Retryable);
    EXPECT_EQ(disposition_for(Configuration::TrialEndpoint), element::FailureDisposition::Retryable);

    const element::ElementFailure formula = element::make_formula_failure(
        element::ElementFailureKind::Condensation, Configuration::TrialEndpoint,
        "condensation did not converge");
    EXPECT_TRUE(formula.failed);
    EXPECT_FALSE(formula.fatal());
    EXPECT_EQ(formula.kind, element::ElementFailureKind::Condensation);
    EXPECT_EQ(element::describe_failure(formula),
              "trial endpoint: condensation did not converge");

    const element::ElementFailure reference = element::make_formula_failure(
        element::ElementFailureKind::Kinematics, Configuration::Reference,
        "reference kinematics invalid");
    EXPECT_TRUE(reference.fatal());
    EXPECT_STREQ(element::element_failure_kind_text(reference.kind), "kinematics");
}
