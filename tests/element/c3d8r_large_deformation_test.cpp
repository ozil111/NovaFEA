#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>

#include "c3d8r_t05_abtdb_fixture.h"
#include "c3d8r_t05_lbricd_fixture.h"
#include "element/c3d8r/C3D8RLargeDeformation.h"

namespace {
using Vec24 = Eigen::Matrix<double, 24, 1>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat83 = Eigen::Matrix<double, 8, 3>;
using Matrix3d = Eigen::Matrix3d;

constexpr std::array<int, 24> signs = {
    -1,-1,-1, 1,-1,-1, 1,1,-1, -1,1,-1,
    -1,-1,1, 1,-1,1, 1,1,1, -1,1,1};

Mat83 coordinates(const Vec24& values) {
    Mat83 result;
    for (int node = 0; node < 8; ++node)
        result.row(node) = values.segment<3>(3 * node).transpose();
    return result;
}

Matrix3d center_jacobian(const Mat83& x) {
    Matrix3d jacobian = Matrix3d::Zero();
    for (int node = 0; node < 8; ++node) {
        const double sx = signs[3 * node];
        const double sy = signs[3 * node + 1];
        const double sz = signs[3 * node + 2];
        jacobian.col(0) += sx * x.row(node).transpose();
        jacobian.col(1) += sy * x.row(node).transpose();
        jacobian.col(2) += sz * x.row(node).transpose();
    }
    return jacobian / 8.0;
}

double integrated_volume(const Mat83& x) {
    double volume = 0.0;
    const double g = 1.0 / std::sqrt(3.0);
    for (int corner = 0; corner < 8; ++corner) {
        const double xi = g * signs[3 * corner];
        const double eta = g * signs[3 * corner + 1];
        const double zeta = g * signs[3 * corner + 2];
        Matrix3d jacobian = Matrix3d::Zero();
        for (int node = 0; node < 8; ++node) {
            const double sx = signs[3 * node];
            const double sy = signs[3 * node + 1];
            const double sz = signs[3 * node + 2];
            jacobian.col(0) += sx * (1 + eta * sy) * (1 + zeta * sz) * x.row(node).transpose();
            jacobian.col(1) += sy * (1 + xi * sx) * (1 + zeta * sz) * x.row(node).transpose();
            jacobian.col(2) += sz * (1 + xi * sx) * (1 + eta * sy) * x.row(node).transpose();
        }
        volume += jacobian.determinant() / 512.0;
    }
    return volume;
}

Vec6 expected_log_strain(const Vec24& x0, const Vec24& x1) {
    const Matrix3d reference = center_jacobian(coordinates(x0));
    const Matrix3d current = center_jacobian(coordinates(x1));
    const Matrix3d deformation = current * reference.inverse();
    const Eigen::SelfAdjointEigenSolver<Matrix3d> eigen(deformation * deformation.transpose());
    const Matrix3d le = eigen.eigenvectors()
        * (0.5 * eigen.eigenvalues().array().log()).matrix().asDiagonal()
        * eigen.eigenvectors().transpose();
    const double volume_ratio = integrated_volume(coordinates(x1))
        / integrated_volume(coordinates(x0));
    const double correction = (std::log(volume_ratio) - std::log(deformation.determinant())) / 3.0;
    Vec6 result;
    result << le(0, 0) + correction, le(1, 1) + correction, le(2, 2) + correction,
              2.0 * le(0, 1), 2.0 * le(1, 2), 2.0 * le(0, 2);
    return result;
}

Vec24 distorted_reference() {
    Vec24 x0;
    for (int node = 0; node < 8; ++node)
        x0.segment<3>(3 * node) = Eigen::Vector3d(
            signs[3 * node] > 0 ? 1.0 : 0.0,
            signs[3 * node + 1] > 0 ? 1.4 : 0.0,
            signs[3 * node + 2] > 0 ? 1.2 : 0.0);
    x0[3 * 6] += 0.18;
    x0[3 * 7 + 2] -= 0.12;
    return x0;
}

Vec6 evaluate_le(const Vec24& x0, const Vec24& x1) {
    const Vec24 zero = Vec24::Zero();
    const Vec24 displacement = x1 - x0;
    const Component::C3D8LGState initial;
    const auto result = c3d8r_lg::compute_c3d8r_lg_element(
        x0.data(), displacement.data(), zero.data(), initial, 210000.0, 0.3, 0, false);
    EXPECT_TRUE(result.geom_ok);
    Vec6 le;
    for (int component = 0; component < 6; ++component)
        le(component) = result.trial.le_strain[component];
    return le;
}

void expect_t05_tangent_matches(
    const double (&actual)[24 * 24],
    const std::array<double, 300>& expected_packed,
    const char* abaqus_path) {
    constexpr int dof_count = t05_lbricd_fixture::dof_count;
    // Native replays agree at roundoff scale. Leave room for numerical variation
    // in the production evaluation while bounding every entry, including zeros.
    constexpr double absolute_tolerance = 1.0e-5;
    double max_error = 0.0;
    int worst_row = 0;
    int worst_col = 0;
    const auto expected_at = [&](int row, int col) {
        const int packed_row = std::max(row, col);
        return expected_packed[packed_row * (packed_row + 1) / 2 + std::min(row, col)];
    };

    for (int row = 0; row < dof_count; ++row) {
        for (int col = 0; col < dof_count; ++col) {
            const double value = actual[row * dof_count + col];
            ASSERT_TRUE(std::isfinite(value)) << "local DOFs " << row + 1 << ", " << col + 1;
            const double error = std::abs(value - expected_at(row, col));
            if (error > max_error) {
                max_error = error;
                worst_row = row;
                worst_col = col;
            }
        }
    }

    EXPECT_LE(max_error, absolute_tolerance)
        << "local DOFs " << worst_row + 1 << ", " << worst_col + 1
        << ", Abaqus " << abaqus_path << ": " << expected_at(worst_row, worst_col)
        << ", NovaFea: " << actual[worst_row * dof_count + worst_col];
}
}  // namespace

TEST(C3D8RLargeDeformation, LogarithmicStrainTraceUsesIntegratedVolumeOnDistortedHex) {
    const Vec24 x0 = distorted_reference();
    Vec24 x1 = x0;
    for (int node = 0; node < 8; ++node) {
        const Eigen::Vector3d x = x0.segment<3>(3 * node);
        x1.segment<3>(3 * node) += Eigen::Vector3d(
            0.04 + 0.03 * x.y() - 0.02 * x.z(),
            -0.02 + 0.01 * x.x() + 0.04 * x.z(),
            0.03 - 0.02 * x.x() + 0.01 * x.y());
    }
    x1[3 * 5 + 2] += 0.08;
    x1[3 * 6] -= 0.05;
    x1[3 * 7 + 1] += 0.04;

    const Vec6 actual = evaluate_le(x0, x1);
    const Vec6 expected = expected_log_strain(x0, x1);
    EXPECT_LT((actual - expected).cwiseAbs().maxCoeff(), 1.0e-12)
        << "actual: " << actual.transpose() << "\nexpected: " << expected.transpose();
}

TEST(C3D8RLargeDeformation, AffineDeformationKeepsCenterLogarithmicStrainOnDistortedHex) {
    const Vec24 x0 = distorted_reference();
    Matrix3d deformation;
    deformation << 1.03, 0.04, -0.02,
                   0.01, 0.98, 0.03,
                  -0.01, 0.02, 1.02;
    Vec24 x1;
    for (int node = 0; node < 8; ++node)
        x1.segment<3>(3 * node) = deformation * x0.segment<3>(3 * node);

    const Matrix3d measured = center_jacobian(coordinates(x1))
        * center_jacobian(coordinates(x0)).inverse();
    EXPECT_LT((measured - deformation).cwiseAbs().maxCoeff(), 1.0e-12)
        << "deformation gradient: " << measured;
    const Vec6 actual = evaluate_le(x0, x1);
    const Vec6 expected = expected_log_strain(x0, x1);
    EXPECT_LT((actual - expected).cwiseAbs().maxCoeff(), 1.0e-12)
        << "actual: " << actual.transpose() << "\nexpected: " << expected.transpose();
}

TEST(C3D8RLargeDeformation, T05MeanGeometryMatchesAbaqusLbricd) {
    constexpr int dof_count = t05_lbricd_fixture::dof_count;
    const std::array<double, dof_count> accepted_displacement{};
    const Component::C3D8LGState initial;

    for (const auto& element : t05_lbricd_fixture::elements) {
        SCOPED_TRACE(::testing::Message() << "T05 element " << element.label);
        const auto result = c3d8r_lg::compute_c3d8r_lg_element(
            element.coordinates.data(), element.trial_displacement.data(),
            accepted_displacement.data(), initial, 21000000.0, 0.3, 1, true);
        ASSERT_TRUE(result.geom_ok);
        ASSERT_TRUE(result.tangent_valid);
        ASSERT_TRUE(result.mean_split_valid);

        expect_t05_tangent_matches(result.ke_mean_geometry, element.geometry_tangent, "lbricd");
    }
}

TEST(C3D8RLargeDeformation, T05MeanStressMatchesAbaqusAbtdb) {
    const auto& elements = t05_lbricd_fixture::elements;
    const auto& references = t05_abtdb_fixture::references;
    static_assert(std::size(elements) == std::size(references));
    const std::array<double, t05_abtdb_fixture::dof_count> accepted_displacement{};
    const Component::C3D8LGState initial;

    for (std::size_t index = 0; index < std::size(elements); ++index) {
        const auto& element = elements[index];
        const auto& reference = references[index];
        SCOPED_TRACE(::testing::Message() << "T05 element " << element.label);
        ASSERT_EQ(element.label, reference.label);
        const auto result = c3d8r_lg::compute_c3d8r_lg_element(
            element.coordinates.data(), element.trial_displacement.data(),
            accepted_displacement.data(), initial, 21000000.0, 0.3, 1, true);
        ASSERT_TRUE(result.geom_ok);
        ASSERT_TRUE(result.tangent_valid);
        ASSERT_TRUE(result.mean_split_valid);

        expect_t05_tangent_matches(result.ke_mean_stress, reference.stress_tangent, "abtdb");
    }
}
