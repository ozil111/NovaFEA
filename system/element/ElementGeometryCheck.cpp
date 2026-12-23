// system/element/ElementGeometryCheck.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "ElementGeometryCheck.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace element::geometry_check {

const char* failure_kind_text(FailureKind kind) {
    switch (kind) {
        case FailureKind::None: return "valid";
        case FailureKind::NonFinite: return "non-finite coordinate/Jacobian/determinant";
        case FailureKind::Reversed: return "inverted element (detJ < 0)";
        case FailureKind::Degenerate: return "degenerate element (detJ = 0 or zero element scale)";
        case FailureKind::NearSingular:
            return "near-singular Jacobian (detJ < 1e-12 * ||J1|| ||J2|| ||J3||)";
        case FailureKind::Unsupported: return "unsupported element geometry";
    }
    return "invalid geometry";
}

PointCheck check_jacobian(const Eigen::Matrix3d& J) {
    PointCheck out;
    if (!J.allFinite()) {
        out.ok = false;
        out.kind = FailureKind::NonFinite;
        return out;
    }
    out.det = J.determinant();
    if (!std::isfinite(out.det)) {
        out.ok = false;
        out.kind = FailureKind::NonFinite;
        return out;
    }
    const double n0 = J.col(0).norm();
    const double n1 = J.col(1).norm();
    const double n2 = J.col(2).norm();
    if (!std::isfinite(n0) || !std::isfinite(n1) || !std::isfinite(n2)) {
        out.ok = false;
        out.kind = FailureKind::NonFinite;
        return out;
    }
    const double hadamard = n0 * n1 * n2;
    if (!std::isfinite(hadamard)) {
        out.ok = false;
        out.kind = FailureKind::NonFinite;
        return out;
    }
    out.det_ratio = hadamard > 0.0 ? out.det / hadamard : 0.0;
    if (out.det < 0.0) {
        out.ok = false;
        out.kind = FailureKind::Reversed;
        return out;
    }
    if (out.det == 0.0) {
        out.ok = false;
        out.kind = FailureKind::Degenerate;
        return out;
    }
    if (!(n0 > 0.0) || !(n1 > 0.0) || !(n2 > 0.0)) {
        out.ok = false;
        out.kind = FailureKind::Degenerate;
        return out;
    }
    if (out.det < kMinRelDet * hadamard) {
        out.ok = false;
        out.kind = FailureKind::NearSingular;
        return out;
    }
    return out;
}

GeometryCheckResult check_element(const GeometrySpec& spec,
                                  const double* node_major_coordinates) {
    GeometryCheckResult result;
    if (spec.node_count <= 0 || spec.node_count > kMaxGeometryNodes ||
        node_major_coordinates == nullptr ||
        spec.samples == nullptr || spec.sample_count <= 0 ||
        spec.shape_derivatives == nullptr) {
        result.ok = false;
        result.kind = FailureKind::Unsupported;
        result.point_label = spec.name != nullptr ? spec.name : "element geometry";
        return result;
    }

    const Eigen::Vector3d origin(node_major_coordinates[0],
                                 node_major_coordinates[1],
                                 node_major_coordinates[2]);
    if (!origin.allFinite()) {
        result.ok = false;
        result.kind = FailureKind::NonFinite;
        result.point_label = "element coordinates";
        return result;
    }

    std::array<Eigen::Vector3d, kMaxGeometryNodes> centered{};
    double scale = 0.0;
    for (int a = 0; a < spec.node_count; ++a) {
        const Eigen::Vector3d p(node_major_coordinates[3 * a + 0],
                                node_major_coordinates[3 * a + 1],
                                node_major_coordinates[3 * a + 2]);
        if (!p.allFinite()) {
            result.ok = false;
            result.kind = FailureKind::NonFinite;
            result.point_label = "element coordinates";
            return result;
        }
        const Eigen::Vector3d d = p - origin;
        if (!d.allFinite()) {
            result.ok = false;
            result.kind = FailureKind::NonFinite;
            result.point_label = "element coordinates";
            return result;
        }
        centered[static_cast<size_t>(a)] = d;
        scale = std::max(scale, d.norm());
    }
    if (!std::isfinite(scale)) {
        result.ok = false;
        result.kind = FailureKind::NonFinite;
        result.point_label = "element characteristic scale";
        return result;
    }
    if (!(scale > 0.0)) {
        result.ok = false;
        result.kind = FailureKind::Degenerate;
        result.point_label = "element characteristic scale";
        result.scale = scale;
        return result;
    }
    result.scale = scale;
    for (int a = 0; a < spec.node_count; ++a) {
        centered[static_cast<size_t>(a)] /= scale;
    }

    std::array<double, kMaxGeometryNodes> dNdxi{};
    std::array<double, kMaxGeometryNodes> dNdeta{};
    std::array<double, kMaxGeometryNodes> dNdzeta{};
    for (int s = 0; s < spec.sample_count; ++s) {
        const SamplePoint& sample = spec.samples[s];
        spec.shape_derivatives(sample.xi, sample.eta, sample.zeta,
                               dNdxi.data(), dNdeta.data(), dNdzeta.data());
        Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
        for (int a = 0; a < spec.node_count; ++a) {
            const Eigen::Vector3d& p = centered[static_cast<size_t>(a)];
            J(0, 0) += p.x() * dNdxi[a];
            J(0, 1) += p.x() * dNdeta[a];
            J(0, 2) += p.x() * dNdzeta[a];
            J(1, 0) += p.y() * dNdxi[a];
            J(1, 1) += p.y() * dNdeta[a];
            J(1, 2) += p.y() * dNdzeta[a];
            J(2, 0) += p.z() * dNdxi[a];
            J(2, 1) += p.z() * dNdeta[a];
            J(2, 2) += p.z() * dNdzeta[a];
        }
        const PointCheck pc = check_jacobian(J);
        if (!pc.ok) {
            result.ok = false;
            result.kind = pc.kind;
            result.sample_index = s;
            result.point_label = sample.label;
            result.xi = sample.xi;
            result.eta = sample.eta;
            result.zeta = sample.zeta;
            result.det = pc.det;
            result.det_ratio = pc.det_ratio;
            return result;
        }
    }
    result.ok = true;
    return result;
}

GeometryCheckResult check_element(const GeometrySpec& spec,
                                  const std::vector<Eigen::Vector3d>& coordinates) {
    GeometryCheckResult result;
    if (spec.node_count <= 0 || spec.node_count > kMaxGeometryNodes ||
        static_cast<int>(coordinates.size()) != spec.node_count) {
        result.ok = false;
        result.kind = FailureKind::Unsupported;
        result.point_label = spec.name != nullptr ? spec.name : "element geometry";
        return result;
    }
    std::array<double, 3 * kMaxGeometryNodes> raw{};
    for (int a = 0; a < spec.node_count; ++a) {
        raw[static_cast<size_t>(3 * a + 0)] = coordinates[static_cast<size_t>(a)].x();
        raw[static_cast<size_t>(3 * a + 1)] = coordinates[static_cast<size_t>(a)].y();
        raw[static_cast<size_t>(3 * a + 2)] = coordinates[static_cast<size_t>(a)].z();
    }
    return check_element(spec, raw.data());
}

std::string describe_check_failure(const GeometryCheckResult& result) {
    std::ostringstream os;
    os << std::setprecision(6);
    const char* label = result.point_label != nullptr ? result.point_label : "geometry";
    os << label;
    if (result.sample_index >= 0) {
        os << " (xi=" << result.xi << ", eta=" << result.eta
           << ", zeta=" << result.zeta << ")";
    }
    const double physical_det =
        result.det * result.scale * result.scale * result.scale;
    os << ": " << failure_kind_text(result.kind)
       << " [normalized_detJ=" << result.det
       << ", physical_detJ=" << physical_det
       << ", relative_detJ=" << result.det_ratio
       << ", scale=" << result.scale << "]";
    return os.str();
}

}  // namespace element::geometry_check
