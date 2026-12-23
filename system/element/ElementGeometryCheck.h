// system/element/ElementGeometryCheck.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include <string>
#include <vector>

#include <Eigen/Dense>

/**
 * @brief 几何翻转/退化检查的公共无状态算子
 * @details 本模块不持有任何具体单元的采样点或形函数。每个单元族在自己的
 *          Geometry 声明中提供:
 *            - 节点数与几何族名称;
 *            - 需要检查的自然坐标采样点 (中心/积分点/角点等, 去重后的声明);
 *            - 该几何映射的形函数自然导数。
 *          本模块统一完成: 坐标有限性检查、平移与按特征长度归一化、按声明
 *          遍历采样点构建 Jacobian (列对应自然坐标方向 J(i,j)=dX_i/dxi_j)、
 *          调用单点判据并汇总失败原因/点位/数值。Tie ADJUST、prepare 与求解器
 *          试算因此对同一几何映射、同一组坐标给出相同判断。
 */
namespace element::geometry_check {

enum class FailureKind {
    None,
    NonFinite,     ///< coordinate, J or detJ is not finite
    Reversed,      ///< detJ < 0
    Degenerate,    ///< detJ == 0 or zero element scale
    NearSingular,  ///< detJ < kMinRelDet * ||J1|| ||J2|| ||J3||
    Unsupported,   ///< missing/unsupported geometry declaration
};

struct PointCheck {
    bool ok = true;
    FailureKind kind = FailureKind::None;
    double det = 0.0;  ///< detJ of coordinates normalized by element scale
    double det_ratio = 0.0;  ///< normalized detJ / (||J1|| ||J2|| ||J3||), signed
};

/// One declared sample point in natural coordinates (unit-specific convention).
struct SamplePoint {
    const char* label;  ///< e.g. "center", "Gauss point 3", "corner 7"
    double xi;
    double eta;
    double zeta;
};

/// Natural shape-function derivatives for the element's geometry mapping.
using ShapeDerivativeFn = void (*)(double xi, double eta, double zeta,
                                   double* dNdxi, double* dNdeta, double* dNdzeta);

/// Geometry declaration owned by an element family.
struct GeometrySpec {
    const char* name;                  ///< geometry family label for diagnostics
    int node_count;
    const SamplePoint* samples;
    int sample_count;
    ShapeDerivativeFn shape_derivatives;
};

struct GeometryCheckResult {
    bool ok = true;
    FailureKind kind = FailureKind::None;
    int sample_index = -1;            ///< index into spec.samples; -1 for coord/scale failure
    const char* point_label = nullptr;
    double xi = 0.0;
    double eta = 0.0;
    double zeta = 0.0;
    double det = 0.0;  ///< detJ of coordinates normalized by scale
    double det_ratio = 0.0;  ///< normalized detJ / (||J1|| ||J2|| ||J3||), signed
    double scale = 0.0;  ///< characteristic length; physical_detJ = det * scale^3
};

/// Criterion constants shared by all callers.
inline constexpr double kMinRelDet = 1.0e-12;
inline constexpr int kMaxGeometryNodes = 20;

const char* failure_kind_text(FailureKind kind);

/**
 * @brief Single-point Jacobian check
 * @param J Jacobian with column j = dX/dxi_j (natural coordinate direction)
 */
PointCheck check_jacobian(const Eigen::Matrix3d& J);

/**
 * @brief Element geometry check over the element's declared sampling points
 * @param node_major_coordinates 3 * spec.node_count doubles, node-major
 * @details Coordinates are translated to the first node and divided by the
 *          characteristic length (max distance from that origin) before
 *          building J; zero scale is rejected. Sign and dimensionless
 *          relative criterion are invariant under this positive scaling.
 */
GeometryCheckResult check_element(const GeometrySpec& spec,
                                  const double* node_major_coordinates);

GeometryCheckResult check_element(const GeometrySpec& spec,
                                  const std::vector<Eigen::Vector3d>& coordinates);

/// Human-readable geometry-fact description (point, criterion values) for diagnostics.
std::string describe_check_failure(const GeometryCheckResult& result);

}  // namespace element::geometry_check
