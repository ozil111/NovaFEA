// system/element/ElementFailure.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include <string>

#include "ElementGeometryCheck.h"

/**
 * @brief 单元求值失败语义
 * @details 几何检查模块只回答“几何映射是否有效”这一事实。单元内核在求值
 *          失败时通过本模块表达失败类别（几何、运动学、凝聚、材料）和发生
 *          的构形；构形身份决定处置方式（参考/已接受构形失效为 Fatal，试算
 *          构形失效为 Retryable）。分析流程（装配/Newton/增量控制）消费这些
 *          事实并决定缩步或终止。
 */
namespace element {

/// 单元求值时所处的构形。
enum class Configuration {
    Reference,
    AcceptedStart,
    TrialMidpoint,
    TrialEndpoint,
};

const char* configuration_text(Configuration configuration);

enum class FailureDisposition {
    Retryable,
    Fatal,
};

/// 参考与已接受构形失效无法通过缩步修复。
inline constexpr FailureDisposition disposition_for(Configuration configuration) {
    return configuration == Configuration::Reference ||
                   configuration == Configuration::AcceptedStart
               ? FailureDisposition::Fatal
               : FailureDisposition::Retryable;
}

enum class ElementFailureKind {
    Geometry,
    Kinematics,
    Condensation,
    Material,
};

const char* element_failure_kind_text(ElementFailureKind kind);

/// 单元求值失败记录：几何事实（可带 GeometryCheckResult）或公式失败原因。
struct ElementFailure {
    bool failed = false;
    ElementFailureKind kind = ElementFailureKind::Geometry;
    Configuration configuration = Configuration::Reference;
    FailureDisposition disposition = FailureDisposition::Retryable;
    geometry_check::GeometryCheckResult check;  ///< detail when kind == Geometry
    const char* reason = nullptr;               ///< formula-specific failure reason

    bool fatal() const { return disposition == FailureDisposition::Fatal; }
};

ElementFailure make_geometry_failure(const geometry_check::GeometryCheckResult& check,
                                     Configuration configuration);

ElementFailure make_formula_failure(ElementFailureKind kind, Configuration configuration,
                                    const char* reason);

/**
 * @brief 检查一个构形的几何；失败时填写 ElementFailure 并返回 false
 */
bool check_geometry_configuration(const geometry_check::GeometrySpec& spec,
                                  const double* node_major_coordinates,
                                  Configuration configuration,
                                  ElementFailure* failure);

/// Human-readable failure description (configuration, kind, geometry/reason).
std::string describe_failure(const ElementFailure& failure);

}  // namespace element
