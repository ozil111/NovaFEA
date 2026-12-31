// system/prepare/PrepareAnalysis.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "PrepareAnalysis.h"

#include <spdlog/spdlog.h>

#include "DataContext.h"
#include "ModelDiagnostics.h"
#include "TopologyData.h"
#include "ContactSurfaceData.h"
#include "MortarSurfaceData.h"
#include "TieMortarData.h"
#include "TieNodeData.h"
#include "TiePairData.h"
#include "DofMap.h"
#include "components/analysis_component.h"
#include "components/contact_components.h"
#include "components/load_components.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "components/property_components.h"
#include "contact/ContactState.h"
#include "contact/ContactSystem.h"
#include "contact/ContactPreprocessor.h"
#include "contact/TieGapRuntime.h"
#include "dof/DofNumberingSystem.h"
#include "element/ElementGeometryCheck.h"
#include "mesh/TopologySystems.h"
#include "material/hyperfoam/HyperfoamKernel.h"
#include "prepare/SpcConstraints.h"
#include "state/StateManager.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace prepare {

namespace {

// Keep the console readable when a whole deck uses one unsupported construct;
// the count is reported after the first entries.
constexpr std::size_t kMaxReportedIssues = 20;
constexpr std::size_t kMaxReportedWarnings = 10;

std::string element_label(const entt::registry& registry, entt::entity element) {
    if (registry.all_of<Component::ElementUid>(element)) {
        return "element " + std::to_string(registry.get<Component::ElementUid>(element).value);
    }
    return "element entity " + std::to_string(static_cast<std::uint32_t>(element));
}

std::string element_source(const entt::registry& registry, entt::entity element) {
    if (registry.all_of<Component::ElementFormulation>(element)) {
        const auto& formulation = registry.get<Component::ElementFormulation>(element);
        if (!formulation.source.empty()) return formulation.source;
    }
    return "input";
}

// 参考几何在 Tie ADJUST 之后才最终确定。此处消费准备阶段已经选定的
// Definition::geometry, 用与 Tie ADJUST 和求解器试算相同的采样点与判据
// 检查全部参与分析的实体单元 (P6/P7); 参考网格非法无法通过缩步修复,
// 定位后终止准备。
bool validate_reference_geometry(const entt::registry& registry,
                                 const SolvePlan& plan, Result& result) {
    for (const ElementBinding& binding : plan.elements) {
        const entt::entity element = binding.element;
        const formulation::Definition* definition = binding.definition;
        if (definition == nullptr || definition->geometry == nullptr) {
            const std::string line =
                "prepare: " + element_label(registry, element) + " (formulation '" +
                (definition != nullptr ? definition->name : "unknown") +
                "') has no geometry mapping declaration";
            spdlog::error("{}", line);
            result.errors.push_back(line);
            return false;
        }
        const element::geometry_check::GeometrySpec& geometry =
            definition->geometry();
        const auto& conn = registry.get<Component::Connectivity>(element);
        const int nnode = static_cast<int>(conn.nodes.size());
        if (nnode != geometry.node_count ||
            nnode > element::geometry_check::kMaxGeometryNodes) {
            const std::string line =
                "prepare: " + element_label(registry, element) + " (formulation '" +
                definition->name + "') connectivity has " +
                std::to_string(nnode) + " nodes but geometry declaration '" +
                (geometry.name != nullptr ? geometry.name : "unknown") +
                "' expects " + std::to_string(geometry.node_count) +
                " (max " + std::to_string(element::geometry_check::kMaxGeometryNodes) + ")";
            spdlog::error("{}", line);
            result.errors.push_back(line);
            return false;
        }
        std::array<double, 3 * element::geometry_check::kMaxGeometryNodes> coords{};
        for (int a = 0; a < nnode; ++a) {
            const entt::entity node = conn.nodes[static_cast<size_t>(a)];
            if (!registry.all_of<Component::Position>(node)) {
                const std::string line =
                    "prepare: " + element_label(registry, element) +
                    " references a node without Position";
                spdlog::error("{}", line);
                result.errors.push_back(line);
                return false;
            }
            const auto& p = registry.get<Component::Position>(node);
            coords[static_cast<size_t>(3 * a + 0)] = p.x;
            coords[static_cast<size_t>(3 * a + 1)] = p.y;
            coords[static_cast<size_t>(3 * a + 2)] = p.z;
        }
        const auto check = element::geometry_check::check_element(geometry, coords.data());
        if (!check.ok) {
            const std::string line =
                "prepare: " + element_label(registry, element) + " (formulation '" +
                definition->name + "', source " +
                element_source(registry, element) +
                ") has invalid reference geometry: reference: " +
                element::geometry_check::describe_check_failure(check);
            spdlog::error("{}", line);
            result.errors.push_back(line);
            return false;
        }
    }
    return true;
}

void report_parse_errors(const model::Diagnostics* diagnostics,
                         std::vector<std::string>* errors) {    if (!diagnostics) return;

    std::size_t reported = 0;
    std::size_t total = 0;
    for (const auto& issue : diagnostics->issues) {
        if (issue.severity != model::Severity::Error) continue;
        ++total;
        if (reported >= kMaxReportedIssues) continue;

        std::string line = "prepare: unsupported input";
        if (!issue.where.empty()) line += " at " + issue.where;
        if (!issue.subject.empty()) line += " (" + issue.subject + ")";
        if (!issue.message.empty()) line += ": " + issue.message;
        spdlog::error("{}", line);
        if (errors) errors->push_back(std::move(line));
        ++reported;
    }
    if (total > reported) {
        const std::string more = "prepare: " + std::to_string(total - reported) +
                                 " further unsupported input declaration(s) not listed";
        spdlog::error("{}", more);
        if (errors) errors->push_back(more);
    }

    // Recognised declarations that do not take effect: warn once each, capped.
    std::size_t warnings = 0;
    for (const auto& issue : diagnostics->issues) {
        if (issue.severity != model::Severity::Warning) continue;
        if (warnings >= kMaxReportedWarnings) {
            spdlog::warn("prepare: {} further recognised-but-unapplied declaration(s) not listed",
                         diagnostics->count(model::Severity::Warning) - warnings);
            break;
        }
        spdlog::warn("prepare: {} at {}{}{}", issue.message, issue.where,
                     issue.subject.empty() ? "" : " (" + issue.subject + ")",
                     " is recognised but not applied in this analysis");
        ++warnings;
    }
}

template <typename T>
void drop_ctx(entt::registry& registry) {
    if (registry.ctx().contains<T>()) registry.ctx().erase<T>();
}

bool is_finite(double v) { return std::isfinite(v); }

/**
 * @brief 绑定非线性静力的分析控制 (P1/P6)
 * @details 唯一来源是 data_context.analysis_entity: runner 不再自行遍历分析
 *          实体并取第一个。默认值、归一化与合法性判定都在这里完成; 声明非法
 *          时直接拒绝, 不再由求解阶段静默采用默认值或降级算法。
 *          模型完全没有分析声明时沿用既有默认控制 (没有声明就没有需要兑现
 *          的语义), 并记录可读说明。
 */
void bind_nonlinear_static_control(const entt::registry& registry,
                                   entt::entity analysis_entity,
                                   NonlinearStaticControl& control,
                                   const std::function<void(const std::string&)>& reject) {
    if (analysis_entity == entt::null || !registry.valid(analysis_entity)) {
        spdlog::info("prepare: nonlinear static without an analysis declaration; "
                     "using default time controls (end time 1, initial increment "
                     "0.1, minimum 1e-5) and the solver's built-in criteria");
        return;
    }

    // ---- 增量推进 ----
    IncrementControl& inc = control.increment;
    if (const auto* end = registry.try_get<Component::EndTime>(analysis_entity)) {
        if (!(is_finite(end->value) && end->value > 0.0)) {
            reject("analysis end time must be a positive finite number (got " +
                   std::to_string(end->value) + ")");
            return;
        }
        inc.endtime = end->value;
    }
    inc.max_dt = inc.endtime;
    if (const auto* dt = registry.try_get<Component::FixedTimeStep>(analysis_entity)) {
        if (!(is_finite(dt->value) && dt->value > 0.0)) {
            reject("analysis time step must be a positive finite number (got " +
                   std::to_string(dt->value) + ")");
            return;
        }
        inc.initial_dt = dt->value;
    }
    if (const auto* dt_min = registry.try_get<Component::MinTimeStep>(analysis_entity)) {
        if (!(is_finite(dt_min->value) && dt_min->value > 0.0)) {
            reject("minimum increment must be a positive finite number (got " +
                   std::to_string(dt_min->value) + ")");
            return;
        }
        inc.min_dt = dt_min->value;
    }
    if (const auto* dt_max = registry.try_get<Component::MaxTimeStep>(analysis_entity)) {
        if (!(is_finite(dt_max->value) && dt_max->value > 0.0)) {
            reject("maximum increment must be a positive finite number (got " +
                   std::to_string(dt_max->value) + ")");
            return;
        }
        inc.max_dt = dt_max->value;
    }
    if (inc.min_dt > inc.max_dt) {
        reject("minimum increment " + std::to_string(inc.min_dt) +
               " exceeds maximum increment " + std::to_string(inc.max_dt));
        return;
    }
    if (const auto* direct = registry.try_get<Component::DirectIncrement>(analysis_entity)) {
        inc.direct = direct->value;
    }
    // 既有归一化语义: 初始增量缺省或超过总时长时取总时长, 再受最大增量约束。
    if (inc.initial_dt <= 0.0 || inc.initial_dt > inc.endtime) {
        inc.initial_dt = inc.endtime;
    }
    if (inc.max_dt > 0.0) {
        inc.initial_dt = std::min(inc.initial_dt, inc.max_dt);
    }

    // ---- 收敛判据 ----
    if (const auto* cc = registry.try_get<Component::ConvergenceControl>(analysis_entity)) {
        ConvergenceControl& out = control.convergence;
        out.declared = true;
        out.residual_ratio = cc->residual_ratio;
        out.correction_ratio = cc->correction_ratio;
        out.initial_avg_flux = cc->initial_avg_flux;
        out.user_avg_flux = cc->user_avg_flux;
        out.flux_epsilon = cc->flux_epsilon;
        out.zero_flux_residual = cc->zero_flux_residual;
        out.zero_flux_correction = cc->zero_flux_correction;
        out.linear_residual_ratio = cc->linear_residual_ratio;

        const auto check = [&reject](bool ok, const char* name, double value,
                                     const char* requirement) {
            if (ok) return true;
            reject(std::string("convergence control '") + name + "' must be " +
                   requirement + " (got " + std::to_string(value) + ")");
            return false;
        };
        bool ok = true;
        ok &= check(is_finite(out.residual_ratio) && out.residual_ratio > 0.0,
                    "residual_ratio", out.residual_ratio, "a positive finite number");
        ok &= check(is_finite(out.correction_ratio) && out.correction_ratio > 0.0,
                    "correction_ratio", out.correction_ratio, "a positive finite number");
        ok &= check(is_finite(out.initial_avg_flux) && out.initial_avg_flux > 0.0,
                    "initial_avg_flux", out.initial_avg_flux,
                    "a positive finite number");
        ok &= check(is_finite(out.user_avg_flux), "user_avg_flux", out.user_avg_flux,
                    "a finite number (<= 0 means unspecified)");
        ok &= check(is_finite(out.flux_epsilon) && out.flux_epsilon >= 0.0,
                    "flux_epsilon", out.flux_epsilon, "a non-negative finite number");
        ok &= check(is_finite(out.zero_flux_residual) && out.zero_flux_residual >= 0.0,
                    "zero_flux_residual", out.zero_flux_residual,
                    "a non-negative finite number");
        ok &= check(is_finite(out.zero_flux_correction) && out.zero_flux_correction > 0.0,
                    "zero_flux_correction", out.zero_flux_correction,
                    "a positive finite number");
        ok &= check(is_finite(out.linear_residual_ratio) && out.linear_residual_ratio >= 0.0,
                    "linear_residual_ratio", out.linear_residual_ratio,
                    "a non-negative finite number");
        if (!ok) return;
    }

    // ---- 增量初值外推 ----
    if (const auto* ec = registry.try_get<Component::ExtrapolationControl>(analysis_entity)) {
        if (!(is_finite(ec->min_increment_ratio) && ec->min_increment_ratio >= 0.0)) {
            reject("extrapolation min_increment_ratio must be a non-negative finite "
                   "number (got " + std::to_string(ec->min_increment_ratio) + ")");
            return;
        }
        control.extrapolation.enabled = ec->enabled;
        control.extrapolation.min_increment_ratio = ec->min_increment_ratio;
    }

    // ---- UNSYMM 矩阵策略 ----
    // 首版: 普通单步静力分析中 Auto 与 NO 对压力切线取对称 (算术平均),
    // YES 保留完整导数。多步继承与其他自动切换条件另行验证。
    if (const auto* uc = registry.try_get<Component::UnsymmControl>(analysis_entity)) {
        switch (uc->mode) {
            case Component::UnsymmMode::Auto:
                control.unsymm.requested = UnsymmPolicy::Auto;
                control.unsymm.use_full_pressure_tangent = false;
                break;
            case Component::UnsymmMode::Symmetric:
                control.unsymm.requested = UnsymmPolicy::Symmetric;
                control.unsymm.use_full_pressure_tangent = false;
                break;
            case Component::UnsymmMode::Unsymmetric:
                control.unsymm.requested = UnsymmPolicy::Unsymmetric;
                control.unsymm.use_full_pressure_tangent = true;
                break;
            default:
                reject("unknown UNSYMM matrix policy (expected Auto, NO or YES)");
                return;
        }
    }

    // ---- 精确输出时刻 ----
    if (const auto* times = registry.try_get<Component::ExactOutputTimes>(analysis_entity)) {
        for (const double interval : times->intervals) {
            if (!(is_finite(interval) && interval > 0.0)) {
                reject("exact output time interval must be a positive finite number "
                       "(got " + std::to_string(interval) + ")");
                return;
            }
            control.output_times.intervals.push_back(interval);
        }
    }
}

// 重新准备意味着上一份离散问题的派生数据与求解状态全部失效
// (docs/state.md "作用域与 epoch"): 旧自由度映射、旧接触/绑定集合、旧接触
// 诊断与旧已接受状态都不得被新准备的分析继续使用; 上一次准备对参考几何的
// 修正 (Tie ADJUST) 也在此还原, 使重新准备得到同一离散问题。
void discard_preparation(entt::registry& registry) {
    const auto* topology = registry.ctx().find<std::unique_ptr<TopologyData>>();
    if (topology && (!*topology || (*topology)->extracted_from_registry)) {
        drop_ctx<std::unique_ptr<TopologyData>>(registry);
    }
    clear_plan(registry);
    drop_ctx<DofMap>(registry);
    drop_ctx<ContactSurfaceCollection>(registry);
    drop_ctx<MortarSurfaceCollection>(registry);
    drop_ctx<TiePairCollection>(registry);
    drop_ctx<TieMortarCollection>(registry);
    drop_ctx<TieNodeCollection>(registry);
    drop_ctx<ContactHistory>(registry);
    drop_ctx<ContactDiagnostics>(registry);
    // Restore before erasing the backup. Cleanup also runs on exceptions.
    for (auto [node, position, before] :
         registry.view<Component::Position, Component::PreAdjustPosition>().each()) {
        position.x = before.x;
        position.y = before.y;
        position.z = before.z;
    }
    registry.clear<Component::PreAdjustPosition, Component::Displacement, Component::Velocity,
                   Component::Acceleration, Component::ExternalForce, Component::InternalForce,
                   Component::ContactForce>();
}

struct PreparationGuard {
    entt::registry& registry;
    bool published = false;
    ~PreparationGuard() {
        if (!published) discard_preparation(registry);
    }
};

}  // namespace

void invalidate_model(entt::registry& registry) {
    discard_preparation(registry);
    drop_ctx<std::unique_ptr<TopologyData>>(registry);
    if (auto* manager = state::StateManager::find(registry)) manager->reset();
}

Result prepare(DataContext& data_context, formulation::AnalysisKind analysis) {
    Result result;
    auto& registry = data_context.registry;

    discard_preparation(registry);
    if (auto* manager = state::StateManager::find(registry)) manager->reset();
    PreparationGuard guard{registry};

    spdlog::info("PrepareAnalysis: analysis '{}', required capabilities [{}]",
                 formulation::analysis_name(analysis),
                 formulation::capabilities_text(
                     formulation::required_capabilities(analysis)));

    // 1) Parse-time rejections become preparation-time rejections.
    report_parse_errors(model::find_diagnostics(registry), &result.errors);

    const auto reject_binding = [&result](const std::string& message) {
        result.errors.push_back("prepare: " + message);
        spdlog::error("{}", result.errors.back());
    };
    const auto before_connectivity = result.errors.size();
    for (auto element : registry.view<Component::ElementType>()) {
        if (!registry.all_of<Component::Connectivity>(element)) {
            reject_binding(element_label(registry, element) + " has no connectivity");
        }
    }
    if (result.errors.size() != before_connectivity) return result;

    // 2) Derived topology is needed for the element -> material binding.
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        try {
            TopologySystems::extract_topology(registry);
        } catch (const std::exception& ex) {
            const std::string line =
                std::string("prepare: topology extraction failed: ") + ex.what();
            spdlog::error("{}", line);
            result.errors.push_back(line);
            return result;
        }
    }
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        const std::string line = "prepare: topology data unavailable; cannot bind materials";
        spdlog::error("{}", line);
        result.errors.push_back(line);
        return result;
    }
    const auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();

    // 3) Resolve every element and check the requested capabilities.
    SolvePlan plan;
    plan.analysis = analysis;
    plan.required_capabilities = formulation::required_capabilities(analysis);

    struct GroupInfo {
        std::size_t count = 0;
        int integration_points = 1;
        bool derived_legacy = true;
        std::string source;
        const formulation::Definition* definition = nullptr;
    };
    std::map<std::string, GroupInfo> groups;

    auto view = registry.view<Component::Connectivity, Component::ElementType>();
    plan.elements.reserve(view.size_hint());

    std::size_t reported = 0;
    for (auto element : view) {
        std::string why;
        bool derived_legacy = false;
        const formulation::Definition* definition =
            formulation::resolve_element(registry, element, &derived_legacy, &why);

        if (definition == nullptr) {
            ++reported;
            if (reported <= kMaxReportedIssues) {
                const int type_id = registry.get<Component::ElementType>(element).type_id;
                const std::string declared_name =
                    formulation::element_formulation_name(registry, element);
                const std::string line =
                    "prepare: " + element_label(registry, element) +
                    (declared_name.empty() ? std::string()
                                           : " (formulation '" + declared_name + "')") +
                    " [" + element_source(registry, element) + ", topology id " +
                    std::to_string(type_id) + "] cannot be solved by " +
                    formulation::analysis_name(analysis) + ": " + why;
                spdlog::error("{}", line);
                result.errors.push_back(line);
            }
            continue;
        }

        const int npts = formulation::element_integration_points(registry, element);

        const auto& conn = registry.get<Component::Connectivity>(element);
        if (registry.get<Component::ElementType>(element).type_id != definition->topology_type_id ||
            conn.nodes.size() != static_cast<std::size_t>(definition->nodes)) {
            reject_binding(element_label(registry, element) + " formulation " + definition->name +
                           " requires topology " + std::to_string(definition->topology_type_id) +
                           " with " + std::to_string(definition->nodes) + " nodes");
            continue;
        }

        if (!formulation::integration_rule_compatible(*definition, npts)) {
            ++reported;
            if (reported <= kMaxReportedIssues) {
                const std::string line =
                    "prepare: " + element_label(registry, element) + " (" +
                    element_source(registry, element) + ", formulation '" +
                    definition->name + "') declares " + std::to_string(npts) +
                    " integration point(s), but that formulation implements a "
                    "different integration rule";
                spdlog::error("{}", line);
                result.errors.push_back(line);
            }
            continue;
        }

        // Element -> material binding (built from Part / MaterialBinding).
        bool has_linear = false;
        bool has_hyper = false;
        bool has_hyperfoam = false;
        entt::entity material_entity = entt::null;
        if (registry.all_of<Component::ElementUid>(element)) {
            const int uid = registry.get<Component::ElementUid>(element).value;
            if (uid >= 0 &&
                static_cast<std::size_t>(uid) < topology.element_uid_to_material_map.size()) {
                material_entity =
                    topology.element_uid_to_material_map[static_cast<std::size_t>(uid)];
                if (material_entity != entt::null && registry.valid(material_entity)) {
                    has_linear = registry.all_of<Component::LinearElasticParams>(material_entity);
                    has_hyper =
                        registry.all_of<Component::ReducedPolynomialParams>(material_entity);
                    has_hyperfoam =
                        registry.all_of<Component::HyperfoamParams>(material_entity);
                }
            }
        }
        std::string material_label = "unbound";
        if (material_entity != entt::null && registry.valid(material_entity)) {
            if (registry.all_of<Component::MaterialName>(material_entity)) {
                material_label = "'" +
                    registry.get<Component::MaterialName>(material_entity).value + "'";
            } else if (registry.all_of<Component::MaterialID>(material_entity)) {
                material_label = "mid " +
                    std::to_string(registry.get<Component::MaterialID>(material_entity).value);
            } else {
                material_label = "material entity " +
                    std::to_string(static_cast<std::uint32_t>(material_entity));
            }
        }

        if (has_hyperfoam) {
            std::string hyperfoam_why;
            if (!hyperfoam_mat::validate(
                    registry.get<Component::HyperfoamParams>(material_entity).terms,
                    &hyperfoam_why)) {
                ++reported;
                if (reported <= kMaxReportedIssues) {
                    const std::string line =
                        "prepare: " + element_label(registry, element) + " (" +
                        element_source(registry, element) + ", formulation '" +
                        definition->name + "') and material " + material_label +
                        " cannot be solved by " +
                        formulation::analysis_name(analysis) +
                        ": invalid hyperfoam material: " + hyperfoam_why;
                    spdlog::error("{}", line);
                    result.errors.push_back(line);
                }
                continue;
            }
        }

        // Kinematic formulation preference follows the property (one material
        // may be referenced by several properties). Absent means Auto.
        formulation::KinematicFormulation requested_kinematic =
            formulation::KinematicFormulation::Auto;
        std::string kinematic_source;
        bool kinematic_declared = false;
        if (registry.all_of<Component::PropertyRef>(element)) {
            const entt::entity property =
                registry.get<Component::PropertyRef>(element).property_entity;
            if (property != entt::null && registry.valid(property) &&
                registry.all_of<Component::SolidKinematicFormulation>(property)) {
                const auto& declared =
                    registry.get<Component::SolidKinematicFormulation>(property);
                kinematic_declared = true;
                kinematic_source = declared.source.empty() ? "input" : declared.source;
                if (!formulation::parse_kinematic_formulation(
                        declared.value, &requested_kinematic)) {
                    ++reported;
                    if (reported <= kMaxReportedIssues) {
                        const std::string line =
                            "prepare: " + element_label(registry, element) + " (" +
                            element_source(registry, element) + ", source " +
                            kinematic_source + ", formulation '" + definition->name +
                            "') and material " + material_label +
                            " cannot be solved by " +
                            formulation::analysis_name(analysis) +
                            ": unknown kinematic_formulation '" + declared.value +
                            "' (supported: Auto, UL, TL)";
                        spdlog::error("{}", line);
                        result.errors.push_back(line);
                    }
                    continue;
                }
            }
        }
        std::string capability_why;
        if (!formulation::check(*definition, analysis, has_linear, has_hyper,
                                has_hyperfoam, &capability_why)) {
            ++reported;
            if (reported <= kMaxReportedIssues) {
                const std::string line =
                    "prepare: " + element_label(registry, element) + " (" +
                    element_source(registry, element) +
                    (kinematic_declared ? ", source " + kinematic_source : "") +
                    ", formulation '" + definition->name + "') and material " +
                    material_label + " cannot be solved by " +
                    formulation::analysis_name(analysis) +
                    (kinematic_declared
                         ? std::string(": requested kinematic_formulation '") +
                               formulation::kinematic_formulation_name(
                                   requested_kinematic) + "'"
                         : std::string()) +
                    ": " + capability_why;
                spdlog::error("{}", line);
                result.errors.push_back(line);
            }
            continue;
        }

        if (kinematic_declared &&
            requested_kinematic != formulation::KinematicFormulation::Auto &&
            analysis != formulation::AnalysisKind::NonlinearStatic) {
            ++reported;
            if (reported <= kMaxReportedIssues) {
                const std::string line =
                    "prepare: " + element_label(registry, element) + " (" +
                    element_source(registry, element) + ", source " +
                    kinematic_source + ", formulation '" + definition->name +
                    "') and material " + material_label + " cannot be solved by " +
                    formulation::analysis_name(analysis) +
                    ": kinematic_formulation '" +
                    formulation::kinematic_formulation_name(requested_kinematic) +
                    "' is only supported for nonlinear static (NLGEOM) analysis";
                spdlog::error("{}", line);
                result.errors.push_back(line);
            }
            continue;
        }

        formulation::KinematicFormulation resolved_kinematic =
            formulation::KinematicFormulation::Auto;
        bool kinematic_explicit = false;
        std::string kinematic_why;
        const formulation::NonlinearKernel nonlinear_kernel =
            formulation::nonlinear_kernel_for(
                *definition, has_linear, has_hyper, has_hyperfoam,
                requested_kinematic, &resolved_kinematic, &kinematic_explicit,
                &kinematic_why);
        if (!kinematic_why.empty()) {
            ++reported;
            if (reported <= kMaxReportedIssues) {
                const std::string line =
                    "prepare: " + element_label(registry, element) + " (" +
                    element_source(registry, element) +
                    (kinematic_declared ? ", source " + kinematic_source : "") +
                    ", formulation '" + definition->name + "') and material " +
                    material_label + " cannot be solved by " +
                    formulation::analysis_name(analysis) +
                    (kinematic_declared
                         ? std::string(": requested kinematic_formulation '") +
                               formulation::kinematic_formulation_name(
                                   requested_kinematic) + "'"
                         : std::string()) +
                    (kinematic_declared ? " is rejected: " : ": ") + kinematic_why;
                spdlog::error("{}", line);
                result.errors.push_back(line);
            }
            continue;
        }

        ElementBinding binding;
        binding.element = element;
        binding.definition = definition;
        binding.integration_points = npts;
        const bool derived_from_legacy =
            registry.all_of<Component::ElementFormulation>(element)
                ? registry.get<Component::ElementFormulation>(element).derived_legacy
                : true;
        binding.derived_legacy = derived_from_legacy;
        binding.source = element_source(registry, element);
        // Discrete-problem binding: material and the kernel selected for it.
        // Assembly consumes this instead of re-deriving the choice.
        binding.material.material = material_entity;
        binding.material.linear_elastic = has_linear;
        binding.material.hyperelastic = has_hyper;
        binding.material.hyperfoam = has_hyperfoam;
        binding.material.law = has_linear ? MaterialLaw::LinearElastic
                               : has_hyper ? MaterialLaw::ReducedPolynomial
                               : has_hyperfoam ? MaterialLaw::Hyperfoam
                                               : MaterialLaw::None;
        binding.nonlinear_kernel = nonlinear_kernel;
        binding.kinematic_explicit = kinematic_explicit;
        binding.stiffness_kernel = definition->stiffness;
        binding.mass_kernel = definition->mass;
        binding.force_kernel = definition->internal_force;
        binding.geometry_stress_source_supported =
            formulation::supports_geometry_stress_source(binding.nonlinear_kernel);
        if (analysis == formulation::AnalysisKind::NonlinearStatic &&
            binding.nonlinear_kernel == formulation::NonlinearKernel::None) {
            ++reported;
            if (reported <= kMaxReportedIssues) {
                const std::string line =
                    "prepare: " + element_label(registry, element) + " (" +
                    element_source(registry, element) + ", formulation '" +
                    definition->name + "') declares residual/tangent capabilities but "
                    "binds no nonlinear kernel";
                spdlog::error("{}", line);
                result.errors.push_back(line);
            }
            continue;
        }
        plan.element_index[element] = plan.elements.size();
        plan.elements.push_back(std::move(binding));

        std::string group_key = definition->name;
        if (definition->ul_materials != 0u || definition->tl_materials != 0u) {
            const char* kinematic =
                nonlinear_kernel == formulation::NonlinearKernel::Tet4UL ? "UL"
                : nonlinear_kernel == formulation::NonlinearKernel::Tet4TL ? "TL"
                                                                            : "?";
            group_key += std::string(" [") + kinematic +
                         (kinematic_explicit ? ", explicit]" : ", default]");
        }
        GroupInfo& group = groups[group_key];
        group.derived_legacy = group.count == 0
                                   ? derived_from_legacy
                                   : (group.derived_legacy && derived_from_legacy);
        group.count += 1;
        group.integration_points = npts;
        group.definition = definition;
        if (group.source.empty()) group.source = element_source(registry, element);
    }

    if (reported > kMaxReportedIssues) {
        const std::string more = "prepare: " + std::to_string(reported - kMaxReportedIssues) +
                                 " further element rejection(s) not listed";
        spdlog::error("{}", more);
        result.errors.push_back(more);
    }

    // 5) 约束/接触家族: 分析声明它能应用什么 (P6)。不能应用的组合在装配前
    //    拒绝, 而不是让装配静默跳过 (P1: 影响物理含义的省略必须诊断)。
    plan.support.tie = (analysis != formulation::AnalysisKind::Explicit);
    plan.support.general_contact =
        (analysis == formulation::AnalysisKind::NonlinearStatic ||
         analysis == formulation::AnalysisKind::Explicit);
    plan.support.mortar_contact =
        (analysis == formulation::AnalysisKind::NonlinearStatic);

    auto contact_label = [&registry](entt::entity entity) {
        std::string label = "contact";
        if (registry.all_of<Component::ContactID>(entity)) {
            label += " ctid " + std::to_string(registry.get<Component::ContactID>(entity).value);
        }
        return label;
    };

    auto reject_contact = [&](entt::entity entity, const char* family,
                              const char* implemented) {
        const std::string line =
            "prepare: " + contact_label(entity) + " is declared as " + family +
            " contact, which " + formulation::analysis_name(analysis) +
            " cannot apply (implemented: " + implemented +
            "); remove the definition or choose an analysis that supports it";
        spdlog::error("{}", line);
        result.errors.push_back(line);
    };

    for (auto entity : registry.view<Component::ContactID>()) {
        if (registry.all_of<Component::ContactGeneral>(entity)) {
            if (plan.support.general_contact) {
                plan.general_contact.entries.push_back(contact_label(entity) + ": general");
            } else {
                reject_contact(entity, "general", "nonlinear static, explicit");
            }
        } else if (registry.all_of<Component::ContactTie>(entity)) {
            const auto& tie = registry.get<Component::ContactTie>(entity);
            const bool node_to_surface =
                tie.type == Component::TieType::NodeToSurface;
            const bool elimination =
                tie.method == Component::TieMethod::Elimination;
            if (!plan.support.tie) {
                reject_contact(entity, "tie", "linear static, nonlinear static, modal");
            } else if (node_to_surface && elimination &&
                       analysis != formulation::AnalysisKind::LinearStatic) {
                // 首版点面绑定只复用线性静力的消元求解路径; 其余分析拒绝,
                // 而不是让绑定被静默忽略。
                const std::string line =
                    "prepare: " + contact_label(entity) +
                    " is declared as a node-to-surface tie with exact "
                    "elimination, which " + formulation::analysis_name(analysis) +
                    " cannot apply (implemented: linear static)";
                spdlog::error("{}", line);
                result.errors.push_back(line);
            } else if (node_to_surface && !elimination) {
                const std::string line =
                    "prepare: " + contact_label(entity) +
                    " is declared as a node-to-surface tie with the penalty "
                    "method, which is not implemented (implemented: exact "
                    "elimination)";
                spdlog::error("{}", line);
                result.errors.push_back(line);
            } else {
                plan.tie.entries.push_back(
                    contact_label(entity) +
                    (node_to_surface ? ": tie (node to surface, elimination)"
                                     : elimination ? ": tie (mortar)"
                                                   : ": tie (penalty)"));
            }
        } else if (registry.all_of<Component::ContactMortar>(entity)) {
            if (plan.support.mortar_contact) {
                plan.mortar_contact.entries.push_back(contact_label(entity) + ": mortar");
            } else {
                reject_contact(entity, "mortar", "nonlinear static");
            }
        } else {
            const std::string line =
                "prepare: " + contact_label(entity) +
                " has no contact type (general/tie/mortar); the definition has no "
                "assembled contribution";
            spdlog::error("{}", line);
            result.errors.push_back(line);
        }
    }
    plan.tie.count = plan.tie.entries.size();
    plan.general_contact.count = plan.general_contact.entries.size();
    plan.mortar_contact.count = plan.mortar_contact.entries.size();

    // 6) 服务载荷与指定位移: 记录进入离散问题的家族与数量 (可读说明的来源)。
    {
        std::unordered_map<entt::entity, std::size_t> spc_node_counts;
        for (auto node : registry.view<Component::AppliedBoundaryRef>()) {
            for (const auto boundary :
                 registry.get<Component::AppliedBoundaryRef>(node).boundary_entities) {
                ++spc_node_counts[boundary];
            }
        }
        for (auto entity : registry.view<Component::BoundarySPC>()) {
            const auto& spc = registry.get<Component::BoundarySPC>(entity);
            std::string entry = "boundary";
            if (const auto* id = registry.try_get<Component::BoundaryID>(entity)) {
                entry += " bid " + std::to_string(id->value);
            }
            entry += ": dof '" + spc.dof + "' = " + std::to_string(spc.value);
            if (spc.curve_entity != entt::null) entry += " (amplitude curve)";
            const auto it = spc_node_counts.find(entity);
            entry += ", " + std::to_string(it == spc_node_counts.end() ? 0 : it->second) +
                     " node(s)";
            plan.spc.entries.push_back(std::move(entry));
        }
        plan.spc.count = plan.spc.entries.size();
    }
    auto collect_loads = [&](ContributionBinding& target, auto view) {
        for (auto entity : view) {
            (void)entity;
            target.entries.push_back("declared load");
        }
        target.count = target.entries.size();
    };
    collect_loads(plan.nodal_loads, registry.view<Component::NodalLoad>());
    plan.nodal_load_bindings = LoadSystem::bind_nodal_loads(registry);
    // One definition can target many nodes. Check coverage by entity, not totals.
    std::unordered_map<entt::entity, std::size_t> bound_nodes;
    for (const auto& binding : plan.nodal_load_bindings) {
        if (registry.all_of<Component::Position>(binding.node)) ++bound_nodes[binding.load];
        else reject_binding("nodal load target has no position");
    }
    const auto load_label = [&registry](entt::entity entity) {
        const auto* id = registry.try_get<Component::LoadID>(entity);
        return id ? "load " + std::to_string(id->value) : std::string("load");
    };
    for (auto load : registry.view<Component::NodalLoad>()) {
        const auto& force = registry.get<Component::NodalLoad>(load);
        // The generic mask parser also sees the 'x' in 'rx'. A moment is not a force.
        std::string dof = force.dof;
        std::transform(dof.begin(), dof.end(), dof.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (!bound_nodes.count(load) ||
            (dof != "all" && dof.find_first_not_of("xyz123, \t") != std::string::npos)) {
            reject_binding(load_label(load) + " requires a node target and translational dofs"
                           " (got '" + force.dof + "')");
        }
    }
    for (auto load : registry.view<Component::BaseAccelerationLoad>()) {
        reject_binding(load_label(load) + " declares unsupported base acceleration");
    }
    std::vector<std::string> pressure_errors;
    plan.surface_pressures = LoadSystem::bind_surface_pressures(registry, pressure_errors);
    for (const auto& error : pressure_errors) {
        const std::string line = "prepare: " + error;
        spdlog::error("{}", line);
        result.errors.push_back(line);
    }
    for (const auto& binding : plan.surface_pressures) {
        const auto* id = registry.try_get<Component::LoadID>(binding.load);
        const std::string name = id != nullptr ? "load " + std::to_string(id->value) : "load";
        plan.pressure_loads.entries.push_back(
            name + ": " + std::to_string(binding.faces.size()) + " bound face(s)");
    }
    plan.pressure_loads.count = plan.surface_pressures.size();
    collect_loads(plan.base_acceleration, registry.view<Component::BaseAccelerationLoad>());

    // 6.5) 显式分析只能兑现齐次 SPC: 积分器把约束自由度的加速度清零,
    //      非零指定位移 (含幅值曲线驱动的非零值) 与不含平动分量的约束都会被
    //      静默忽略。必须在准备阶段拒绝, 而不是悄悄改变用户声明的问题 (P6)。
    if (analysis == formulation::AnalysisKind::Explicit) {
        const entt::entity analysis_entity = data_context.analysis_entity;
        if (analysis_entity != entt::null && registry.valid(analysis_entity) &&
            registry.all_of<Component::Nlgeom>(analysis_entity) &&
            registry.get<Component::Nlgeom>(analysis_entity).value) {
            const std::string line =
                "prepare: explicit analysis declares NLGEOM=YES, which cannot be "
                "applied: explicit internal forces use small-strain total-displacement "
                "kernels, and no nonlinear explicit operator is implemented; set "
                "NLGEOM=NO or choose an implicit analysis";
            spdlog::error("{}", line);
            result.errors.push_back(line);
        }
        for (auto entity : registry.view<Component::BoundarySPC>()) {
            const auto& spc = registry.get<Component::BoundarySPC>(entity);
            std::string why;
            if (spc.value != 0.0) {
                why = "prescribes the nonzero displacement " + std::to_string(spc.value);
            } else if (spc.dof_mask == 0 && Component::parse_dof_mask(spc.dof) == 0) {
                why = "constrains no translational dof";
            }
            if (why.empty()) continue;

            std::string label = "boundary";
            if (const auto* id = registry.try_get<Component::BoundaryID>(entity)) {
                label += " bid " + std::to_string(id->value);
            }
            const std::string line =
                "prepare: " + label + " (dof '" + spc.dof + "') " + why + ", which " +
                formulation::analysis_name(analysis) +
                " cannot apply (implemented: homogeneous SPC, constrained acceleration "
                "set to zero); set the value to 0 and constrain translational dofs, "
                "or choose an implicit analysis";
            spdlog::error("{}", line);
            result.errors.push_back(line);
        }
    }

    // 6.6) 分析参数与空模型: 可在准备阶段判定的非法输入直接拒绝 (P6)。
    {
        const auto reject = [&result](const std::string& what) {
            const std::string line = "prepare: " + what;
            spdlog::error("{}", line);
            result.errors.push_back(line);
        };
        if (plan.elements.empty()) {
            reject("the model has no element; there is nothing to solve");
        }
        const entt::entity analysis_entity = data_context.analysis_entity;
        if (analysis_entity != entt::null && registry.valid(analysis_entity)) {
            if (analysis == formulation::AnalysisKind::NonlinearStatic) {
                // 非线性静力的时间控制由 bind_nonlinear_static_control 统一解析与
                // 校验 (唯一来源是 analysis_entity), 这里不再重复判定。
            } else {
                if (const auto* end = registry.try_get<Component::EndTime>(analysis_entity)) {
                    if (!is_finite(end->value) || !(end->value > 0.0)) {
                        reject("analysis end time must be positive (got " +
                               std::to_string(end->value) + ")");
                    }
                }
                if (const auto* dt =
                        registry.try_get<Component::FixedTimeStep>(analysis_entity)) {
                    if (!is_finite(dt->value) || !(dt->value > 0.0)) {
                        reject("analysis time step must be positive (got " +
                               std::to_string(dt->value) + ")");
                    }
                }
            }
            if (analysis == formulation::AnalysisKind::Modal) {
                if (const auto* modes =
                        registry.try_get<Component::NumEigenvalues>(analysis_entity)) {
                    if (modes->value <= 0) {
                        reject("requested eigenvalue count must be positive (got " +
                               std::to_string(modes->value) + ")");
                    }
                }
            }
        }
        if (analysis == formulation::AnalysisKind::NonlinearStatic) {
            const std::size_t errors_before = result.errors.size();
            bind_nonlinear_static_control(registry, analysis_entity,
                                          plan.nonlinear_static, reject);
            plan.nonlinear_static_bound = result.errors.size() == errors_before;
        }
        const entt::entity output_entity = data_context.output_entity;
        if (output_entity != entt::null && registry.valid(output_entity)) {
            if (const auto* interval =
                    registry.try_get<Component::OutputIntervalTime>(output_entity)) {
                if (!is_finite(interval->interval_time) || !(interval->interval_time > 0.0)) {
                    reject("output interval must be positive (got " +
                           std::to_string(interval->interval_time) + ")");
                }
            }
        }
    }

    if (!result.errors.empty()) {
        spdlog::error("PrepareAnalysis: {} problem(s); analysis and result export aborted.",
                      result.errors.size());
        return result;
    }
    // 7) 物化离散问题: 自由度映射、接触/Tie 集合与 dof 空间约束行。
    //    顺序固定: Tie ADJUST 改写参考几何, 必须先于所有按参考几何冻结的绑定
    //    (penalty tie 对、接触搜索单元尺寸、质量与刚度装配)。
    {
        DofNumberingSystem::build_dof_map(registry);
        if (!registry.ctx().contains<DofMap>()) {
            const std::string line = "prepare: failed to build the DOF map";
            spdlog::error("{}", line);
            result.errors.push_back(line);
            return result;
        }
        const DofMap& dof_map = registry.ctx().get<DofMap>();
        const int ndof = dof_map.num_total_dofs;

        const auto materialize = [&](const char* what, bool ok) {
            if (ok) return true;
            const std::string line = std::string("prepare: ") + what + " failed";
            spdlog::error("{}", line);
            result.errors.push_back(line);
            return false;
        };
        const ContactPreprocessor::GeometryBindingResolver tie_geometry_binding =
            [&plan](entt::entity element)
                -> const element::geometry_check::GeometrySpec* {
                const ElementBinding* binding = plan.binding(element);
                if (binding == nullptr || binding->definition == nullptr) return nullptr;
                return formulation::geometry_spec(*binding->definition);
            };
        if (!materialize("mortar tie preprocessing",
                         ContactPreprocessor::build_tie_mortar(registry,
                                                               tie_geometry_binding))) {
            return result;
        }

        if (!materialize("node-to-surface tie preprocessing",
                         ContactPreprocessor::build_tie_node_to_surface(
                             registry, tie_geometry_binding))) {
            return result;
        }

        if (!validate_reference_geometry(registry, plan, result)) {
            return result;
        }

        if (!materialize("tie preprocessing", ContactPreprocessor::build_tie_pairs(registry)) ||
            !materialize("contact preprocessing", ContactPreprocessor::build_contact_surfaces(registry)) ||
            !materialize("mortar contact preprocessing", ContactPreprocessor::build_mortar_surfaces(registry))) {
            return result;
        }

        // SPC 绑定: 采集与自由度编号相关, 各 runner 只决定如何施加数值。
        plan.spc_binding = SpcInfo::build(registry, ndof);

        // Mortar tie 的 dof 空间约束行与保留间隙行 (NLGEOM)。
        plan.tie_mortar_rows =
            ContactPreprocessor::build_tie_mortar_scalar_rows(registry, dof_map);
        // 点面绑定的 dof 空间约束行 (与面面绑定共用同一消元)。
        plan.tie_node_rows =
            ContactPreprocessor::build_tie_node_scalar_rows(registry, dof_map);
        std::vector<int> prescribed_dofs;
        for (int d = 0; d < ndof; ++d) {
            if (d < static_cast<int>(plan.spc_binding.is_constrained.size()) &&
                plan.spc_binding.is_constrained[static_cast<size_t>(d)]) {
                prescribed_dofs.push_back(d);
            }
        }
        plan.tie_gap = tiegap::build(registry, dof_map, prescribed_dofs);
    }

    // 4) Readable selection summary (traces which formula was chosen and why).
    spdlog::info("PrepareAnalysis: {} element(s) bound in {} formulation group(s)",
                 plan.elements.size(), groups.size());
    for (const auto& [name, group] : groups) {
        const std::string line =
            "  " + name + ": " + std::to_string(group.count) + " element(s), " +
            std::to_string(group.integration_points) + " integration point(s), " +
            (group.derived_legacy ? "identity derived from legacy integration points"
                                  : "identity declared by the input") +
            ", source " + (group.source.empty() ? std::string("input") : group.source);
        spdlog::info("{}", line);
        plan.summary.push_back(line);
    }

    // 离散问题的约束/载荷绑定 (可读说明: 本次分析实际会兑现什么)。
    auto summarize = [&plan](const char* label, const ContributionBinding& binding) {
        std::string line =
            "  " + std::string(label) + ": " + std::to_string(binding.count) +
            " definition(s)";
        for (const auto& entry : binding.entries) line += "; " + entry;
        spdlog::info("{}", line);
        plan.summary.push_back(line);
    };
    {
        // 本构绑定: 每个单元的准备结果已记录材料实体与内核, 这里按材料家族汇总。
        std::map<std::string, std::size_t> families;
        for (const auto& binding : plan.elements) {
            const char* family =
                binding.material.law == MaterialLaw::Hyperfoam ? "hyperfoam"
                : binding.material.law == MaterialLaw::ReducedPolynomial ? "hyperelastic"
                : binding.material.law == MaterialLaw::LinearElastic ? "linear elastic"
                                                                     : "unbound";
            families[family] += 1;
        }
        for (const auto& [family, count] : families) {
            const std::string line =
                "  material: " + family + " for " + std::to_string(count) +
                " element(s)";
            spdlog::info("{}", line);
            plan.summary.push_back(line);
        }
    }
    summarize("SPC", plan.spc);
    summarize("tie", plan.tie);
    summarize("general contact", plan.general_contact);
    summarize("mortar contact", plan.mortar_contact);
    summarize("nodal loads", plan.nodal_loads);
    summarize("surface pressures", plan.pressure_loads);
    summarize("base acceleration", plan.base_acceleration);

    // 实际计算绑定摘要: --explain 报告的是这些绑定, 而不仅是声明计数。
    {
        std::size_t constrained = 0;
        for (char flag : plan.spc_binding.is_constrained) {
            constrained += (flag != 0) ? 1 : 0;
        }
        const std::string line =
            "  bound: " + std::to_string(constrained) + " constrained dof(s) of " +
            std::to_string(plan.spc_binding.is_constrained.size()) + "; " +
            std::to_string(plan.nodal_load_bindings.size()) + " nodal load binding(s); " +
            std::to_string(plan.tie_mortar_rows.size()) + " mortar tie row(s); " +
            std::to_string(plan.tie_node_rows.size()) + " node-to-surface tie row(s); " +
            std::to_string(plan.tie_gap.rows.size()) + " retained-gap tie row(s)";
        spdlog::info("{}", line);
        plan.summary.push_back(line);
    }

    registry.ctx().emplace<SolvePlan>(std::move(plan));
    guard.published = true;
    result.ok = true;
    return result;
}

const SolvePlan* plan(const entt::registry& registry) {
    return registry.ctx().contains<SolvePlan>() ? &registry.ctx().get<SolvePlan>()
                                                : nullptr;
}

void clear_plan(entt::registry& registry) {
    if (registry.ctx().contains<SolvePlan>()) {
        registry.ctx().erase<SolvePlan>();
    }
}

}  // namespace prepare
