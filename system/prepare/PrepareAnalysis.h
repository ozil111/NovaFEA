// system/prepare/PrepareAnalysis.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <entt/entt.hpp>

#include "element/FormulationRegistry.h"
#include "load/LoadSystem.h"
#include "SpcConstraints.h"
#include "contact/TieMortar.h"
#include "contact/TieGapRuntime.h"

struct DataContext;

/**
 * @brief Analysis preparation: bind the discrete problem before any assembly
 * @details Design principle P6: the analysis declares the capabilities it
 *          needs, every element is resolved to a formulation, and incompatible
 *          combinations are rejected here — with the input object and its
 *          source — instead of surfacing as zero-stiffness rows, skipped
 *          elements or a singular solve later.
 *
 *          The result is a SolvePlan stored in registry.ctx(). Assembly,
 *          nonlinear residual/tangent, lumped mass and (later) the remaining
 *          consumers read the same binding instead of re-deriving the
 *          formulation from IntegrationPoints.
 */
namespace prepare {

/// Explicit constitutive law bound to an element (P1/P6).
enum class MaterialLaw {
    None,
    LinearElastic,
    ReducedPolynomial,
    Hyperfoam,
};

/// Material bound to an element, resolved during preparation.
struct MaterialBinding {
    entt::entity material = entt::null;
    bool linear_elastic = false;
    bool hyperelastic = false;
    bool hyperfoam = false;
    MaterialLaw law = MaterialLaw::None;
};

struct ElementBinding {
    entt::entity element = entt::null;
    const formulation::Definition* definition = nullptr;
    int integration_points = 1;
    /// true when the formulation name was derived from the legacy
    /// IntegrationPoints representation (no explicit identity in the input).
    bool derived_legacy = false;
    std::string source;  ///< input location, e.g. "*ELEMENT,TYPE=C3D8 (line 42)"
    /// Discrete-problem binding consumed by assembly: the material and the
    /// kernel selected for it. Assembly must not re-derive these.
    MaterialBinding material;
    formulation::NonlinearKernel nonlinear_kernel = formulation::NonlinearKernel::None;
    /// true when the selected UL/TL kinematic came from an explicit request
    /// (false when it came from the formulation's default rule).
    bool kinematic_explicit = false;
    formulation::StiffnessKernel stiffness_kernel = formulation::StiffnessKernel::None;
    formulation::MassKernel mass_kernel = formulation::MassKernel::None;
    formulation::ForceKernel force_kernel = formulation::ForceKernel::None;
    /// 该内核是否实现几何切线应力来源选择 (element::GeometryStressSource)。
    /// 装配层只向声明支持的内核传递该请求; 其余内核沿用自身切线规则。
    bool geometry_stress_source_supported = false;
};

/// One family of model declarations entering the discrete problem.
struct ContributionBinding {
    std::size_t count = 0;
    std::vector<std::string> entries;  ///< human-readable, one per definition
};

/// Which constraint families an analysis can actually apply.
struct ConstraintSupport {
    bool tie = false;
    bool general_contact = false;
    bool mortar_contact = false;
};

/**
 * @brief 非线性静力的增量推进规则 (准备阶段已解析默认值并校验)
 * @details 模型声明来自 *STATIC 数据行 (初始/最小/最大增量、总时长) 与
 *          *STATIC, DIRECT。initial_dt 已按既有语义归一: 缺省或超过总时长
 *          时取总时长, 再受最大增量约束。runner 只消费, 不再自行遍历模型。
 */
struct IncrementControl {
    double endtime = 1.0;
    double initial_dt = 0.1;
    double min_dt = 1.0e-5;
    double max_dt = 1.0;
    bool direct = false;
};

/**
 * @brief 平衡迭代收敛判据 (Abaqus/Standard 公开判据)
 * @details declared=false 表示模型没有声明该判据, 求解器沿用原有紧容差判据
 *          (旧 JSON 的兼容行为)。声明时所有比值必须为有限正数或非负数,
 *          非法值在准备阶段拒绝, 不再由求解阶段静默采用默认值。
 */
struct ConvergenceControl {
    bool declared = false;
    double residual_ratio = 5.0e-3;        // R_n
    double correction_ratio = 1.0e-2;      // C_n
    double initial_avg_flux = 1.0e-2;      // q_0
    double user_avg_flux = 0.0;            // q_u; <=0 表示未指定
    double flux_epsilon = 1.0e-5;          // eps
    double zero_flux_residual = 1.0e-5;    // 零通量残差判据
    double zero_flux_correction = 1.0e-3;  // C_eps
    double linear_residual_ratio = 1.0e-8; // R_l
};

/**
 * @brief 增量初值外推规则 (*STEP, EXTRAPOLATION 与 *CONTROLS 的 D_E)
 * @details 只支持线性外推与关闭; PARABOLIC 等未实现的形式由解析阶段记录
 *          Error, 准备阶段据此拒绝, 不再降级为线性外推。
 */
struct ExtrapolationControl {
    bool enabled = false;
    double min_increment_ratio = 0.1;
};

/// *STEP, UNSYMM 的请求策略 (三态) 与本分析步解析后的有效压力切线策略。
enum class UnsymmPolicy {
    Auto,
    Symmetric,
    Unsymmetric,
};

struct UnsymmControl {
    UnsymmPolicy requested = UnsymmPolicy::Auto;
    /// 压力切线是否使用完整 (非对称) 导数; false 时压力切线取算术平均。
    bool use_full_pressure_tangent = false;
};

/// 用户声明的精确输出时刻间隔 (*OUTPUT, TIME INTERVAL; 空表示无此要求)。
struct ExactOutputTimes {
    std::vector<double> intervals;
};

/// 非线性静力在准备阶段确定的分析控制配置。
struct NonlinearStaticControl {
    IncrementControl increment;
    ConvergenceControl convergence;
    ExtrapolationControl extrapolation;
    UnsymmControl unsymm;
    ExactOutputTimes output_times;
};

struct SolvePlan {
    formulation::AnalysisKind analysis = formulation::AnalysisKind::LinearStatic;
    std::uint32_t required_capabilities = formulation::kNone;
    std::vector<ElementBinding> elements;
    std::unordered_map<entt::entity, std::size_t> element_index;
    /// Human-readable selection summary (one line per distinct formulation).
    std::vector<std::string> summary;

    // Discrete contributions bound before assembly (P6): what the analysis
    // will actually apply, and service loads/constraints that enter it.
    ConstraintSupport support;
    ContributionBinding spc;
    ContributionBinding tie;
    ContributionBinding general_contact;
    ContributionBinding mortar_contact;
    ContributionBinding nodal_loads;
    ContributionBinding pressure_loads;
    std::vector<SurfacePressureBinding> surface_pressures;
    ContributionBinding base_acceleration;

    // 实际计算绑定 (P6): 一旦在准备阶段确定, 后续模块只消费这些绑定, 不再
    // 重新解释模型。
    SpcInfo spc_binding;  ///< 需要 DofMap; 各 runner 只决定如何施加数值
    std::vector<NodalLoadBinding> nodal_load_bindings;
    std::vector<tiemortar::TieRow> tie_mortar_rows;
    std::vector<tiemortar::TieRow> tie_node_rows;  ///< node-to-surface tie rows
    tiegap::Data tie_gap;

    /// 非线性静力的分析控制 (仅 NonlinearStatic 绑定; 其余分析保持默认且不被消费)。
    NonlinearStaticControl nonlinear_static;
    /// 该计划是否绑定了非线性静力控制 (非线性静力 runner 必须为 true)。
    bool nonlinear_static_bound = false;

    const ElementBinding* binding(entt::entity element) const {
        const auto it = element_index.find(element);
        return it == element_index.end() ? nullptr : &elements[it->second];
    }
};

struct Result {
    bool ok = false;
    /// Every rejection, already formatted with stage/object/formulation/analysis.
    std::vector<std::string> errors;
};

/**
 * @brief Resolve the discrete problem and store the SolvePlan in ctx()
 * @details Steps: promote parse-time Error diagnostics; ensure TopologyData;
 *          resolve every element's formulation; check the requested analysis
 *          and material capabilities; bind kernels; build the DofMap, the
 *          contact/tie collections (including a Tie ADJUST reference-geometry
 *          correction) and the dof-space constraint rows; log a readable
 *          summary.
 *
 *          A stored SolvePlan is always complete: its presence means every
 *          consumer may read it without re-deriving anything. --explain and the
 *          solve path therefore observe the same discrete problem.
 *
 *          On failure the registry is left without a SolvePlan and the caller
 *          must abort before solving or exporting results.
 */
Result prepare(DataContext& data_context, formulation::AnalysisKind analysis);

/// Stored plan, or nullptr when preparation has not run or has failed.
const SolvePlan* plan(const entt::registry& registry);

/// Restore pre-ADJUST geometry and forget all solver data before editing declarations.
void invalidate_model(entt::registry& registry);

/// Remove a stale plan (e.g. before re-preparing a mutated model).
void clear_plan(entt::registry& registry);

}  // namespace prepare
