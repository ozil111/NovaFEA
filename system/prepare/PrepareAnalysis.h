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

/// Material bound to an element, resolved during preparation.
struct MaterialBinding {
    entt::entity material = entt::null;
    bool linear_elastic = false;
    bool hyperelastic = false;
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
    formulation::StiffnessKernel stiffness_kernel = formulation::StiffnessKernel::None;
    formulation::MassKernel mass_kernel = formulation::MassKernel::None;
    formulation::ForceKernel force_kernel = formulation::ForceKernel::None;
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
    tiegap::Data tie_gap;
    /// 接触/Tie 集合已由准备阶段物化 (registry.ctx() 中的
    /// ContactSurfaceCollection / MortarSurfaceCollection / TiePairCollection /
    /// TieMortarCollection 属于本次离散问题), runner 不得重复构建。
    bool contact_materialized = false;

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
 * @brief How far preparation materializes the discrete problem
 * @details BindOnly resolves and validates every binding without side effects
 *          on the model geometry or the derived collections — this is what
 *          --explain uses. Materialize additionally builds the DofMap, the
 *          contact/tie collections (including a Tie ADJUST reference-geometry
 *          correction) and the dof-space constraint rows the runners consume.
 */
enum class PrepareMode {
    BindOnly,
    Materialize,
};

/**
 * @brief Resolve the discrete problem and store the SolvePlan in ctx()
 * @details Steps: promote parse-time Error diagnostics; ensure TopologyData;
 *          resolve every element's formulation; check the requested analysis
 *          and material capabilities; bind kernels and log a readable summary.
 *          On failure the registry is left without a SolvePlan and the caller
 *          must abort before solving or exporting results.
 */
Result prepare(DataContext& data_context, formulation::AnalysisKind analysis,
               PrepareMode mode = PrepareMode::Materialize);

/// Stored plan, or nullptr when preparation has not run (transitional paths).
const SolvePlan* plan(const entt::registry& registry);

/// Remove a stale plan (e.g. before re-preparing a mutated model).
void clear_plan(entt::registry& registry);

}  // namespace prepare
