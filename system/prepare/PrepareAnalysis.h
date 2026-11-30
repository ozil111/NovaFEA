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

struct ElementBinding {
    entt::entity element = entt::null;
    const formulation::Definition* definition = nullptr;
    int integration_points = 1;
    /// true when the formulation name was derived from the legacy
    /// IntegrationPoints representation (no explicit identity in the input).
    bool derived_legacy = false;
    std::string source;  ///< input location, e.g. "*ELEMENT,TYPE=C3D8 (line 42)"
};

struct SolvePlan {
    formulation::AnalysisKind analysis = formulation::AnalysisKind::LinearStatic;
    std::uint32_t required_capabilities = formulation::kNone;
    std::vector<ElementBinding> elements;
    std::unordered_map<entt::entity, std::size_t> element_index;
    /// Human-readable selection summary (one line per distinct formulation).
    std::vector<std::string> summary;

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
 *          and material capabilities; bind kernels and log a readable summary.
 *          On failure the registry is left without a SolvePlan and the caller
 *          must abort before solving or exporting results.
 */
Result prepare(DataContext& data_context, formulation::AnalysisKind analysis);

/// Stored plan, or nullptr when preparation has not run (transitional paths).
const SolvePlan* plan(const entt::registry& registry);

/// Remove a stale plan (e.g. before re-preparing a mutated model).
void clear_plan(entt::registry& registry);

}  // namespace prepare
