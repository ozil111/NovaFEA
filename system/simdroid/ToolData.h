// ToolData.h
/**
 * Tool-side attached data for the Simdroid auxiliary tools.
 *
 * These structures are stored in the EnTT registry context (registry.ctx())
 * and belong exclusively to the model-inspection / editing toolchain
 * (parser_simdroid, exporter_simdroid, remesh, TUI). The solver does not
 * read or write them.
 */
#pragma once

#include <string>
#include <unordered_map>
#include <entt/entt.hpp>
#include "nlohmann/json.hpp"

/**
 * @brief Simdroid Blueprint (complete copy of original control.json)
 * @details Used during export to preserve data fields that we did not parse
 * or understand. Implements Round-trip Fidelity: save the original JSON
 * during import, then write ECS modifications back onto this blueprint.
 *
 * Lifecycle invariant: because this is tool-side attached data in the
 * registry context, clearing it is the responsibility of the tool session
 * layer (AppSession::clear_data()), NOT DataContext::clear(). Batch solver
 * flows never create a blueprint.
 */
struct SimdroidBlueprint {
    nlohmann::json json;
};

/**
 * @brief Curve name <-> entity mapping (time curves / material test curves)
 * @details Filled while parsing Simdroid "Function" definitions and consumed
 * when resolving curve references in materials, loads and constraints, and
 * when exporting curve entity references back to names.
 */
struct CurveNameMap {
    std::unordered_map<std::string, entt::entity> name_to_entity;
    std::unordered_map<entt::entity, std::string> entity_to_name;
};
