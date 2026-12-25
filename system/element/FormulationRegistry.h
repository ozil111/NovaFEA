// system/element/FormulationRegistry.h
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

#include <entt/entt.hpp>

/**
 * @brief Element formulation registry: the single callable registration point
 * @details Design principle P6: an analysis declares what it needs, a
 *          formulation declares what it provides. This table is the only place
 *          that answers "which kernel does this element formulation use" for
 *          each analysis; assembly, nonlinear residual/tangent, lumped mass,
 *          internal force and result export read it instead of re-deriving the
 *          formulation from the integration-point count.
 *
 *          Identity (P1): the topology id (Component::ElementType, e.g. 308 =
 *          Hex8) and the formulation name (Component::ElementFormulation, e.g.
 *          "C3D8" vs "C3D8R") are distinct. The same topology can back several
 *          formulations with different discrete approximations.
 *
 *          Recognised-but-unsupported formulations (C3D8H, C3D10M, ...)
 *          are listed separately so preparation can reject them with the input
 *          name instead of silently substituting a neighbouring formula.
 */
namespace element::geometry_check {
struct GeometrySpec;
}

namespace formulation {

/// Analysis kinds that consume element capabilities.
enum class AnalysisKind {
    LinearStatic,
    NonlinearStatic,
    Modal,
    Explicit,
};

/// Capability bits declared by a formulation and required by an analysis.
enum Capability : std::uint32_t {
    kNone            = 0u,
    kLinearStiffness = 1u << 0,  ///< small-strain stiffness matrix
    kResidual        = 1u << 1,  ///< nonlinear internal force
    kTangent         = 1u << 2,  ///< consistent tangent of the residual
    kLumpedMass      = 1u << 3,  ///< lumped nodal mass contribution
    kInternalForce   = 1u << 4,  ///< small-strain internal force (explicit)
};

/// Material families a formulation can consume.
enum MaterialBit : unsigned {
    kLinearElastic = 1u << 0,
    kHyperelastic  = 1u << 1,  ///< ReducedPolynomial
    kHyperfoam     = 1u << 2,  ///< Hyperfoam direct coefficients
};

/// Concrete kernel bound to a formulation capability (consumers switch on it).
enum class StiffnessKernel { None, C3D8R, C3D8, C3D8I, Tet4, Tet10, Hex20, C3D6 };
enum class MassKernel { None, Hex8, Tet4, Wedge6 };
enum class ForceKernel { None, C3D8R, Tet4 };
enum class NonlinearKernel {
    None,
    C3D8RLinearElastic,   ///< C3D8R large deformation, MAT_MODEL=0
    C3D8RHyperelastic,    ///< C3D8R large deformation, ReducedPolynomial
    C3D8Full,             ///< C3D8 full integration, per-IP history
    C3D8ILinearElastic,   ///< C3D8I large deformation, per-IP history
    Tet4LinearElastic,    ///< C3D4 Hughes-Winget incremental Cauchy
    Tet4Hyperfoam,        ///< C3D4 total-Lagrange Hyperfoam
    Tet10LinearElastic,   ///< C3D10 large deformation, 4 Gauss points, per-IP history
    Hex20LinearElastic,   ///< C3D20 large deformation, 27 Gauss points, per-IP history
};

struct Definition {
    const char* name;
    const char* abaqus_type;      ///< canonical Abaqus spelling for export
    int topology_type_id;         ///< Component::ElementType::type_id
    int nodes;
    int integration_points;       ///< canonical integration rule
    std::uint32_t capabilities;   ///< Capability bits
    unsigned materials;           ///< MaterialBit mask
    StiffnessKernel stiffness;
    MassKernel mass;
    ForceKernel internal_force;
    NonlinearKernel nonlinear;
    /// 该公式使用的几何映射声明访问器 (采样点与形函数), 供统一几何检查消费。
    /// 存函数指针以保持 kDefinitions 为常量表达式; 具体声明由单元模块拥有。
    const element::geometry_check::GeometrySpec& (*geometry)() = nullptr;
};

/**
 * @brief 按公式对象查找几何声明
 * @details 唯一来源是 Definition::geometry; 消费者应直接使用已选定的
 *          Definition, 不按拓扑重新选择公式。底层 ElementGeometryCheck
 *          算子本身不引用任何具体单元。
 */
inline const element::geometry_check::GeometrySpec* geometry_spec(
    const Definition& definition) {
    return definition.geometry != nullptr ? &definition.geometry() : nullptr;
}

/// All formulations that have at least one kernel.
const Definition* all(std::size_t* count);

/// Look up by formulation name (case-insensitive, e.g. "C3D8R").
const Definition* find(const std::string& name);

/// Look up by Abaqus element type string (e.g. "C3D8R").
const Definition* find_by_abaqus_type(const std::string& type);

/// Look up by Simdroid solid formulation name (e.g. "Hex8RPH").
const Definition* find_by_simdroid_formulation(const std::string& name);

/**
 * @brief Recognised element type string with no kernel in this build
 * @return true when `abaqus_type` is a known solid formulation that is not in
 *         the supported table; `reason` explains what is missing.
 */
bool recognized_unsupported(const std::string& abaqus_type, std::string* reason);

/**
 * @brief Derive a formulation name from topology + integration points (legacy)
 * @details Compatibility path for inputs that carry no explicit formulation
 *          (existing JSONC `property.integration_network`, Simdroid decks).
 *          Returns false with `why` when the combination is not representable.
 */
bool derive_legacy(int topology_type_id, int integration_points,
                   std::string* name, std::string* why);

/// Capability mask required by an analysis.
std::uint32_t required_capabilities(AnalysisKind kind);

/**
 * @brief Check a declared integration rule against a formulation
 * @details The formulation identity (e.g. C3D8R) fixes the rule the kernels
 *          implement. A declaration that pairs C3D8R with 8 integration points
 *          is inconsistent and must be reported instead of silently using one
 *          of the two.
 */
bool integration_rule_compatible(const Definition& definition, int integration_points);

/// Material mask required by an analysis in addition to the formulation mask.
unsigned required_materials(AnalysisKind kind);

const char* analysis_name(AnalysisKind kind);

std::string capabilities_text(std::uint32_t capabilities);

/**
 * @brief Check a formulation against an analysis and the bound material
 * @param definition resolved formulation
 * @param kind requested analysis
 * @param has_linear_elastic material entity has LinearElasticParams
 * @param has_hyperelastic  material entity has ReducedPolynomialParams
 * @param has_hyperfoam     material entity has HyperfoamParams
 * @param why failure reason (receives a human-readable explanation)
 */
bool check(const Definition& definition, AnalysisKind kind, bool has_linear_elastic,
           bool has_hyperelastic, bool has_hyperfoam, std::string* why);

/**
 * @brief Resolve the formulation identity of an element entity
 * @details Uses Component::ElementFormulation when present; otherwise derives
 *          the legacy interpretation from Component::ElementType +
 *          PropertyRef -> IntegrationPoints and records `legacy=true`.
 * @return nullptr when neither route yields a supported formulation (`why`
 *         explains the rejection and `subject` names the element).
 */
const Definition* resolve_element(const entt::registry& registry, entt::entity element,
                                  bool* legacy, std::string* why);

/**
 * @brief Nonlinear kernel bound to a formulation for the bound material
 * @details C3D8R has two nonlinear kernels (linear-elastic and hyperelastic)
 *          and C3D4 has two (linear-elastic and hyperfoam); every other
 *          formulation has one or none. Preparation guarantees the material is
 *          supported before this is consulted, so a mismatch here is a
 *          defensive error.
 */
NonlinearKernel nonlinear_kernel_for(const Definition& definition, bool hyperelastic,
                                     bool hyperfoam);

/**
 * @brief 该非线性内核是否实现几何切线应力来源选择
 * @details 公共数值语义见 element::GeometryStressSource。实现该选择的内核
 *          按分析流程的请求区分几何切线的应力来源; 未实现的内核沿用自身的
 *          切线规则 (解析均值场切线、FD 切线等), 分析流程不得向其传递该
 *          请求。准备阶段据此绑定, 装配层据此传递 (P4/P6)。
 */
bool supports_geometry_stress_source(NonlinearKernel kernel);

/// Formulation name of an element entity (empty when absent).
std::string element_formulation_name(const entt::registry& registry, entt::entity element);

/**
 * @brief Integration rule recorded for an element
 * @details Component::ElementFormulation when present, otherwise the legacy
 *          element -> PropertyRef -> SolidProperty + IntegrationPoints chain
 *          (default 1 = reduced integration).
 */
int element_integration_points(const entt::registry& registry, entt::entity element);

}  // namespace formulation
