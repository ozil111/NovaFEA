// system/element/FormulationRegistry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "FormulationRegistry.h"

#include "components/mesh_components.h"
#include "components/property_components.h"
#include "c3d6/C3D6Geometry.h"
#include "hex20/Hex20Geometry.h"
#include "hex8/Hex8Geometry.h"
#include "tet10/Tet10Geometry.h"
#include "tet4/Tet4Geometry.h"

#include <algorithm>
#include <cctype>
#include <string_view>
#include <unordered_map>

namespace formulation {

namespace {

std::string to_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return s;
}

constexpr Definition kDefinitions[] = {
    // C3D8: full integration hex8. Linear/nonlinear stiffness; no small-strain
    // internal-force kernel (explicit path only implemented for reduced).
    {"C3D8", "C3D8", 308, 8, 8,
     kLinearStiffness | kResidual | kTangent | kLumpedMass,
     kLinearElastic | kHyperelastic | kHyperfoam,
     StiffnessKernel::C3D8, MassKernel::Hex8, ForceKernel::None,
     NonlinearKernel::C3D8Full, &element::hex8::geometry_spec},

    // C3D8I: 8-node brick with incompatible modes (13 internal dofs).
    // Large deformation uses the c3d8i_lg kernel: 8 Gauss points with
    // per-IP Cauchy stress history, the incompatible modes evaluated on the
    // trial configuration and condensed per residual evaluation. C3D8ILGState also stores
    // the accumulated enhanced deformation gradient for strain output.
    // Lumped mass uses the standard 8-node brick shape functions: the
    // incompatible modes change the stiffness condensation only, not inertia.
    {"C3D8I", "C3D8I", 308, 8, 8,
     kLinearStiffness | kResidual | kTangent | kLumpedMass,
     kLinearElastic,
     StiffnessKernel::C3D8I, MassKernel::Hex8, ForceKernel::None,
     NonlinearKernel::C3D8ILinearElastic, &element::hex8::geometry_spec},

    // C3D8R: single-point EAS hex8 (B-bar + enhanced strain).
    {"C3D8R", "C3D8R", 308, 8, 1,
     kLinearStiffness | kResidual | kTangent | kLumpedMass | kInternalForce,
     kLinearElastic | kHyperelastic | kHyperfoam,
     StiffnessKernel::C3D8R, MassKernel::Hex8, ForceKernel::C3D8R,
     NonlinearKernel::C3D8RLinearElastic, &element::hex8::geometry_spec},

    // C3D4: linear tetrahedron (small strain; NLGEOM selects the UL operator
    // for linear elastic (default) or the TL operator for hyperfoam (default)).
    // Explicit UL/TL requests outside the supported table are rejected.
    {"C3D4", "C3D4", 304, 4, 1,
     kLinearStiffness | kResidual | kTangent | kLumpedMass | kInternalForce,
     kLinearElastic | kHyperfoam,
     StiffnessKernel::Tet4, MassKernel::Tet4, ForceKernel::Tet4,
     NonlinearKernel::Tet4UL, &element::tet4::geometry_spec,
     kLinearElastic, kHyperfoam, KinematicFormulation::Auto},

    // C3D10: 二次四面体。小应变刚度之外，大变形内核 c3d10_lg 提供
    // 4 高斯点 Hughes-Winget 中点增量的残差与解析空间切线 (逐 IP 历史,
    // Component::C3D10LGState)，几何切线的应力来源可按请求选择。
    // 质量与显式内力核仍未实现。
    {"C3D10", "C3D10", 310, 10, 4,
     kLinearStiffness | kResidual | kTangent,
     kLinearElastic,
     StiffnessKernel::Tet10, MassKernel::None, ForceKernel::None,
     NonlinearKernel::Tet10LinearElastic, &element::tet10::geometry_spec},

    // C3D20: 二次六面体。小应变刚度之外，大变形内核 hex20_lg 提供
    // 27 高斯点 Hughes-Winget 中点增量的残差与解析空间切线 (逐 IP 历史,
    // Component::C3D20LGState)，几何切线的应力来源可按请求选择。
    // 质量与显式内力核仍未实现。
    {"C3D20", "C3D20", 320, 20, 27,
     kLinearStiffness | kResidual | kTangent,
     kLinearElastic,
     StiffnessKernel::Hex20, MassKernel::None, ForceKernel::None,
     NonlinearKernel::Hex20LinearElastic, &element::hex20::geometry_spec},

    // C3D6: 6 节点楔形（penta）。Abaqus 积分规则：三角形重心 × 轴向
    // t=±1/√3 两点；集中质量用行和 ρ∫N_i dV。只有小应变刚度与质量核，
    // 大变形（residual/tangent）未实现，由 check() 按能力拒绝。
    {"C3D6", "C3D6", 306, 6, 2,
     kLinearStiffness | kLumpedMass,
     kLinearElastic,
     StiffnessKernel::C3D6, MassKernel::Wedge6, ForceKernel::None,
     NonlinearKernel::None, &element::wedge6::geometry_spec},
};

constexpr std::size_t kDefinitionCount =
    sizeof(kDefinitions) / sizeof(kDefinitions[0]);

static_assert([] {
    for (std::size_t i = 0; i < kDefinitionCount; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (std::string_view(kDefinitions[i].name) == kDefinitions[j].name) return false;
        }
    }
    return true;
}(), "Formulation names must be unique");

static_assert([] {
    for (const auto& d : kDefinitions) {
        if ((d.capabilities & kLinearStiffness) && d.stiffness == StiffnessKernel::None) return false;
        if ((d.capabilities & kLumpedMass) && d.mass == MassKernel::None) return false;
        if ((d.capabilities & kInternalForce) && d.internal_force == ForceKernel::None) return false;
        if ((d.capabilities & (kResidual | kTangent)) && d.nonlinear == NonlinearKernel::None) return false;
    }
    return true;
}(), "Every advertised formulation capability must have a kernel");

static_assert([] {
    for (const auto& d : kDefinitions) {
        if (d.geometry == nullptr) return false;
    }
    return true;
}(), "Every formulation must declare its geometry mapping");

// Abaqus spellings that are recognised as solid element requests but have no
// kernel in this build. Rejecting them by name prevents the silent
// substitution the old `default 308` / `npts > 1` paths performed.
const std::unordered_map<std::string, std::string>& unsupported_solid_types() {
    static const std::unordered_map<std::string, std::string> table = {
        {"C3D8H",  "hybrid hex8 is not implemented"},
        {"C3D10M", "modified quadratic tetrahedron is not implemented"},
        {"C3D10H", "hybrid quadratic tetrahedron is not implemented"},
        {"C3D10I", "incompatible-modes quadratic tetrahedron is not implemented"},
        {"C3D20R", "reduced quadratic hex20 is not implemented"},
        {"C3D20H", "hybrid quadratic hex20 is not implemented"},
        {"C3D6R",  "reduced wedge/penta element is not implemented"},
        {"S3",     "shell formulation is not implemented"},
        {"S3R",    "shell formulation is not implemented"},
        {"STRI3",  "shell formulation is not implemented"},
        {"S4",     "shell formulation is not implemented"},
        {"S4R",    "shell formulation is not implemented"},
        {"S4R5",   "shell formulation is not implemented"},
        {"S8",     "shell formulation is not implemented"},
        {"S8R",    "shell formulation is not implemented"},
        {"S8R5",   "shell formulation is not implemented"},
        {"QUAD4",  "shell formulation is not implemented"},
        {"T3D2",   "truss/beam formulation is not implemented"},
        {"T3D2H",  "truss/beam formulation is not implemented"},
        {"T3D3",   "truss/beam formulation is not implemented"},
        {"B31",    "truss/beam formulation is not implemented"},
        {"B31H",   "truss/beam formulation is not implemented"},
        {"B32",    "truss/beam formulation is not implemented"},
        {"B32H",   "truss/beam formulation is not implemented"},
    };
    return table;
}

}  // namespace

const Definition* all(std::size_t* count) {
    if (count) *count = kDefinitionCount;
    return kDefinitions;
}

const Definition* find(const std::string& name) {
    const std::string key = to_upper(name);
    for (const auto& definition : kDefinitions) {
        if (key == to_upper(definition.name)) return &definition;
    }
    return nullptr;
}

const Definition* find_by_abaqus_type(const std::string& type) {
    const std::string key = to_upper(type);
    for (const auto& definition : kDefinitions) {
        if (key == to_upper(definition.abaqus_type)) return &definition;
    }
    return nullptr;
}

const Definition* find_by_simdroid_formulation(const std::string& name) {
    const std::string key = to_upper(name);
    // Simdroid solid formulation names (see
    // Component::simdroid_solid_formulation_lookup) mapped onto the same
    // identities the Abaqus path uses.
    if (key == "HEX8") return find("C3D8");
    if (key == "HEX8RPH" || key == "HEX8R_EAS" || key == "HEX8R") return find("C3D8R");
    if (key == "TET4") return find("C3D4");
    if (key == "TET10") return find("C3D10");
    if (key == "HEX20") return find("C3D20");
    return find(name);
}

bool recognized_unsupported(const std::string& abaqus_type, std::string* reason) {
    const std::string key = to_upper(abaqus_type);
    const auto& table = unsupported_solid_types();
    const auto it = table.find(key);
    if (it == table.end()) return false;
    if (reason) *reason = it->second;
    return true;
}

bool derive_legacy(int topology_type_id, int integration_points,
                   std::string* name, std::string* why) {
    if (name) name->clear();
    const int npts = integration_points > 0 ? integration_points : 1;
    switch (topology_type_id) {
        case 308:
            if (name) *name = (npts > 1) ? "C3D8" : "C3D8R";
            return true;
        case 304:
            if (npts != 1) {
                if (why) {
                    *why = "Tetra4 declares " + std::to_string(npts) +
                           " integration point(s); only 1 is implemented";
                }
                return false;
            }
            if (name) *name = "C3D4";
            return true;
        case 310:
            if (npts != 4) {
                if (why) {
                    *why = "C3D10 declares " + std::to_string(npts) +
                           " integration point(s); only the 4-point rule is implemented";
                }
                return false;
            }
            if (name) *name = "C3D10";
            return true;
        case 320:
            if (npts == 27) {
                if (name) *name = "C3D20";
                return true;
            }
            if (npts == 8) {
                if (name) *name = "C3D20R";
                if (why) {
                    *why = "reduced quadratic hex20 is not implemented";
                }
                return false;
            }
            if (why) {
                *why = "Hexa20 declares " + std::to_string(npts) +
                       " integration point(s); only the 27-point rule is implemented";
            }
            return false;
        case 306:
            if (npts != 2) {
                if (name) *name = "C3D6";
                if (why) {
                    *why = "wedge declares " + std::to_string(npts) +
                           " integration point(s); only the 2-point rule is implemented";
                }
                return false;
            }
            if (name) *name = "C3D6";
            return true;
        default:
            if (why) {
                *why = "unknown element topology id " + std::to_string(topology_type_id);
            }
            return false;
    }
}

std::uint32_t required_capabilities(AnalysisKind kind) {
    switch (kind) {
        case AnalysisKind::LinearStatic:    return kLinearStiffness;
        case AnalysisKind::NonlinearStatic: return kResidual | kTangent;
        case AnalysisKind::Modal:           return kLinearStiffness | kLumpedMass;
        case AnalysisKind::Explicit:        return kLumpedMass | kInternalForce;
    }
    return kNone;
}

bool integration_rule_compatible(const Definition& definition, int integration_points) {
    const int npts = integration_points;
    const std::string name = to_upper(definition.name);
    if (name == "C3D8") {
        // Abaqus states 8 points; Simdroid's "Hex8" states 2 per direction.
        // Both select the 2x2x2 full-integration kernel.
        return npts == 2 || npts == 8;
    }
    if (name == "C3D8I") {
        // 8-point rule; Simdroid decks state 2 per direction for the same rule.
        return npts == 2 || npts == 8;
    }
    if (name == "C3D8R" || name == "C3D4") return npts == 1;
    if (name == "C3D10") return npts == 4;
    if (name == "C3D20") return npts == 27;
    return npts == definition.integration_points;
}

unsigned required_materials(AnalysisKind kind) {    switch (kind) {
        case AnalysisKind::LinearStatic:    return kLinearElastic;
        case AnalysisKind::NonlinearStatic: return kLinearElastic | kHyperelastic;
        case AnalysisKind::Modal:           return kLinearElastic;
        case AnalysisKind::Explicit:        return kLinearElastic;
    }
    return kLinearElastic;
}

const char* analysis_name(AnalysisKind kind) {
    switch (kind) {
        case AnalysisKind::LinearStatic:    return "linear static";
        case AnalysisKind::NonlinearStatic: return "nonlinear static (NLGEOM)";
        case AnalysisKind::Modal:           return "modal";
        case AnalysisKind::Explicit:        return "explicit";
    }
    return "unknown";
}

const char* kinematic_formulation_name(KinematicFormulation value) {
    switch (value) {
        case KinematicFormulation::Auto: return "Auto";
        case KinematicFormulation::UL:   return "UL";
        case KinematicFormulation::TL:   return "TL";
    }
    return "Auto";
}

bool parse_kinematic_formulation(const std::string& text, KinematicFormulation* value) {
    const std::string key = to_upper(text);
    if (key == "AUTO") {
        if (value) *value = KinematicFormulation::Auto;
        return true;
    }
    if (key == "UL") {
        if (value) *value = KinematicFormulation::UL;
        return true;
    }
    if (key == "TL") {
        if (value) *value = KinematicFormulation::TL;
        return true;
    }
    return false;
}

std::string capabilities_text(std::uint32_t capabilities) {
    std::string text;
    auto append = [&text](const char* name) {
        if (!text.empty()) text += "|";
        text += name;
    };
    if (capabilities & kLinearStiffness) append("linear-stiffness");
    if (capabilities & kResidual) append("residual");
    if (capabilities & kTangent) append("tangent");
    if (capabilities & kLumpedMass) append("lumped-mass");
    if (capabilities & kInternalForce) append("internal-force");
    return text.empty() ? "none" : text;
}

bool check(const Definition& definition, AnalysisKind kind, bool has_linear_elastic,
           bool has_hyperelastic, bool has_hyperfoam, std::string* why) {
    const std::uint32_t missing =
        required_capabilities(kind) & ~definition.capabilities;
    if (missing != kNone) {
        if (why) {
            *why = std::string("formulation '") + definition.name +
                   "' does not provide [" + capabilities_text(missing) +
                   "] required by " + analysis_name(kind);
        }
        return false;
    }

    const int law_count = static_cast<int>(has_linear_elastic) +
                          static_cast<int>(has_hyperelastic) +
                          static_cast<int>(has_hyperfoam);
    if (law_count > 1) {
        if (why) {
            *why = "ambiguous material: more than one constitutive law is present "
                   "(LinearElasticParams / ReducedPolynomialParams / HyperfoamParams)";
        }
        return false;
    }
    const unsigned have =
        (has_linear_elastic ? kLinearElastic : 0u) |
        (has_hyperelastic ? kHyperelastic : 0u) |
        (has_hyperfoam ? kHyperfoam : 0u);
    if (have == 0u) {
        if (why) {
            *why = std::string("bound material has none of LinearElasticParams, "
                               "ReducedPolynomialParams or HyperfoamParams; formulation '") +
                   definition.name + "' cannot provide " + analysis_name(kind);
        }
        return false;
    }

    const unsigned required = required_materials(kind);
    if (kind == AnalysisKind::NonlinearStatic) {
        // Any supported material family is acceptable; the formulation mask
        // below decides which one it can consume.
    } else if ((have & required) == 0u) {
        if (why) {
            *why = std::string(analysis_name(kind)) +
                   " requires a linear elastic material (LinearElasticParams); "
                   "the bound material only provides a hyperelastic or hyperfoam model";
        }
        return false;
    }

    if (has_hyperelastic &&
        (definition.materials & kHyperelastic) == 0u) {
        if (why) {
            *why = std::string("formulation '") + definition.name +
                   "' does not implement a hyperelastic (ReducedPolynomial) material";
        }
        return false;
    }
    if (has_hyperfoam &&
        (definition.materials & kHyperfoam) == 0u) {
        if (why) {
            *why = std::string("formulation '") + definition.name +
                   "' does not implement a hyperfoam material";
        }
        return false;
    }
    if (has_linear_elastic && (definition.materials & kLinearElastic) == 0u) {
        if (why) {
            *why = std::string("formulation '") + definition.name +
                   "' does not implement a linear elastic material";
        }
        return false;
    }
    return true;
}

const Definition* resolve_element(const entt::registry& registry, entt::entity element,
                                  bool* legacy, std::string* why) {
    if (legacy) *legacy = false;

    std::string name;
    if (registry.all_of<Component::ElementFormulation>(element)) {
        name = registry.get<Component::ElementFormulation>(element).name;
    } else {
        if (legacy) *legacy = true;
        if (!registry.all_of<Component::ElementType>(element)) {
            if (why) *why = "element entity has no ElementType";
            return nullptr;
        }
        const int type_id = registry.get<Component::ElementType>(element).type_id;
        const int npts = element_integration_points(registry, element);
        if (!derive_legacy(type_id, npts, &name, why)) {
            if (name.empty()) return nullptr;
            // Recognised topology with an unimplemented rule: keep the derived
            // name so the caller can report it, but it is still unsupported.
            return nullptr;
        }
    }

    if (const Definition* definition = find(name)) {
        return definition;
    }

    std::string unsupported;
    if (recognized_unsupported(name, &unsupported)) {
        if (why) *why = unsupported;
        return nullptr;
    }
    if (why) {
        *why = "unknown element formulation '" + name + "'";
    }
    return nullptr;
}

NonlinearKernel nonlinear_kernel_for(const Definition& definition,
                                     bool has_linear_elastic, bool has_hyperelastic,
                                     bool has_hyperfoam,
                                     KinematicFormulation requested,
                                     KinematicFormulation* resolved,
                                     bool* explicit_choice,
                                     std::string* why) {
    if (resolved) *resolved = KinematicFormulation::Auto;
    if (explicit_choice) *explicit_choice = false;

    const unsigned material_bit =
        has_linear_elastic ? kLinearElastic
        : has_hyperelastic ? kHyperelastic
        : has_hyperfoam ? kHyperfoam
        : 0u;
    const bool kinematic_aware =
        definition.ul_materials != 0u || definition.tl_materials != 0u;

    if (!kinematic_aware) {
        if (requested != KinematicFormulation::Auto) {
            if (why) {
                *why = std::string("formulation '") + definition.name +
                       "' does not support explicit kinematic_formulation '" +
                       kinematic_formulation_name(requested) + "'";
            }
            return NonlinearKernel::None;
        }
        if (definition.nonlinear == NonlinearKernel::C3D8RLinearElastic &&
            has_hyperelastic) {
            return NonlinearKernel::C3D8RHyperelastic;
        }
        if (definition.nonlinear == NonlinearKernel::C3D8RLinearElastic &&
            has_hyperfoam) {
            return NonlinearKernel::C3D8RHyperfoam;
        }
        if (definition.nonlinear == NonlinearKernel::C3D8Full &&
            has_hyperelastic) {
            return NonlinearKernel::C3D8FullHyperelastic;
        }
        if (definition.nonlinear == NonlinearKernel::C3D8Full &&
            has_hyperfoam) {
            return NonlinearKernel::C3D8FullHyperfoam;
        }
        return definition.nonlinear;
    }

    const bool ul_ok = (definition.ul_materials & material_bit) != 0u;
    const bool tl_ok = (definition.tl_materials & material_bit) != 0u;
    auto select = [&](KinematicFormulation selected, NonlinearKernel kernel) {
        if (resolved) *resolved = selected;
        if (explicit_choice) {
            *explicit_choice = (requested != KinematicFormulation::Auto);
        }
        return kernel;
    };

    if (requested == KinematicFormulation::Auto) {
        if (ul_ok && tl_ok) {
            if (definition.default_kinematic == KinematicFormulation::UL) {
                return select(KinematicFormulation::UL, NonlinearKernel::Tet4UL);
            }
            if (definition.default_kinematic == KinematicFormulation::TL) {
                return select(KinematicFormulation::TL, NonlinearKernel::Tet4TL);
            }
            if (why) {
                *why = std::string("formulation '") + definition.name +
                       "' has no default kinematic formulation for the bound material";
            }
            return NonlinearKernel::None;
        }
        if (ul_ok) return select(KinematicFormulation::UL, NonlinearKernel::Tet4UL);
        if (tl_ok) return select(KinematicFormulation::TL, NonlinearKernel::Tet4TL);
        if (why) {
            *why = std::string("formulation '") + definition.name +
                   "' has no supported kinematic formulation for the bound material";
        }
        return NonlinearKernel::None;
    }

    if (requested == KinematicFormulation::UL) {
        if (ul_ok) return select(KinematicFormulation::UL, NonlinearKernel::Tet4UL);
        if (why) {
            *why = std::string("formulation '") + definition.name +
                   "' does not support kinematic_formulation 'UL' with the bound material";
        }
        return NonlinearKernel::None;
    }
    if (requested == KinematicFormulation::TL) {
        if (tl_ok) return select(KinematicFormulation::TL, NonlinearKernel::Tet4TL);
        if (why) {
            *why = std::string("formulation '") + definition.name +
                   "' does not support kinematic_formulation 'TL' with the bound material";
        }
        return NonlinearKernel::None;
    }
    if (why) {
        *why = std::string("unknown kinematic_formulation for formulation '") +
               definition.name + "'";
    }
    return NonlinearKernel::None;
}

bool supports_geometry_stress_source(NonlinearKernel kernel) {
    // 只有把几何切线 (初始应力刚度) 与材料切线分开解析实现的内核才能按
    // 请求切换几何项的应力来源。超弹 C3D8R 走解析均值场切线, Tet4 走 FD
    // 切线; 它们沿用自身的切线规则, 没有该选择。
    switch (kernel) {
        case NonlinearKernel::C3D8RLinearElastic:
        case NonlinearKernel::C3D8Full:
        case NonlinearKernel::C3D8ILinearElastic:
        case NonlinearKernel::Tet10LinearElastic:
        case NonlinearKernel::Hex20LinearElastic:
            return true;
        case NonlinearKernel::None:
        case NonlinearKernel::C3D8RHyperelastic:
        case NonlinearKernel::C3D8RHyperfoam:
        case NonlinearKernel::C3D8FullHyperelastic:
        case NonlinearKernel::C3D8FullHyperfoam:
        case NonlinearKernel::Tet4UL:
        case NonlinearKernel::Tet4TL:
            return false;
    }
    return false;
}

int element_integration_points(const entt::registry& registry, entt::entity element) {
    if (registry.all_of<Component::ElementFormulation>(element)) {
        return registry.get<Component::ElementFormulation>(element).integration_points;
    }
    if (!registry.all_of<Component::PropertyRef>(element)) return 1;
    const entt::entity property =
        registry.get<Component::PropertyRef>(element).property_entity;
    if (property == entt::null || !registry.valid(property)) return 1;
    if (!registry.all_of<Component::SolidProperty, Component::IntegrationPoints>(property)) {
        return 1;
    }
    return registry.get<Component::IntegrationPoints>(property).value;
}

std::string element_formulation_name(const entt::registry& registry, entt::entity element) {
    if (registry.all_of<Component::ElementFormulation>(element)) {
        return registry.get<Component::ElementFormulation>(element).name;
    }
    return {};
}

}  // namespace formulation
