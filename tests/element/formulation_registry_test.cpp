// tests/element/formulation_registry_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
//
// Formulation identity / capability contract tests.
//
// Pins the single registration point that replaced the five copies of
// "integration points > 1 => full integration": explicit identities are
// honoured, legacy inputs keep their historical interpretation, and every
// analysis/material combination is decided from declared capabilities.

#include <gtest/gtest.h>

#include <entt/entt.hpp>

#include "components/mesh_components.h"
#include "components/property_components.h"
#include "element/ElementFailure.h"
#include "element/FormulationRegistry.h"

namespace {

const formulation::Definition& require(const char* name) {
    const formulation::Definition* definition = formulation::find(name);
    EXPECT_NE(definition, nullptr) << name;
    return *definition;
}

entt::entity make_property(entt::registry& registry, int npts, const char* formulation_name = nullptr) {
    const entt::entity property = registry.create();
    registry.emplace<Component::SolidProperty>(property, 1);
    registry.emplace<Component::IntegrationPoints>(property, npts);
    if (formulation_name != nullptr) {
        registry.emplace<Component::SolidFormulation>(
            property, Component::SolidFormulation{formulation_name, "test"});
    }
    return property;
}

entt::entity make_element(entt::registry& registry, int type_id, entt::entity property) {
    const entt::entity element = registry.create();
    registry.emplace<Component::ElementType>(element, type_id);
    registry.emplace<Component::ElementUid>(element, 1);
    registry.emplace<Component::Connectivity>(element);
    registry.emplace<Component::PropertyRef>(element, property);
    return element;
}

}  // namespace

TEST(FormulationRegistry, ExplicitIdentitiesShareHex8Topology) {
    const auto& full = require("C3D8");
    const auto& reduced = require("C3D8R");
    EXPECT_EQ(full.topology_type_id, 308);
    EXPECT_EQ(reduced.topology_type_id, 308);
    EXPECT_EQ(full.integration_points, 8);
    EXPECT_EQ(reduced.integration_points, 1);
    EXPECT_EQ(full.stiffness, formulation::StiffnessKernel::C3D8);
    EXPECT_EQ(reduced.stiffness, formulation::StiffnessKernel::C3D8R);
}

TEST(FormulationRegistry, LegacyDerivationKeepsHistoricalInterpretation) {
    std::string name;
    std::string why;
    ASSERT_TRUE(formulation::derive_legacy(308, 1, &name, &why));
    EXPECT_EQ(name, "C3D8R");
    ASSERT_TRUE(formulation::derive_legacy(308, 8, &name, &why));
    EXPECT_EQ(name, "C3D8");
    // Simdroid "Hex8" states 2 points per direction -> full integration.
    ASSERT_TRUE(formulation::derive_legacy(308, 2, &name, &why));
    EXPECT_EQ(name, "C3D8");
    ASSERT_TRUE(formulation::derive_legacy(304, 1, &name, &why));
    EXPECT_EQ(name, "C3D4");
    ASSERT_TRUE(formulation::derive_legacy(310, 4, &name, &why));
    EXPECT_EQ(name, "C3D10");
    ASSERT_TRUE(formulation::derive_legacy(320, 27, &name, &why));
    EXPECT_EQ(name, "C3D20");
}

TEST(FormulationRegistry, LegacyDerivationRejectsUnimplementedRules) {
    std::string name;
    std::string why;
    // C3D20R has no kernel: the name is preserved so the rejection can name it.
    EXPECT_FALSE(formulation::derive_legacy(320, 8, &name, &why));
    EXPECT_EQ(name, "C3D20R");
    EXPECT_FALSE(why.empty());

    // C3D6 now has a kernel (2-point rule); other declared rules stay rejected
    // while preserving the derived name so the rejection can name it.
    ASSERT_TRUE(formulation::derive_legacy(306, 2, &name, &why));
    EXPECT_EQ(name, "C3D6");
    EXPECT_FALSE(formulation::derive_legacy(306, 1, &name, &why));
    EXPECT_EQ(name, "C3D6");
    EXPECT_FALSE(why.empty());

    EXPECT_FALSE(formulation::derive_legacy(999, 1, &name, &why));
    EXPECT_TRUE(name.empty());
    EXPECT_FALSE(why.empty());
}

TEST(FormulationRegistry, IntegrationRuleMustMatchTheFormulation) {
    EXPECT_TRUE(formulation::integration_rule_compatible(require("C3D8"), 8));
    EXPECT_TRUE(formulation::integration_rule_compatible(require("C3D8"), 2));
    EXPECT_FALSE(formulation::integration_rule_compatible(require("C3D8"), 1));
    EXPECT_TRUE(formulation::integration_rule_compatible(require("C3D8R"), 1));
    EXPECT_FALSE(formulation::integration_rule_compatible(require("C3D8R"), 8));
    EXPECT_TRUE(formulation::integration_rule_compatible(require("C3D10"), 4));
    EXPECT_FALSE(formulation::integration_rule_compatible(require("C3D10"), 1));
    EXPECT_TRUE(formulation::integration_rule_compatible(require("C3D20"), 27));
}

TEST(FormulationRegistry, CapabilitiesDecideAnalysisSupport) {
    std::string why;
    const auto linear = formulation::AnalysisKind::LinearStatic;
    const auto nonlinear = formulation::AnalysisKind::NonlinearStatic;
    const auto modal = formulation::AnalysisKind::Modal;

    // C3D10 与 C3D20 的大变形内核提供残差与切线。
    EXPECT_TRUE(formulation::check(require("C3D10"), linear, true, false, false, &why));
    EXPECT_TRUE(formulation::check(require("C3D10"), nonlinear, true, false, false, &why));
    EXPECT_EQ(require("C3D10").nonlinear,
              formulation::NonlinearKernel::Tet10LinearElastic);
    EXPECT_TRUE(formulation::check(require("C3D20"), linear, true, false, false, &why));
    EXPECT_TRUE(formulation::check(require("C3D20"), nonlinear, true, false, false, &why));
    EXPECT_EQ(require("C3D20").nonlinear,
              formulation::NonlinearKernel::Hex20LinearElastic);
    EXPECT_FALSE(formulation::check(require("C3D20"), modal, true, false, false, &why));
    EXPECT_NE(why.find("lumped-mass"), std::string::npos);

    // C3D8R and C3D8 both support hyperelastic / hyperfoam materials.
    EXPECT_TRUE(formulation::check(require("C3D8R"), nonlinear, false, true, false, &why));
    EXPECT_TRUE(formulation::check(require("C3D8"), nonlinear, false, true, false, &why));
    EXPECT_TRUE(formulation::check(require("C3D8"), nonlinear, false, false, true, &why));
    EXPECT_EQ(formulation::nonlinear_kernel_for(
                  require("C3D8"), false, true, false,
                  formulation::KinematicFormulation::Auto, nullptr, nullptr, nullptr),
              formulation::NonlinearKernel::C3D8FullHyperelastic);
    EXPECT_EQ(formulation::nonlinear_kernel_for(
                  require("C3D8"), false, false, true,
                  formulation::KinematicFormulation::Auto, nullptr, nullptr, nullptr),
              formulation::NonlinearKernel::C3D8FullHyperfoam);
    // C3D8I keeps the brick's lumped mass; only its stiffness is condensed.
    EXPECT_TRUE(formulation::check(require("C3D8I"), modal, true, false, false, &why));
    EXPECT_EQ(require("C3D8I").mass, formulation::MassKernel::Hex8);
    // Linear static/modal require a linear elastic material.
    EXPECT_FALSE(formulation::check(require("C3D8R"), linear, false, true, false, &why));
    EXPECT_NE(why.find("linear elastic"), std::string::npos); 
}

TEST(FormulationRegistry, RecognisedUnsupportedNamesAreRejectedByName) {
    for (const char* name : {"C3D8H", "C3D10M", "C3D20R", "C3D6R", "S4R", "B31"}) {
        std::string reason;
        EXPECT_TRUE(formulation::recognized_unsupported(name, &reason)) << name;
        EXPECT_FALSE(reason.empty()) << name;
        EXPECT_EQ(formulation::find(name), nullptr) << name;
    }
    std::string reason;
    EXPECT_FALSE(formulation::recognized_unsupported("NOT_AN_ELEMENT", &reason));
}

TEST(FormulationRegistry, ElementResolutionPrefersExplicitIdentity) {
    entt::registry registry;
    const entt::entity property = make_property(registry, /*npts=*/1);
    const entt::entity element = make_element(registry, 308, property);

    bool legacy = true;
    std::string why;
    const formulation::Definition* definition =
        formulation::resolve_element(registry, element, &legacy, &why);
    ASSERT_NE(definition, nullptr) << why;
    EXPECT_TRUE(legacy);
    EXPECT_STREQ(definition->name, "C3D8R");

    // An explicit identity overrides the section's integration points.
    registry.emplace<Component::ElementFormulation>(
        element, Component::ElementFormulation{"C3D8", 8, "test"});
    definition = formulation::resolve_element(registry, element, &legacy, &why);
    ASSERT_NE(definition, nullptr) << why;
    EXPECT_FALSE(legacy);
    EXPECT_STREQ(definition->name, "C3D8");
}

TEST(FormulationRegistry, EveryDefinitionDeclaresGeometry) {
    std::size_t count = 0;
    const formulation::Definition* definitions = formulation::all(&count);
    ASSERT_NE(definitions, nullptr);
    ASSERT_GT(count, 0u);
    for (std::size_t i = 0; i < count; ++i) {
        const formulation::Definition& definition = definitions[i];
        const auto* geometry = formulation::geometry_spec(definition);
        ASSERT_NE(geometry, nullptr) << definition.name;
        EXPECT_GT(geometry->node_count, 0) << definition.name;
        EXPECT_EQ(geometry->node_count, definition.nodes) << definition.name;
        EXPECT_GT(geometry->sample_count, 0) << definition.name;
    }
}

TEST(FormulationRegistry, ElementResolutionKeepsIncompatibleModesDistinctFromC3D8) {
    entt::registry registry;
    const entt::entity property = make_property(registry, /*npts=*/8);
    const entt::entity element = make_element(registry, 308, property);
    // C3D8I and C3D8 share topology 308 and the 8-point rule; the explicit
    // identity must select the incompatible-modes kernel, not a substituted
    // full-integration one.
    registry.emplace<Component::ElementFormulation>(
        element, Component::ElementFormulation{"C3D8I", 8, "*ELEMENT,TYPE=C3D8I (line 3)"});

    bool legacy = false;
    std::string why;
    const formulation::Definition* definition =
        formulation::resolve_element(registry, element, &legacy, &why);
    ASSERT_NE(definition, nullptr) << why;
    EXPECT_STREQ(definition->name, "C3D8I");
    EXPECT_EQ(definition->stiffness, formulation::StiffnessKernel::C3D8I);
    EXPECT_NE(definition->stiffness, formulation::StiffnessKernel::C3D8);

    // A recognised name without a kernel is still rejected by name.
    // replace: the element already carries the C3D8I identity above.
    registry.emplace_or_replace<Component::ElementFormulation>(
        element, Component::ElementFormulation{"C3D8H", 8, "*ELEMENT,TYPE=C3D8H (line 3)"});
    EXPECT_EQ(formulation::resolve_element(registry, element, &legacy, &why), nullptr);
    EXPECT_NE(why.find("hybrid"), std::string::npos);
}
