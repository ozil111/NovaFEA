// solid_section_subtype_test.cpp
// Unit tests guarding *SOLID SECTION handling of ELSETs that mix element
// formulations (C3D8 + C3D8R). NovaFEA dispatches the Hexa8 formulation
// per element from IntegrationPoints on the property referenced through
// PropertyRef, so the parser must create one section property per element
// subtype instead of deriving the whole section from the first member.
// Both orderings (C3D8 first / C3D8R first) must preserve each element's
// own integration scheme.
#include <gtest/gtest.h>

#include "DataContext.h"
#include "components/material_components.h"
#include "prepare/PrepareAnalysis.h"
#include "parser_abaqus/AbaqusParser.h"
#include "mesh/TopologySystems.h"
#include "components/mesh_components.h"
#include "components/property_components.h"
#include "components/simdroid_components.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

/// Two unit cubes sharing one ELSET / one *SOLID SECTION. `first_type`
/// controls which element formulation is listed first (the pre-fix parser
/// derived the whole section from that first member).
constexpr const char* kDeckHeader = R"INP(*NODE
1,0,0,0
2,1,0,0
3,1,1,0
4,0,1,0
5,0,0,1
6,1,0,1
7,1,1,1
8,0,1,1
9,1,0,0
10,2,0,0
11,2,1,0
12,1,1,0
13,1,0,1
14,2,0,1
15,2,1,1
16,1,1,1
)INP";

/// Writes the mixed-section deck with the requested element ordering and
/// parses it. Returns false when the deck could not be written or parsed.
bool parse_mixed_deck(const std::string& first_type,
                      const std::string& second_type,
                      DataContext& data_context) {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "novafea_unit_tests";
    std::error_code ec;
    fs::create_directories(dir, ec);
    fs::path inp = dir / ("mixed_section_" + first_type + ".inp");

    std::ofstream out(inp, std::ios::binary | std::ios::trunc);
    out << kDeckHeader;
    out << "*ELEMENT, TYPE=" << first_type << "\n1,1,2,3,4,5,6,7,8\n";
    out << "*ELEMENT, TYPE=" << second_type << "\n2,9,10,11,12,13,14,15,16\n";
    out << "*ELSET, ELSET=EALL\n1, 2\n";
    out << "*MATERIAL, NAME=MAT-1\n*ELASTIC\n21000000, 0.3\n";
    out << "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT-1\n,\n";
    out.close();
    if (!out) return false;

    bool ok = AbaqusParser::parse(inp.string(), data_context);
    fs::remove(inp, ec);
    return ok;
}

/// Finds the element entity with the given ElementUid, or entt::null.
entt::entity element_by_uid(const entt::registry& registry, int uid) {
    auto view = registry.view<const Component::ElementUid>();
    for (auto e : view) {
        if (view.get<const Component::ElementUid>(e).value == uid) return e;
    }
    return entt::null;
}

/// Integration points of the property referenced by the element's PropertyRef.
/// Returns -1 when the element has no usable PropertyRef chain.
int integration_points_of(const entt::registry& registry, entt::entity element) {
    if (element == entt::null || !registry.all_of<Component::PropertyRef>(element)) return -1;
    const auto prop = registry.get<Component::PropertyRef>(element).property_entity;
    if (prop == entt::null || !registry.valid(prop)) return -1;
    if (!registry.all_of<Component::IntegrationPoints>(prop)) return -1;
    return registry.get<Component::IntegrationPoints>(prop).value;
}

void expect_subtype_preserved(const entt::registry& registry,
                              int full_uid, int reduced_uid) {
    SCOPED_TRACE("per-element subtype must be preserved");

    entt::entity elem_full = element_by_uid(registry, full_uid);
    entt::entity elem_reduced = element_by_uid(registry, reduced_uid);
    // entt::null_t 不能直接传给 gtest 断言宏（其打印路径会实例化
    // entt_traits<long long>，未定义），因此用布尔断言比较 null。
    ASSERT_TRUE(elem_full != entt::null);
    ASSERT_TRUE(elem_reduced != entt::null);

    // Each element must resolve to its own formulation through PropertyRef.
    EXPECT_GT(integration_points_of(registry, elem_full), 1);   // C3D8: full
    EXPECT_EQ(1, integration_points_of(registry, elem_reduced)); // C3D8R: reduced

    // The formulation identity itself (not just the integration point count)
    // must survive the mixed section, with its input provenance.
    ASSERT_TRUE(registry.all_of<Component::ElementFormulation>(elem_full));
    ASSERT_TRUE(registry.all_of<Component::ElementFormulation>(elem_reduced));
    const auto& formulation_full =
        registry.get<Component::ElementFormulation>(elem_full);
    const auto& formulation_reduced =
        registry.get<Component::ElementFormulation>(elem_reduced);
    EXPECT_EQ(formulation_full.name, "C3D8");
    EXPECT_EQ(formulation_reduced.name, "C3D8R");
    EXPECT_EQ(formulation_full.integration_points, 8);
    EXPECT_EQ(formulation_reduced.integration_points, 1);
    EXPECT_NE(formulation_full.source.find("*ELEMENT,TYPE=C3D8"), std::string::npos);
    EXPECT_NE(formulation_full.source.find("*SOLID SECTION"), std::string::npos);

    // The mixed ELSET must have been split into two distinct section
    // properties (one per subtype), each referenced by exactly its members.
    ASSERT_TRUE(registry.all_of<Component::PropertyRef>(elem_full));
    ASSERT_TRUE(registry.all_of<Component::PropertyRef>(elem_reduced));
    entt::entity prop_full = registry.get<Component::PropertyRef>(elem_full).property_entity;
    entt::entity prop_reduced = registry.get<Component::PropertyRef>(elem_reduced).property_entity;
    ASSERT_TRUE(registry.valid(prop_full));
    ASSERT_TRUE(registry.valid(prop_reduced));
    EXPECT_NE(prop_full, prop_reduced);

    size_t solid_props = 0;
    for (auto e : registry.view<const Component::SolidProperty>()) {
        (void)e;
        ++solid_props;
    }
    EXPECT_EQ(2u, solid_props);
}

} // namespace

// Mixed ELSET with C3D8 listed first: the pre-fix parser took the first
// member's formulation for the whole section, silently switching the
// C3D8R member to full integration (8 Gauss points) and mislabelling it
// on export. Each element must keep its own integration scheme.
TEST(AbaqusParserSolidSection, MixedElsetC3D8FirstPreservesPerElementSubtype) {
    DataContext data_context;
    ASSERT_TRUE(parse_mixed_deck("C3D8", "C3D8R", data_context));

    expect_subtype_preserved(data_context.registry, /*full_uid=*/1, /*reduced_uid=*/2);

    // The Part / MaterialBinding must stay single and reference a valid
    // primary property (the first member's subtype); both elements must
    // still resolve to the same material after topology extraction.
    auto parts = data_context.registry.view<const Component::Part,
                                            const Component::MaterialBinding>();
    size_t part_count = 0;
    for (auto part : parts) {
        (void)part;
        ++part_count;
    }
    ASSERT_EQ(1u, part_count);
    for (auto part : parts) {
        const auto& binding = parts.get<const Component::MaterialBinding>(part);
        ASSERT_TRUE(data_context.registry.valid(binding.section));
        EXPECT_TRUE(data_context.registry.all_of<Component::SolidProperty>(binding.section));
    }
    TopologySystems::extract_topology(data_context.registry);
    auto& topology = *data_context.registry.ctx().get<std::unique_ptr<TopologyData>>();
    // 单元 Uid 为 1 和 2；映射按单元 Uid 索引。
    ASSERT_LT(2u, topology.element_uid_to_material_map.size());
    ASSERT_TRUE(topology.element_uid_to_material_map[1] != entt::null);
    ASSERT_TRUE(topology.element_uid_to_material_map[2] != entt::null);
    EXPECT_EQ(topology.element_uid_to_material_map[1],
              topology.element_uid_to_material_map[2]);
}

// Mirror ordering with C3D8R listed first: the pre-fix parser would have
// switched the C3D8 member to reduced integration. The fix must be
// symmetric — the first-member heuristic must not survive in either order.
TEST(AbaqusParserSolidSection, MixedElsetC3D8RFirstPreservesPerElementSubtype) {
    DataContext data_context;
    ASSERT_TRUE(parse_mixed_deck("C3D8R", "C3D8", data_context));

    // Element 1 is the C3D8R member, element 2 the C3D8 member now.
    expect_subtype_preserved(data_context.registry, /*full_uid=*/2, /*reduced_uid=*/1);

    // Primary property (backs Part / MaterialBinding) follows the first
    // member: here the reduced-integration subtype.
    auto parts = data_context.registry.view<const Component::Part,
                                            const Component::MaterialBinding>();
    size_t part_count = 0;
    for (auto part : parts) {
        (void)part;
        ++part_count;
    }
    ASSERT_EQ(1u, part_count);
    for (auto part : parts) {
        const auto& binding = parts.get<const Component::MaterialBinding>(part);
        ASSERT_TRUE(data_context.registry.valid(binding.section));
        ASSERT_TRUE(data_context.registry.all_of<Component::IntegrationPoints>(binding.section));
        EXPECT_EQ(1, data_context.registry.get<Component::IntegrationPoints>(binding.section).value);
    }
}

TEST(AbaqusMaterial, DensityDoesNotSelectElasticity) {
    for (bool density_first : {true, false}) {
        const auto path = std::filesystem::temp_directory_path() / "nova_density_law.inp";
        std::ofstream out(path);
        out << kDeckHeader << "*ELEMENT, TYPE=C3D8R\n1,1,2,3,4,5,6,7,8\n*ELSET, ELSET=SOLID\n1\n"
            << "*MATERIAL, NAME=RUBBER\n";
        if (density_first) out << "*DENSITY\n1.25\n";
        out << "*HYPERELASTIC, NEO HOOKE\n2.,0.1\n";
        if (!density_first) out << "*DENSITY\n1.25\n";
        out << "*SOLID SECTION, ELSET=SOLID, MATERIAL=RUBBER\n,\n";
        out.close();
        ASSERT_TRUE(out);
        DataContext data;
        ASSERT_TRUE(AbaqusParser::parse(path.string(), data));
        auto& r = data.registry;
        auto mats = r.view<Component::ReducedPolynomialParams>();
        ASSERT_FALSE(mats.empty());
        EXPECT_DOUBLE_EQ(r.get<Component::ReducedPolynomialParams>(mats.front()).rho, 1.25);
        EXPECT_FALSE(r.all_of<Component::LinearElasticParams>(mats.front()));
        ASSERT_TRUE(prepare::prepare(data, formulation::AnalysisKind::NonlinearStatic).ok);
        EXPECT_EQ(prepare::plan(r)->elements.front().nonlinear_kernel,
                  formulation::NonlinearKernel::C3D8RHyperelastic);
    }
}
