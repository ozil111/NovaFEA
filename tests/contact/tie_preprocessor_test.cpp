// Regression coverage for tie surface selection and the solver dispatch.
#include <gtest/gtest.h>
#include <Eigen/Core>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <nlohmann/json.hpp>

#include "DataContext.h"
#include "DofMap.h"
#include "TopologyData.h"
#include "components/contact_components.h"
#include "components/mesh_components.h"
#include "contact/ContactPreprocessor.h"
#include "element/FormulationRegistry.h"
#include "exporter_json/JsonExporter.h"
#include "linearstatic_runner.h"
#include "parser_abaqus/AbaqusParser.h"
#include "parser_json/JsonParser.h"
#include "prepare/PrepareAnalysis.h"

namespace {

// 求解入口只消费已准备的离散问题 (docs/design.md P6): 直接调用 runner 的用例
// 必须先准备, 且准备必须在任何模型修改 (如手工移动节点、改 mortar 开关) 之后。
void prepare_linear(DataContext& c) {
    const prepare::Result prepared =
        prepare::prepare(c, formulation::AnalysisKind::LinearStatic);
    ASSERT_TRUE(prepared.ok) << (prepared.errors.empty() ? "" : prepared.errors.front());
}

// Independent pairs of stacked hexes: master top and slave bottom are z=0.
std::string blocks(double thickness = 1.0, int pairs = 1) {
    std::ostringstream s;
    s << "*NODE\n";
    const double xy[4][2] = {{0,0}, {1,0}, {1,1}, {0,1}};
    for (int pair = 0; pair < pairs; ++pair) {
        for (int body = 0; body < 2; ++body) {
            for (int a = 0; a < 8; ++a) {
                const double z = body == 0 ? (a < 4 ? -thickness : 0.)
                                           : (a < 4 ? 0. : 1.);
                s << 16*pair + 8*body + a + 1 << ','
                  << xy[a%4][0] + 4*pair << ',' << xy[a%4][1] << ',' << z << '\n';
            }
        }
    }
    for (int e = 0; e < pairs*2; ++e) {
        s << "*ELEMENT, TYPE=C3D8R, ELSET=E" << e+1 << '\n' << e+1;
        for (int a = 0; a < 8; ++a) s << ',' << 8*e + a + 1;
        s << "\n*ELSET, ELSET=E" << e+1 << '\n' << e+1 << '\n';
    }
    s << "*ELSET, ELSET=ALL\n";
    for (int e = 1; e <= pairs*2; ++e) s << e << ',';
    s << "\n*MATERIAL, NAME=MAT\n*ELASTIC\n1000,0.3\n"
         "*SOLID SECTION, ELSET=ALL, MATERIAL=MAT\n";
    for (int pair = 0; pair < pairs; ++pair) {
        s << "*SURFACE, NAME=M" << pair << ", TYPE=ELEMENT\nE" << 2*pair+1 << ",S2\n"
          << "*SURFACE, NAME=S" << pair << ", TYPE=ELEMENT\nE" << 2*pair+2 << ",S1\n"
          << "*TIE, TYPE=SURFACE TO SURFACE, ADJUST=NO\nS" << pair << ",M" << pair << '\n';
    }
    s << "*STEP\n*STATIC\n1,1\n*BOUNDARY\n";
    for (int pair = 0; pair < pairs; ++pair)
        for (int a = 1; a <= 4; ++a) s << 16*pair+a << ",1,3,0\n";
    s << "*CLOAD\n";
    for (int pair = 0; pair < pairs; ++pair)
        for (int a = 13; a <= 16; ++a) s << 16*pair+a << ",3,1\n";
    s << "*END STEP\n";
    return s.str();
}

class TiePreprocessor : public ::testing::Test {
protected:
    std::filesystem::path dir = std::filesystem::temp_directory_path() /
        ("novafea_tie_" + std::to_string(
            std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    void SetUp() override { std::filesystem::create_directories(dir); }
    void TearDown() override { std::filesystem::remove_all(dir); }
    void parse(DataContext& c, double thickness = 1., int pairs = 1) {
        auto path = dir / "model.inp";
        { std::ofstream out(path); out << blocks(thickness, pairs); }
        ASSERT_TRUE(AbaqusParser::parse(path.string(), c));
        ASSERT_EQ(c.registry.view<Component::ContactTie>().size(), pairs);
        c.cli_output_path = (dir / "result.vtk").string();
    }
    // Two stacked hexes with a normal gap between the master top face (z=0)
    // and the slave bottom face (z=gap). Defined below gapped_blocks().
    std::string gapped_blocks(double gap, bool cload, const char* adjust);
    void parse_gapped(DataContext& c, double gap, bool cload = true,
                      const char* adjust = "ADJUST=YES") {
        auto path = dir / "gapped.inp";
        { std::ofstream out(path); out << gapped_blocks(gap, cload, adjust); }
        ASSERT_TRUE(AbaqusParser::parse(path.string(), c));
        ASSERT_EQ(c.registry.view<Component::ContactTie>().size(), 1);
        c.cli_output_path = (dir / "result.vtk").string();
    }
};

TEST_F(TiePreprocessor, ThinMasterAutoSurfaceExcludesBackFace) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse(c, .1));
    auto& r = c.registry;
    auto& tie = r.get<Component::ContactTie>(*r.view<Component::ContactTie>().begin());
    tie.slave_faces.clear();
    tie.master_faces.clear(); // exercise the legacy eleset-only JSON path
    ASSERT_TRUE(ContactPreprocessor::build_tie_mortar(r));
    const auto& data = r.ctx().get<TieMortarCollection>().ties.at(0);
    ASSERT_EQ(data.rows.size(), 4);
    EXPECT_TRUE(data.untied_nodes.empty());
    for (const auto& row : data.rows) {
        ASSERT_EQ(row.master_nodes.size(), 1);
        EXPECT_NEAR(row.weights[0], 1., 1e-12);
        EXPECT_EQ(r.get<Component::NodeUid>(row.slave_node).value,
                  r.get<Component::NodeUid>(row.master_nodes[0]).value + 4);
        EXPECT_GE(r.get<Component::NodeUid>(row.master_nodes[0]).value, 5);
    }
}

TEST_F(TiePreprocessor, ExplicitHexFaceNumbersOverrideInference) {
    // Abaqus's S4/S5/S6 differ from the topology module's face order.
    const int expected[6][4] = {{9,10,11,12}, {13,14,15,16}, {9,10,14,13},
                              {10,11,15,14}, {11,12,16,15}, {12,9,13,16}};
    for (int face = 1; face <= 6; ++face) {
        DataContext c;
        ASSERT_NO_FATAL_FAILURE(parse(c));
        auto& r = c.registry;
        auto& tie = r.get<Component::ContactTie>(*r.view<Component::ContactTie>().begin());
        ASSERT_EQ(tie.slave_faces.size(), 1);
        tie.slave_faces[0].second = face;
        tie.position_tolerance = 2.;
        // This face-numbering test deliberately includes uncovered side faces.
        // Use overlap explicitly; equal-weight sampling requires full coverage.
        tie.tie_integration = "overlap";
        ASSERT_TRUE(ContactPreprocessor::build_tie_mortar(r));
        const auto& data = r.ctx().get<TieMortarCollection>().ties.at(0);
        std::set<int> nodes;
        for (const auto& row : data.rows) nodes.insert(r.get<Component::NodeUid>(row.slave_node).value);
        for (auto n : data.untied_nodes) nodes.insert(r.get<Component::NodeUid>(n).value);
        EXPECT_EQ(nodes, (std::set<int>(expected[face-1], expected[face-1]+4))) << face;
    }
}

TEST_F(TiePreprocessor, AutoAndExplicitSurfacesCanBeMixedAtZeroGap) {
    for (bool auto_slave : {false, true}) {
        DataContext c;
        ASSERT_NO_FATAL_FAILURE(parse(c, .1));
        auto& r = c.registry;
        auto& tie = r.get<Component::ContactTie>(*r.view<Component::ContactTie>().begin());
        if (auto_slave) tie.slave_faces.clear();
        else tie.master_faces.clear();
        ASSERT_TRUE(ContactPreprocessor::build_tie_mortar(r));
        const auto& data = r.ctx().get<TieMortarCollection>().ties.at(0);
        ASSERT_EQ(data.rows.size(), 4);
        for (const auto& row : data.rows) {
            ASSERT_EQ(row.master_nodes.size(), 1);
            EXPECT_NEAR(row.weights[0], 1., 1e-12);
            EXPECT_EQ(r.get<Component::NodeUid>(row.slave_node).value,
                      r.get<Component::NodeUid>(row.master_nodes[0]).value + 4);
        }
    }
}

TEST_F(TiePreprocessor, JsonRejectsInvalidOrForeignFaceSelection) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse(c));
    const auto path = (dir / "invalid.json").string();
    ASSERT_TRUE(JsonExporter::save(path, c));
    nlohmann::json original;
    { std::ifstream in(path); in >> original; }
    for (auto invalid : {nlohmann::json::array({{2,7}}),
                         nlohmann::json::array({{1,1}}),
                         nlohmann::json::array()}) {
        auto j = original;
        j["contact"][0]["slave_faces"] = invalid;
        { std::ofstream out(path); out << j; }
        DataContext recovered;
        EXPECT_FALSE(JsonParser::parse(path, recovered));
    }
}

TEST_F(TiePreprocessor, ExactFacesSurviveJsonRoundTripWithSameEleset) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse(c));
    auto& r = c.registry;
    auto& tie = r.get<Component::ContactTie>(*r.view<Component::ContactTie>().begin());
    const auto slave_element = tie.slave_faces.at(0).first;
    auto& master_members = r.get<Component::ElementSetMembers>(tie.master_eleset).members;
    master_members.push_back(slave_element);
    tie.slave_eleset = tie.master_eleset; // exact selections still name disjoint faces
    const auto json_path = (dir / "roundtrip.json").string();
    ASSERT_TRUE(JsonExporter::save(json_path, c));
    DataContext recovered;
    ASSERT_TRUE(JsonParser::parse(json_path, recovered));
    auto& rr = recovered.registry;
    ASSERT_EQ(rr.view<Component::ContactTie>().size(), 1);
    const auto& rt = rr.get<Component::ContactTie>(*rr.view<Component::ContactTie>().begin());
    EXPECT_EQ(rt.slave_eleset, rt.master_eleset);
    ASSERT_EQ(rt.slave_faces.size(), 1);
    ASSERT_EQ(rt.master_faces.size(), 1);
    EXPECT_EQ(rr.get<Component::ElementUid>(rt.slave_faces[0].first).value, 2);
    EXPECT_EQ(rt.slave_faces[0].second, 1);
    EXPECT_EQ(rr.get<Component::ElementUid>(rt.master_faces[0].first).value, 1);
    EXPECT_EQ(rt.master_faces[0].second, 2);
    ASSERT_TRUE(ContactPreprocessor::build_tie_mortar(rr));
    EXPECT_EQ(rr.ctx().get<TieMortarCollection>().ties.at(0).rows.size(), 4);
}

TEST_F(TiePreprocessor, InpSameElesetDifferentSurfacesAreRetained) {
    auto text = blocks();
    text.replace(text.find("E1,S2"), 5, "ALL,S2");
    text.replace(text.find("E2,S1"), 5, "ALL,S1");
    const auto path = dir / "shared.inp";
    { std::ofstream out(path); out << text; }
    DataContext c;
    ASSERT_TRUE(AbaqusParser::parse(path.string(), c));
    ASSERT_EQ(c.registry.view<Component::ContactTie>().size(), 1);
    const auto& tie = c.registry.get<Component::ContactTie>(*c.registry.view<Component::ContactTie>().begin());
    EXPECT_EQ(tie.slave_eleset, tie.master_eleset);
    EXPECT_EQ(tie.slave_faces.size(), 2);
    EXPECT_EQ(tie.master_faces.size(), 2);
}

TEST_F(TiePreprocessor, MortarTieDoesNotDisableIndependentPenaltyTie) {
    std::map<int, Eigen::Vector3d> reference;
    for (bool mixed : {false, true}) {
        DataContext c;
        ASSERT_NO_FATAL_FAILURE(parse(c, 1., 2));
        auto& r = c.registry;
        for (auto [e, id, tie] : r.view<Component::ContactID, Component::ContactTie>().each()) {
            tie.method = (mixed && id.value == 2) ? Component::TieMethod::Elimination
                                                  : Component::TieMethod::Penalty;
        }
        prepare_linear(c);
        run_linearstatic_solver(c);
        ASSERT_TRUE(r.ctx().contains<TiePairCollection>());
        const auto& pairs = r.ctx().get<TiePairCollection>().ties;
        EXPECT_EQ(pairs.size(), mixed ? 1 : 2);
        for (auto [n, uid] : r.view<Component::NodeUid>().each()) {
            if (uid.value > 16) continue;
            ASSERT_TRUE(r.all_of<Component::Displacement>(n));
            const auto& d = r.get<Component::Displacement>(n);
            const Eigen::Vector3d v(d.dx, d.dy, d.dz);
            ASSERT_TRUE(v.allFinite());
            if (!mixed) reference[uid.value] = v;
            else EXPECT_LT((v-reference.at(uid.value)).norm(), 1e-10) << uid.value;
            if (uid.value >= 13) EXPECT_GT(d.dz, 1e-4);
        }
    }
}

// ---------------------------------------------------------------------------
// ADJUST / slave-node relocation (Puso 2004 Eq. 26, alpha=1)
// ---------------------------------------------------------------------------

// Two stacked hexes with a normal gap: lower block z in [-1,0] (element 1,
// top face = master M at z=0), upper block z in [gap, 1+gap] (element 2,
// bottom face = slave S at z=gap). POSITION TOLERANCE covers the gap so the
// pair screen admits the parallel facets (same setting as T02).
std::string TiePreprocessor::gapped_blocks(double gap, bool cload,
                                           const char* adjust) {
    std::ostringstream s;
    s << "*NODE\n";
    const double xy[4][2] = {{0,0}, {1,0}, {1,1}, {0,1}};
    for (int a = 0; a < 4; ++a)
        s << a + 1 << ',' << xy[a][0] << ',' << xy[a][1] << ",-1\n";
    for (int a = 0; a < 4; ++a)
        s << a + 5 << ',' << xy[a][0] << ',' << xy[a][1] << ",0\n";
    for (int a = 0; a < 4; ++a)
        s << a + 9 << ',' << xy[a][0] << ',' << xy[a][1] << ',' << gap << '\n';
    for (int a = 0; a < 4; ++a)
        s << a + 13 << ',' << xy[a][0] << ',' << xy[a][1] << ',' << 1 + gap << '\n';
    s << "*ELEMENT, TYPE=C3D8R, ELSET=E1\n1,1,2,3,4,5,6,7,8\n"
         "*ELSET, ELSET=E1\n1\n"
         "*ELEMENT, TYPE=C3D8R, ELSET=E2\n2,9,10,11,12,13,14,15,16\n"
         "*ELSET, ELSET=E2\n2\n"
         "*ELSET, ELSET=ALL\n1,2\n"
         "*MATERIAL, NAME=MAT\n*ELASTIC\n1000,0.3\n"
         "*SOLID SECTION, ELSET=ALL, MATERIAL=MAT\n"
         "*SURFACE, NAME=M, TYPE=ELEMENT\nE1,S2\n"
         "*SURFACE, NAME=S, TYPE=ELEMENT\nE2,S1\n"
         "*TIE, TYPE=SURFACE TO SURFACE, POSITION TOLERANCE=1.0";
    if (*adjust != '\0') {
        s << ", " << adjust;
    }
    s << "\nS,M\n";
    if (cload) {
        s << "*STEP\n*STATIC\n1,1\n*BOUNDARY\n"
             "1,1,3,0\n2,1,3,0\n3,1,3,0\n4,1,3,0\n*CLOAD\n"
             "13,3,1\n14,3,1\n15,3,1\n16,3,1\n*END STEP\n";
    } else {
        s << "*STEP\n*STATIC\n1,1\n*BOUNDARY\n"
             "1,1,3,0\n2,1,3,0\n3,1,3,0\n4,1,3,0\n*END STEP\n";
    }
    return s.str();
}

std::map<int, Eigen::Vector3d> node_positions(entt::registry& r) {
    std::map<int, Eigen::Vector3d> out;
    for (auto [n, uid, p] : r.view<Component::NodeUid, Component::Position>().each()) {
        out[uid.value] = Eigen::Vector3d(p.x, p.y, p.z);
    }
    return out;
}

// 重新准备必须得到同一离散问题: 第二次 ADJUST 在原始参考几何上重新积分权重,
// 而不是在上一次调整后的几何上 (docs/state.md, prepare 幂等)。
TEST_F(TiePreprocessor, RepeatedPreparationIsIdempotent) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_gapped(c, 0.1));
    auto& r = c.registry;

    const auto original = node_positions(r);
    ASSERT_TRUE(prepare::prepare(c, formulation::AnalysisKind::LinearStatic).ok);
    const auto first = node_positions(r);
    // 第二次准备会丢弃并重建集合, 因此这里先取值, 不保留引用。
    const bool first_adjust_applied = r.ctx().get<TieMortarCollection>().ties.at(0).adjust_applied;
    const std::size_t first_rows = r.ctx().get<TieMortarCollection>().ties.at(0).rows.size();
    ASSERT_TRUE(first_adjust_applied);
    ASSERT_EQ(first_rows, 4u);

    // 第二次准备先还原参考几何, 再重新 ADJUST。
    ASSERT_TRUE(prepare::prepare(c, formulation::AnalysisKind::LinearStatic).ok);
    const auto second = node_positions(r);
    const auto& second_data = r.ctx().get<TieMortarCollection>().ties.at(0);
    ASSERT_TRUE(second_data.adjust_applied);
    ASSERT_EQ(second_data.rows.size(), first_rows);

    for (const auto& [uid, p] : first) {
        EXPECT_LT((p - second.at(uid)).norm(), 1e-12) << uid;
    }
    // 调整确实发生过 (否则本用例无法检出"未还原"的实现)。
    EXPECT_GT((first.at(9) - original.at(9)).norm(), 1e-6);
}

TEST_F(TiePreprocessor, AdjustYesMovesOnlySlaveNodesToMasterPlane) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_gapped(c, 0.1));
    auto& r = c.registry;
    const auto& tie = r.get<Component::ContactTie>(*r.view<Component::ContactTie>().begin());
    EXPECT_TRUE(tie.adjust);
    EXPECT_EQ(tie.tie_integration, "equal_weight");

    const std::map<int, Eigen::Vector3d> original = node_positions(r);
    ASSERT_TRUE(ContactPreprocessor::build_tie_mortar(r));
    const auto& data = r.ctx().get<TieMortarCollection>().ties.at(0);
    EXPECT_TRUE(data.adjust_applied);
    EXPECT_NEAR(data.max_adjust_move, 0.1, 1e-12);
    ASSERT_EQ(data.rows.size(), 4u);  // slave nodes 9..12

    const std::map<int, Eigen::Vector3d> moved = node_positions(r);
    for (int uid = 1; uid <= 16; ++uid) {
        const Eigen::Vector3d d = moved.at(uid) - original.at(uid);
        if (uid >= 9 && uid <= 12) {
            EXPECT_NEAR(d.x(), 0.0, 1e-12) << uid;   // in-plane preserved
            EXPECT_NEAR(d.y(), 0.0, 1e-12) << uid;
            EXPECT_NEAR(moved.at(uid).z(), 0.0, 1e-12) << uid;  // gap closed
        } else {
            EXPECT_LT(d.norm(), 1e-15) << uid;      // everyone else fixed
        }
    }
}

TEST_F(TiePreprocessor, AdjustNoKeepsOriginalGeometry) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_gapped(c, 0.1, true, "ADJUST=NO"));
    auto& r = c.registry;
    const auto& tie = r.get<Component::ContactTie>(*r.view<Component::ContactTie>().begin());
    EXPECT_FALSE(tie.adjust);

    const std::map<int, Eigen::Vector3d> original = node_positions(r);
    ASSERT_TRUE(ContactPreprocessor::build_tie_mortar(r));
    const auto& data = r.ctx().get<TieMortarCollection>().ties.at(0);
    EXPECT_FALSE(data.adjust_applied);
    EXPECT_EQ(data.max_adjust_move, 0.0);
    const std::map<int, Eigen::Vector3d> moved = node_positions(r);
    for (const auto& [uid, p] : moved) {
        EXPECT_LT((p - original.at(uid)).norm(), 1e-15) << uid;
    }
}

TEST_F(TiePreprocessor, AdjustRejectsInvertedAndCollapsedHexWithoutMovingNodes) {
    // Original positive thickness 0.1. Moving the bottom to z=0 either
    // inverts it (edge length changes by only 50%, below the old warning)
    // or collapses it. Neither may reach assembly or mutate reference nodes.
    for (double top : {-0.05, 0.0}) {
        SCOPED_TRACE(top);
        DataContext c;
        ASSERT_NO_FATAL_FAILURE(parse_gapped(c, 0.1));
        auto& r = c.registry;
        for (auto [n, uid, p] : r.view<Component::NodeUid, Component::Position>().each()) {
            if (uid.value >= 9 && uid.value <= 12) p.z = top - 0.1;
            if (uid.value >= 13 && uid.value <= 16) p.z = top;
        }
        const auto original = node_positions(r);
        EXPECT_FALSE(ContactPreprocessor::build_tie_mortar(r));
        for (const auto& [uid, p] : node_positions(r)) {
            EXPECT_EQ(p, original.at(uid)) << uid;
        }
        EXPECT_FALSE(r.ctx().contains<TieMortarCollection>());
        // The runner reports the rejected ADJUST through the shared failure
        // channel instead of an exception (system/AnalysisOutcome.h).
        EXPECT_TRUE(run_linearstatic_solver(c).failed());
    }
}

TEST_F(TiePreprocessor, AdjustRejectsLocalHexInversionWithPositiveCenter) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_gapped(c, -0.1));
    auto& r = c.registry;
    // All original vertical thicknesses are positive. After moving the
    // bottom face to z=0, the corner at node 13 is inverted, even though
    // the mean thickness (and hence the center determinant) stays positive.
    for (auto [n, uid, p] : r.view<Component::NodeUid, Component::Position>().each()) {
        if (uid.value == 13) p.z = -0.05;
    }
    const auto original = node_positions(r);
    EXPECT_FALSE(ContactPreprocessor::build_tie_mortar(r));
    for (const auto& [uid, p] : node_positions(r)) {
        EXPECT_EQ(p, original.at(uid)) << uid;
    }
}

TEST_F(TiePreprocessor, AdjustChecksIncidentElementsWithoutSelectedTieFaces) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_gapped(c, 0.1));
    auto& r = c.registry;
    entt::entity slave = entt::null;
    for (auto [n, uid] : r.view<Component::NodeUid>().each()) {
        if (uid.value == 9) slave = n;
    }
    ASSERT_TRUE(slave != entt::null);
    // A tet shares only the moving corner, not the selected tie face.
    // Its base is z=0.05, and its apex moves from z=0.1 to z=0: the tie's
    // parent hex remains valid but this neighboring tet would invert.
    std::vector<entt::entity> nodes;
    for (const Eigen::Vector3d p : {Eigen::Vector3d(0,0,0.05),
                                  Eigen::Vector3d(1,0,0.05),
                                  Eigen::Vector3d(0,1,0.05)}) {
        const auto n = r.create();
        r.emplace<Component::Position>(n, p.x(), p.y(), p.z());
        r.emplace<Component::NodeUid>(n, 17 + static_cast<int>(nodes.size()));
        nodes.push_back(n);
    }
    nodes.push_back(slave);
    const auto element = r.create();
    r.emplace<Component::ElementUid>(element, 3);
    r.emplace<Component::ElementType>(element, 304);
    r.emplace<Component::Connectivity>(element, nodes);
    const auto original = node_positions(r);
    EXPECT_FALSE(ContactPreprocessor::build_tie_mortar(r));
    for (const auto& [uid, p] : node_positions(r)) {
        EXPECT_EQ(p, original.at(uid)) << uid;
    }
}

TEST_F(TiePreprocessor, InpAdjustDefaultsToYes) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_gapped(c, 0.1, true, ""));
    auto& r = c.registry;
    const auto& tie = r.get<Component::ContactTie>(*r.view<Component::ContactTie>().begin());
    EXPECT_TRUE(tie.adjust);  // Abaqus *TIE default ADJUST=YES
}

TEST_F(TiePreprocessor, AdjustMatchesManuallyRelocatedGeometry) {
    // 参考几何验收: solving on the auto-adjusted model must equal solving on
    // a model whose coordinates were modified by hand with ADJUST=NO.
    const double gap = 0.1;
    std::map<int, Eigen::Vector3d> reference;
    for (bool manual : {false, true}) {
        DataContext c;
        ASSERT_NO_FATAL_FAILURE(
            parse_gapped(c, gap, true, manual ? "ADJUST=NO" : "ADJUST=YES"));
        auto& r = c.registry;
        if (manual) {
            // Move the slave nodes down by the gap by hand: the reference
            // geometry then equals the auto-adjusted one exactly.
            for (auto [n, uid, p] : r.view<Component::NodeUid, Component::Position>().each()) {
                if (uid.value >= 9 && uid.value <= 12) {
                    p.z -= gap;
                }
            }
        }
        prepare_linear(c);
        run_linearstatic_solver(c);
        for (auto [n, uid, d] : r.view<Component::NodeUid, Component::Displacement>().each()) {
            const Eigen::Vector3d v(d.dx, d.dy, d.dz);
            ASSERT_TRUE(v.allFinite()) << uid.value;
            if (!manual) {
                reference[uid.value] = v;
            } else {
                EXPECT_LT((v - reference.at(uid.value)).norm(), 1e-10) << uid.value;
            }
        }
    }
}

TEST_F(TiePreprocessor, AdjustWithZeroLoadProducesNoDisplacement) {
    // 零载荷: the reference-geometry change alone must not create strain.
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_gapped(c, 0.1, false, "ADJUST=YES"));
    auto& r = c.registry;
    prepare_linear(c);
    run_linearstatic_solver(c);
    for (auto [n, uid, d] : r.view<Component::NodeUid, Component::Displacement>().each()) {
        EXPECT_LT(Eigen::Vector3d(d.dx, d.dy, d.dz).norm(), 1e-12) << uid.value;
    }
}

TEST_F(TiePreprocessor, ZeroGapAdjustDoesNotMoveNodes) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse(c));  // blocks(): zero-gap interface
    auto& r = c.registry;
    auto& tie = r.get<Component::ContactTie>(*r.view<Component::ContactTie>().begin());
    tie.adjust = true;  // even with ADJUST, zero gap must not move nodes

    const std::map<int, Eigen::Vector3d> original = node_positions(r);
    ASSERT_TRUE(ContactPreprocessor::build_tie_mortar(r));
    const auto& data = r.ctx().get<TieMortarCollection>().ties.at(0);
    EXPECT_TRUE(data.adjust_applied);
    EXPECT_LT(data.max_adjust_move, 1e-14);
    const std::map<int, Eigen::Vector3d> moved = node_positions(r);
    for (const auto& [uid, p] : moved) {
        EXPECT_LT((p - original.at(uid)).norm(), 1e-14) << uid;
    }
}

TEST_F(TiePreprocessor, RankDeficientQuadOnTrianglesKeepsSharedRowsAndGeometry) {
    const auto path = dir / "partial_triangles.inp";
    {
        std::ofstream out(path);
        // The master ends at x=1.12. On the right slave quad (x=1..2)
        // only the leftmost of the seven sample columns hits it, so the
        // sampled shape functions span two dimensions. The left quad is
        // fully covered and shares nodes 2 and 5 with the right quad.
        out << R"(*NODE
1,0,0,0
2,1,0,0
3,2,0,0
4,0,1,0
5,1,1,0
6,2,1,0
7,0,0,1
8,1,0,1
9,2,0,1
10,0,1,1
11,1,1,1
12,2,1,1
13,0,0,0
14,1.12,0,0
15,1.12,1,0
16,0,1,0
17,0.56,0.5,-1
*ELEMENT, TYPE=C3D8I, ELSET=SLAVE
1,1,2,5,4,7,8,11,10
2,2,3,6,5,8,9,12,11
*ELEMENT, TYPE=C3D4, ELSET=MASTER
3,13,15,14,17
4,13,16,15,17
*ELSET, ELSET=SLAVE
1,2
*ELSET, ELSET=MASTER
3,4
*MATERIAL, NAME=MAT
*ELASTIC
1000,0.3
*SOLID SECTION, ELSET=SLAVE, MATERIAL=MAT
*SOLID SECTION, ELSET=MASTER, MATERIAL=MAT
*SURFACE, NAME=S, TYPE=ELEMENT
SLAVE,S1
*SURFACE, NAME=M, TYPE=ELEMENT
MASTER,S1
*TIE, TYPE=SURFACE TO SURFACE, ADJUST=YES
S,M
*STEP
*STATIC
1,1
*END STEP
)";
    }

    std::map<int, std::map<int, double>> covered_rows;
    for (bool include_rank_deficient_face : {false, true}) {
        SCOPED_TRACE(include_rank_deficient_face);
        DataContext c;
        ASSERT_TRUE(AbaqusParser::parse(path.string(), c));
        auto& r = c.registry;
        const auto ties = r.view<Component::ContactTie>();
        ASSERT_EQ(ties.size(), 1u);
        auto& tie = r.get<Component::ContactTie>(*ties.begin());
        ASSERT_TRUE(tie.adjust);
        ASSERT_EQ(tie.slave_faces.size(), 2u);
        if (!include_rank_deficient_face) {
            tie.slave_faces.pop_back();
        }
        const auto original = node_positions(r);
        ASSERT_TRUE(ContactPreprocessor::build_tie_mortar(r));
        const auto& data = r.ctx().get<TieMortarCollection>().ties.at(0);
        EXPECT_TRUE(data.adjust_applied);
        EXPECT_LT(data.max_adjust_move, 1e-10);
        for (const auto& [uid, p] : node_positions(r)) {
            EXPECT_LT((p - original.at(uid)).norm(), 1e-10) << uid;
        }
        std::set<int> untied;
        for (auto node : data.untied_nodes) {
            untied.insert(r.get<Component::NodeUid>(node).value);
        }
        EXPECT_EQ(untied, include_rank_deficient_face ? (std::set<int>{3, 6})
                                                     : std::set<int>{});
        std::map<int, std::map<int, double>> rows;
        for (const auto& row : data.rows) {
            auto& weights = rows[r.get<Component::NodeUid>(row.slave_node).value];
            for (size_t j = 0; j < row.master_nodes.size(); ++j) {
                weights.emplace(r.get<Component::NodeUid>(row.master_nodes[j]).value,
                                row.weights[j]);
            }
        }
        ASSERT_EQ(rows.size(), 4u);
        for (int uid : {1, 2, 4, 5}) {
            ASSERT_TRUE(rows.contains(uid)) << uid;
        }
        if (include_rank_deficient_face) {
            EXPECT_EQ(rows, covered_rows);
        } else {
            covered_rows = rows;
        }
    }
}

TEST_F(TiePreprocessor, AdjustSurvivesJsonRoundTrip) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_gapped(c, 0.1));
    auto& r = c.registry;
    const auto& tie = r.get<Component::ContactTie>(*r.view<Component::ContactTie>().begin());
    EXPECT_TRUE(tie.adjust);

    const auto json_path = dir / "roundtrip.json";
    ASSERT_TRUE(JsonExporter::save(json_path.string(), c));
    {
        DataContext reloaded;
        ASSERT_TRUE(JsonParser::parse(json_path.string(), reloaded));
        const auto& rt = reloaded.registry.get<Component::ContactTie>(
            *reloaded.registry.view<Component::ContactTie>().begin());
        EXPECT_TRUE(rt.adjust);  // exported as true, default true
        EXPECT_EQ(rt.tie_integration, "equal_weight");
    }
    {
        // Explicit false must be honored, and a non-boolean falls back to
        // the Abaqus default (true).
        nlohmann::json j;
        { std::ifstream in(json_path.string()); in >> j; }
        j["contact"][0]["adjust"] = false;
        j["contact"][0]["integration"] = "overlap";
        { std::ofstream out(json_path); out << j; }
        DataContext reloaded;
        ASSERT_TRUE(JsonParser::parse(json_path.string(), reloaded));
        const auto& rt = reloaded.registry.get<Component::ContactTie>(
            *reloaded.registry.view<Component::ContactTie>().begin());
        EXPECT_FALSE(rt.adjust);
        EXPECT_EQ(rt.tie_integration, "overlap");

        j["contact"][0]["adjust"] = "yes";
        { std::ofstream out(json_path); out << j; }
        DataContext fallback;
        ASSERT_TRUE(JsonParser::parse(json_path.string(), fallback));
        const auto& rt2 = fallback.registry.get<Component::ContactTie>(
            *fallback.registry.view<Component::ContactTie>().begin());
        EXPECT_TRUE(rt2.adjust);
    }
}

TEST_F(TiePreprocessor, IntegrationHasTwoExplicitMethods) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse(c));
    const auto path = dir / "integration.json";
    ASSERT_TRUE(JsonExporter::save(path.string(), c));
    nlohmann::json j;
    { std::ifstream in(path); in >> j; }
    for (const char* method : {"overlap", "equal_weight"}) {
        j["contact"][0]["integration"] = method;
        { std::ofstream out(path); out << j; }
        DataContext reloaded;
        ASSERT_TRUE(JsonParser::parse(path.string(), reloaded));
        const auto& tie = reloaded.registry.get<Component::ContactTie>(
            *reloaded.registry.view<Component::ContactTie>().begin());
        EXPECT_EQ(tie.tie_integration, method);
        EXPECT_TRUE(ContactPreprocessor::build_tie_mortar(reloaded.registry));
    }
    j["contact"][0].erase("integration");
    { std::ofstream out(path); out << j; }
    DataContext defaults;
    ASSERT_TRUE(JsonParser::parse(path.string(), defaults));
    EXPECT_EQ(defaults.registry.get<Component::ContactTie>(
        *defaults.registry.view<Component::ContactTie>().begin()).tie_integration, "overlap");
    for (const char* removed : {"auto", "triangle28", "quad49"}) {
        j["contact"][0]["integration"] = removed;
        { std::ofstream out(path); out << j; }
        DataContext invalid;
        EXPECT_FALSE(JsonParser::parse(path.string(), invalid)) << removed;
    }
}

TEST_F(TiePreprocessor, EqualWeightDoesNotFallBackForUncoveredSlaveFace) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse(c));
    auto& tie = c.registry.get<Component::ContactTie>(
        *c.registry.view<Component::ContactTie>().begin());
    ASSERT_EQ(tie.tie_integration, "equal_weight");
    tie.slave_faces[0].second = 3;  // perpendicular to the selected master face
    EXPECT_FALSE(ContactPreprocessor::build_tie_mortar(c.registry));
}

} // namespace

TEST_F(TiePreprocessor, FailureAfterAdjustRestoresGeometryAndDiscardsPartialPlan) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_gapped(c, 0.1));
    auto& r = c.registry;
    const auto before = node_positions(r);
    const auto broken = r.create();
    r.emplace<Component::ContactID>(broken, 999);
    r.emplace<Component::ContactGeneral>(broken).surface_elesets.push_back(r.create());
    const auto kind = formulation::AnalysisKind::NonlinearStatic;
    const auto result = prepare::prepare(c, kind);
    ASSERT_FALSE(result.ok);
    ASSERT_FALSE(result.errors.empty());
    ASSERT_EQ(result.errors.back(), "prepare: contact preprocessing failed");
    EXPECT_EQ(prepare::plan(r), nullptr);
    EXPECT_FALSE(r.ctx().contains<DofMap>());
    EXPECT_FALSE(r.ctx().contains<TieMortarCollection>());
    EXPECT_FALSE(r.ctx().contains<std::unique_ptr<TopologyData>>());
    EXPECT_TRUE(r.view<Component::PreAdjustPosition>().empty());
    EXPECT_EQ(before, node_positions(r));
    r.destroy(broken);
    ASSERT_TRUE(prepare::prepare(c, kind).ok);
    EXPECT_GT((node_positions(r).at(9) - before.at(9)).norm(), 1.e-6);
}
