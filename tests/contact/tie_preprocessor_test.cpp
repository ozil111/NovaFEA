// Regression coverage for tie surface selection and the solver dispatch.
#include <gtest/gtest.h>
#include <Eigen/Core>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <nlohmann/json.hpp>

#include "DataContext.h"
#include "components/contact_components.h"
#include "components/mesh_components.h"
#include "contact/ContactPreprocessor.h"
#include "exporter_json/JsonExporter.h"
#include "linearstatic_runner.h"
#include "parser_abaqus/AbaqusParser.h"
#include "parser_json/JsonParser.h"

namespace {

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
            tie.mortar_elimination = mixed && id.value == 2;
        }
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

} // namespace
