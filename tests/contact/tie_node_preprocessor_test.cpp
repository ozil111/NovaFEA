// Regression coverage for node-to-surface tie ADJUST geometry validation.
#include <gtest/gtest.h>
#include <Eigen/Core>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include "DataContext.h"
#include "components/contact_components.h"
#include "components/mesh_components.h"
#include "contact/ContactPreprocessor.h"
#include "linearstatic_runner.h"
#include "parser_abaqus/AbaqusParser.h"
#include "prepare/PrepareAnalysis.h"
#include "element/FormulationRegistry.h"

namespace {

// Two stacked C3D6 wedges sharing the same triangular footprint:
// master wedge [master_top - 1, master_top], slave wedge [slave_bottom,
// slave_top]. E1's top face (S2) is the main surface and E2's bottom face
// (S1) provides the secondary nodes, so ADJUST relocates nodes 7..9 onto the
// main surface while every incident element is a C3D6.
std::string c3d6_wedges(double master_top, double slave_bottom,
                        double slave_top) {
    const double mx[3] = {0.0, 1.0, 0.0};
    const double my[3] = {0.0, 0.0, 1.0};
    const double master_bottom = master_top - 1.0;
    std::ostringstream s;
    s << "*NODE\n";
    for (int a = 0; a < 3; ++a)
        s << a + 1 << ',' << mx[a] << ',' << my[a] << ',' << master_bottom << '\n';
    for (int a = 0; a < 3; ++a)
        s << a + 4 << ',' << mx[a] << ',' << my[a] << ',' << master_top << '\n';
    for (int a = 0; a < 3; ++a)
        s << a + 7 << ',' << mx[a] << ',' << my[a] << ',' << slave_bottom << '\n';
    for (int a = 0; a < 3; ++a)
        s << a + 10 << ',' << mx[a] << ',' << my[a] << ',' << slave_top << '\n';
    s << "*ELEMENT, TYPE=C3D6\n1,1,2,3,4,5,6\n2,7,8,9,10,11,12\n"
         "*ELSET, ELSET=E1\n1\n*ELSET, ELSET=E2\n2\n"
         "*ELSET, ELSET=ALL\n1,2\n"
         "*MATERIAL, NAME=MAT\n*ELASTIC\n1000,0.3\n"
         "*SOLID SECTION, ELSET=ALL, MATERIAL=MAT\n"
         "*SURFACE, NAME=M, TYPE=ELEMENT\nE1,S2\n"
         "*SURFACE, NAME=S, TYPE=ELEMENT\nE2,S1\n"
         "*TIE, NAME=T1, POSITION TOLERANCE=0.5, TYPE=NODE TO SURFACE\nS,M\n"
         "*STEP\n*STATIC\n1,1\n*BOUNDARY\n"
         "1,1,3,0\n2,1,3,0\n3,1,3,0\n*CLOAD\n"
         "10,3,1\n11,3,1\n12,3,1\n*END STEP\n";
    return s.str();
}

std::map<int, Eigen::Vector3d> node_positions(entt::registry& r) {
    std::map<int, Eigen::Vector3d> out;
    for (auto [n, uid, p] : r.view<Component::NodeUid, Component::Position>().each()) {
        out[uid.value] = Eigen::Vector3d(p.x, p.y, p.z);
    }
    return out;
}

class TieNodePreprocessor : public ::testing::Test {
protected:
    std::filesystem::path dir = std::filesystem::temp_directory_path() /
        ("novafea_node_tie_" + std::to_string(
            std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    void SetUp() override { std::filesystem::create_directories(dir); }
    void TearDown() override { std::filesystem::remove_all(dir); }
    void parse_wedges(DataContext& c, double master_top, double slave_bottom,
                      double slave_top) {
        const auto path = dir / "wedges.inp";
        { std::ofstream out(path); out << c3d6_wedges(master_top, slave_bottom, slave_top); }
        ASSERT_TRUE(AbaqusParser::parse(path.string(), c));
        ASSERT_EQ(c.registry.view<Component::ContactTie>().size(), 1u);
        c.cli_output_path = (dir / "result.vtk").string();
    }
};

TEST_F(TieNodePreprocessor, C3D6DefaultAdjustPreparesAndSolves) {
    DataContext c;
    ASSERT_NO_FATAL_FAILURE(parse_wedges(c, 1.0, 1.1, 2.1));
    auto& r = c.registry;
    EXPECT_TRUE(r.get<Component::ContactTie>(
        *r.view<Component::ContactTie>().begin()).adjust);

    const auto original = node_positions(r);
    ASSERT_TRUE(ContactPreprocessor::build_tie_node_to_surface(r));
    const auto& data = r.ctx().get<TieNodeCollection>().ties.at(0);
    EXPECT_TRUE(data.adjust_applied);
    EXPECT_NEAR(data.max_adjust_move, 0.1, 1e-12);
    EXPECT_EQ(data.rows.size(), 3u);
    EXPECT_TRUE(data.untied_nodes.empty());

    const auto moved = node_positions(r);
    for (int uid = 1; uid <= 12; ++uid) {
        if (uid >= 7 && uid <= 9) {
            EXPECT_NEAR(moved.at(uid).z(), 1.0, 1e-12) << uid;
        } else {
            EXPECT_LT((moved.at(uid) - original.at(uid)).norm(), 1e-15) << uid;
        }
    }

    const auto prepared =
        prepare::prepare(c, formulation::AnalysisKind::LinearStatic);
    ASSERT_TRUE(prepared.ok) << (prepared.errors.empty() ? "" : prepared.errors.front());
    EXPECT_FALSE(run_linearstatic_solver(c).failed());
    for (auto [n, uid, d] : r.view<Component::NodeUid, Component::Displacement>().each()) {
        ASSERT_TRUE(Eigen::Vector3d(d.dx, d.dy, d.dz).allFinite()) << uid.value;
        if (uid.value >= 10) EXPECT_GT(d.dz, 0.0) << uid.value;
    }
}

TEST_F(TieNodePreprocessor, C3D6AdjustRejectsInvertedCandidateWithoutMoving) {
    DataContext c;
    // Slave wedge spans z in [0.1, 0.2]; ADJUST moves its bottom face to the
    // main surface at z=0.3, inverting the C3D6 element. The shared geometry
    // check must reject the move before any coordinate is written.
    ASSERT_NO_FATAL_FAILURE(parse_wedges(c, 0.3, 0.1, 0.2));
    auto& r = c.registry;
    const auto original = node_positions(r);
    EXPECT_FALSE(ContactPreprocessor::build_tie_node_to_surface(r));
    for (const auto& [uid, p] : node_positions(r)) {
        EXPECT_LT((p - original.at(uid)).norm(), 1e-15) << uid;
    }
    EXPECT_FALSE(r.ctx().contains<TieNodeCollection>());
    const auto prepared =
        prepare::prepare(c, formulation::AnalysisKind::LinearStatic);
    EXPECT_FALSE(prepared.ok);
}

}  // namespace
