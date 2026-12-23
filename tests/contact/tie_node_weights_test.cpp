// Unit coverage for the node-to-surface tie weight kernel (closest point on
// the main facet + main shape functions).
#include <gtest/gtest.h>

#include <array>
#include <vector>

#include "contact/tie/TieNodeWeights.h"

namespace {

using tiemortar::Facet;
using tiemortar::NodeTieWeights;
using tiemortar::Vec3;

// Unit square main facet A(0,0) B(1,0) C(1,1) D(0,1) at z = 0, node ids 1..4.
Facet unit_square() {
    Facet f;
    f.nnodes = 4;
    f.x[0] = Vec3(0.0, 0.0, 0.0);
    f.x[1] = Vec3(1.0, 0.0, 0.0);
    f.x[2] = Vec3(1.0, 1.0, 0.0);
    f.x[3] = Vec3(0.0, 1.0, 0.0);
    return f;
}

NodeTieWeights tie_one(const Facet& facet, const std::array<int, 4>& ids,
                       const Vec3& slave, int slave_id, double tolerance = 1.0) {
    return tiemortar::assemble_node_tie_weights({facet}, {ids}, {slave},
                                                {slave_id}, tolerance);
}

double weight_of(const tiemortar::NodeTieRow& row, int master) {
    for (size_t i = 0; i < row.masters.size(); ++i) {
        if (row.masters[i] == master) {
            return row.weights[i];
        }
    }
    return 0.0;
}

}  // namespace

TEST(TieNodeWeights, VertexGivesUnitWeight) {
    const auto w = tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.0, 0.0, 0.0), 9);
    ASSERT_TRUE(w.error.empty());
    ASSERT_EQ(w.rows.size(), 1u);
    EXPECT_EQ(w.rows[0].slave, 9);
    EXPECT_NEAR(weight_of(w.rows[0], 1), 1.0, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 2), 0.0, 1e-12);
    EXPECT_NEAR(w.rows[0].distance, 0.0, 1e-12);
}

TEST(TieNodeWeights, EdgeMidpointSplitsBetweenTheEdgeNodes) {
    const auto w = tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.5, 0.0, 0.0), 9);
    ASSERT_EQ(w.rows.size(), 1u);
    EXPECT_NEAR(weight_of(w.rows[0], 1), 0.5, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 2), 0.5, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 3), 0.0, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 4), 0.0, 1e-12);
}

TEST(TieNodeWeights, CenterGivesQuarterWeights) {
    const auto w = tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.5, 0.5, 0.0), 9);
    ASSERT_EQ(w.rows.size(), 1u);
    for (int m = 1; m <= 4; ++m) {
        EXPECT_NEAR(weight_of(w.rows[0], m), 0.25, 1e-12) << m;
    }
}

// N14 of the validation design: P(0.3, 0.4) on the unit square gives the
// bilinear weights 0.42 / 0.18 / 0.12 / 0.28.
TEST(TieNodeWeights, OffCenterPointUsesBilinearWeights) {
    const auto w = tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.3, 0.4, 0.0), 9);
    ASSERT_EQ(w.rows.size(), 1u);
    EXPECT_NEAR(weight_of(w.rows[0], 1), 0.42, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 2), 0.18, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 3), 0.12, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 4), 0.28, 1e-12);
    double total = 0.0;
    for (double v : w.rows[0].weights) total += v;
    EXPECT_NEAR(total, 1.0, 1e-12);
}

TEST(TieNodeWeights, PointOutsideTheFacetClampsToTheBoundary) {
    // Projection falls outside the square: the closest point lies on edge BC.
    const auto w = tie_one(unit_square(), {1, 2, 3, 4}, Vec3(1.5, 0.5, 0.0), 9);
    ASSERT_EQ(w.rows.size(), 1u);
    EXPECT_NEAR(weight_of(w.rows[0], 2), 0.5, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 3), 0.5, 1e-12);
    EXPECT_NEAR(w.rows[0].distance, 0.5, 1e-12);
}

TEST(TieNodeWeights, NodeBeyondToleranceIsUntied) {
    const auto w = tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.5, 0.5, 0.4), 9, 0.1);
    EXPECT_TRUE(w.rows.empty());
    ASSERT_EQ(w.untied.size(), 1u);
    EXPECT_EQ(w.untied[0], 9);
}

TEST(TieNodeWeights, TriangleUsesBarycentricWeights) {
    Facet f;
    f.nnodes = 3;
    f.x[0] = Vec3(0.0, 0.0, 0.0);
    f.x[1] = Vec3(1.0, 0.0, 0.0);
    f.x[2] = Vec3(0.0, 1.0, 0.0);
    const auto w = tie_one(f, {1, 2, 3, -1}, Vec3(0.25, 0.25, 0.0), 9);
    ASSERT_EQ(w.rows.size(), 1u);
    EXPECT_NEAR(weight_of(w.rows[0], 1), 0.5, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 2), 0.25, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 3), 0.25, 1e-12);
}

TEST(TieNodeWeights, ClosestFacetWinsAndSelfReferenceIsDropped) {
    // Two main facets: the second one owns the secondary node's own id.
    Facet a = unit_square();
    Facet b;
    b.nnodes = 4;
    b.x[0] = Vec3(0.0, 0.0, 1.0);
    b.x[1] = Vec3(1.0, 0.0, 1.0);
    b.x[2] = Vec3(1.0, 1.0, 1.0);
    b.x[3] = Vec3(0.0, 1.0, 1.0);
    const auto w = tiemortar::assemble_node_tie_weights(
        {a, b}, {std::array<int, 4>{1, 2, 3, 4}, std::array<int, 4>{5, 6, 7, 8}},
        {Vec3(0.5, 0.5, 0.9), Vec3(0.5, 0.5, 0.0)}, {9, 10}, 1.0);
    ASSERT_TRUE(w.error.empty());
    ASSERT_EQ(w.rows.size(), 2u);
    // Node 9 is closer to the z = 1 facet; node 10 to the z = 0 facet.
    EXPECT_NEAR(weight_of(w.rows[0], 6), 0.25, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[1], 2), 0.25, 1e-12);

    // A secondary node that is itself a main node of the closest facet has no
    // constraint to impose and stays untied instead of forming a cycle.
    const auto self = tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.0, 0.0, 0.0), 1);
    EXPECT_TRUE(self.rows.empty());
    ASSERT_EQ(self.untied.size(), 1u);
}

TEST(TieNodeWeights, RejectsInconsistentInput) {
    const auto w = tiemortar::assemble_node_tie_weights(
        {}, {}, {Vec3(0.0, 0.0, 0.0)}, {9}, 1.0);
    EXPECT_FALSE(w.error.empty());
    EXPECT_TRUE(w.rows.empty());
}
