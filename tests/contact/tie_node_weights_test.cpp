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

TEST(TieNodeWeights, PointOutsideTheFacetExtrapolatesShapeFunctions) {
    // Projection falls outside the square: the closest point lies on edge BC
    // (distance 0.5), while the plane-projection parent coordinate is
    // (2, 0), so the weights extrapolate linearly: -0.25/0.75/0.75/-0.25.
    const auto w = tie_one(unit_square(), {1, 2, 3, 4}, Vec3(1.5, 0.5, 0.0), 9);
    ASSERT_EQ(w.rows.size(), 1u);
    EXPECT_NEAR(weight_of(w.rows[0], 1), -0.25, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 2), 0.75, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 3), 0.75, 1e-12);
    EXPECT_NEAR(weight_of(w.rows[0], 4), -0.25, 1e-12);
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

namespace {

Eigen::Matrix3d offset_of(const tiemortar::NodeTieRow& row, int master) {
    for (size_t i = 0; i < row.offset_masters.size(); ++i) {
        if (row.offset_masters[i] == master) {
            return row.offset_weights[i];
        }
    }
    return Eigen::Matrix3d::Zero();
}

}  // namespace

// A slave node on the main surface (zero initial offset) has no normal-
// rotation coupling: the scalar interpolation is the whole constraint.
TEST(TieNodeWeights, ZeroOffsetHasNoNormalRotationCoupling) {
    const auto w = tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.5, 0.5, 0.0), 9);
    ASSERT_EQ(w.rows.size(), 1u);
    EXPECT_TRUE(w.rows[0].offset_masters.empty());
    EXPECT_TRUE(w.rows[0].offset_weights.empty());
}

// A slave node at height h above a planar facet gains
//   offset_j = -h grad_s N_j (x) n
// (only the column along n is nonzero here; n = +z for this facet ordering).
TEST(TieNodeWeights, NormalOffsetCouplesMasterNormalDisplacement) {
    const double h = 0.1;
    const auto w =
        tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.5, 0.5, h), 9);
    ASSERT_EQ(w.rows.size(), 1u);
    const auto& row = w.rows[0];
    ASSERT_EQ(row.offset_masters.size(), 4u);

    // grad_s N = (-0.5,-0.5), (0.5,-0.5), (0.5,0.5), (-0.5,0.5)
    const double gx[4] = {-0.5, 0.5, 0.5, -0.5};
    const double gy[4] = {-0.5, -0.5, 0.5, 0.5};
    for (int a = 0; a < 4; ++a) {
        const Eigen::Matrix3d block = offset_of(row, a + 1);
        Eigen::Matrix3d expected = Eigen::Matrix3d::Zero();
        expected(0, 2) = -h * gx[a];
        expected(1, 2) = -h * gy[a];
        EXPECT_TRUE(block.isApprox(expected, 1e-12)) << a + 1;
    }
    // Sum of blocks vanishes (the constant part of the normal rotation is a
    // rigid translation, which the scalar shape functions already carry).
    Eigen::Matrix3d sum = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < row.offset_weights.size(); ++i) {
        sum += row.offset_weights[i];
    }
    EXPECT_TRUE(sum.isZero(1e-12));
}

// Outside the facet the displacement weights extrapolate from the plane
// projection (2, 2), but the normal-rotation coupling keeps the gradient at
// the closest boundary point (1, 1).
TEST(TieNodeWeights, OutsideFacetKeepsBoundaryGradientForOffsetCoupling) {
    const double h = 0.1;
    const auto w =
        tie_one(unit_square(), {1, 2, 3, 4}, Vec3(1.5, 1.5, h), 9);
    ASSERT_EQ(w.rows.size(), 1u);
    const auto& row = w.rows[0];
    EXPECT_NEAR(weight_of(row, 1), 0.25, 1e-12);
    EXPECT_NEAR(weight_of(row, 2), -0.75, 1e-12);
    EXPECT_NEAR(weight_of(row, 3), 2.25, 1e-12);
    EXPECT_NEAR(weight_of(row, 4), -0.75, 1e-12);
    ASSERT_EQ(row.offset_masters.size(), 3u);

    // Surface gradient at the corner (1, 1); node 1 has zero gradient:
    // gx = (0, 0, 1, -1), gy = (0, -1, 1, 0).
    const double gx[4] = {0.0, 0.0, 1.0, -1.0};
    const double gy[4] = {0.0, -1.0, 1.0, 0.0};
    for (int a = 0; a < 4; ++a) {
        const Eigen::Matrix3d block = offset_of(row, a + 1);
        Eigen::Matrix3d expected = Eigen::Matrix3d::Zero();
        expected(0, 2) = -h * gx[a];
        expected(1, 2) = -h * gy[a];
        EXPECT_TRUE(block.isApprox(expected, 1e-12)) << a + 1;
    }
}

// The coupling changes sign with the signed offset (node below the facet).
TEST(TieNodeWeights, OffsetCouplingFollowsSignedOffset) {
    const auto above =
        tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.5, 0.5, 0.1), 9);
    const auto below =
        tie_one(unit_square(), {1, 2, 3, 4}, Vec3(0.5, 0.5, -0.1), 9);
    ASSERT_EQ(above.rows.size(), 1u);
    ASSERT_EQ(below.rows.size(), 1u);
    ASSERT_EQ(above.rows[0].offset_weights.size(),
              below.rows[0].offset_weights.size());
    for (size_t i = 0; i < above.rows[0].offset_weights.size(); ++i) {
        EXPECT_TRUE(above.rows[0].offset_weights[i].isApprox(
            -below.rows[0].offset_weights[i], 1e-12));
    }
}
