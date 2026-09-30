// tests/contact/mortar_tangent_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Exact-tangent finite-difference tests for the mortar contact assembly
// (Puso & Laursen 2003, Eq. 25-43). The tangent must satisfy
//   K . delta = [f(x + eps*delta) - f(x - eps*delta)] / (2 eps)
// for arbitrary directions delta, which validates ALL linearization
// contributions at once: the weight variation (P1/P2 via D_p/E^i/E_int/J_p),
// the gap variation (Gmap), the averaged-normal variation (Appendix A), and
// the pressure law.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <random>
#include <vector>

#include "contact/MortarAssembly.h"

namespace {

using mortar::Vec3;
using namespace mortar_asm;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

Problem single_pair_problem() {
    // One warped slave quad (nodes 0-3) over one warped master quad (4-7).
    // The slave surface sits BELOW the master surface (z ~ -0.1 vs 0) with
    // outward normals +z, so the mortar gap g_n = g_vec . v_hat < 0: every
    // slave node is comfortably active (no max(0,.) kink in the FD path).
    Problem p;
    p.n_slave = 4;
    p.n_master = 4;
    p.slave_conn.push_back({0, 1, 2, 3});
    p.slave_nnodes.push_back(4);
    p.master_conn.push_back({0, 1, 2, 3});
    p.master_nnodes.push_back(4);
    for (int i = 0; i < 4; ++i) {
        p.corners.push_back({{Corner{(i + 3) % 4, (i + 1) % 4, 1.0}}});
        p.ref_sum_norm.push_back(1.0);
    }
    p.kappa = 1.0e6;
    p.n_gauss = 7;
    return p;
}

Problem two_pair_problem() {
    // Two slave quads sharing an edge (nodes 0-5) over two master quads
    // (nodes 6-11). Exercises multi-pair gap / pressure accumulation and
    // corner nodes shared with pair local dofs.
    Problem p;
    p.n_slave = 6;
    p.n_master = 6;
    p.slave_conn.push_back({0, 1, 4, 3});
    p.slave_nnodes.push_back(4);
    p.slave_conn.push_back({1, 2, 5, 4});
    p.slave_nnodes.push_back(4);
    p.master_conn.push_back({0, 1, 4, 3});
    p.master_nnodes.push_back(4);
    p.master_conn.push_back({1, 2, 5, 4});
    p.master_nnodes.push_back(4);
    auto add_node = [&](std::vector<Corner> cs) {
        p.corners.push_back(std::move(cs));
    };
    add_node({{Corner{3, 1, 1.0}}});                    // 0: facet 0
    add_node({{Corner{0, 4, 1.0}, Corner{4, 2, 1.0}}}); // 1: both facets
    add_node({{Corner{1, 5, 1.0}}});                    // 2: facet 1
    add_node({{Corner{4, 0, 1.0}}});                    // 3: facet 0
    add_node({{Corner{1, 3, 1.0}, Corner{5, 1, 1.0}}}); // 4: both facets
    add_node({{Corner{2, 4, 1.0}}});                    // 5: facet 1
    for (int i = 0; i < 6; ++i) {
        p.ref_sum_norm.push_back(1.0);
    }
    p.kappa = 1.0e6;
    p.n_gauss = 7;
    return p;
}

// Warped configurations (slave below master, generous xy overlap).
std::vector<Vec3> single_x1() {
    return {Vec3(0.10, 0.05, -0.10), Vec3(0.95, -0.05, -0.12),
            Vec3(1.05, 0.95, -0.08), Vec3(0.05, 1.10, -0.11)};
}
std::vector<Vec3> single_x2() {
    return {Vec3(-0.20, -0.20, 0.0), Vec3(1.30, -0.10, 0.02),
            Vec3(1.25, 1.30, -0.02), Vec3(-0.10, 1.20, 0.01)};
}

void fill_two_pair_config(std::vector<Vec3>& x1, std::vector<Vec3>& x2) {
    x1 = {Vec3(0.0, 0.0, -0.10), Vec3(0.5, 0.02, -0.11),
          Vec3(1.0, -0.01, -0.09), Vec3(0.02, 0.5, -0.12),
          Vec3(0.52, 0.55, -0.10), Vec3(1.02, 0.5, -0.08)};
    x2 = {Vec3(-0.1, -0.1, 0.0), Vec3(0.55, -0.12, 0.01),
          Vec3(1.1, -0.05, 0.0), Vec3(-0.12, 0.6, -0.01),
          Vec3(0.5, 0.62, 0.02), Vec3(1.12, 0.55, 0.0)};
}

// Assemble the dense tangent (blocks over all nodes) via the emit interface.
std::vector<Eigen::Matrix3d> dense_tangent(const Problem& p,
                                           const std::vector<Vec3>& x1,
                                           const std::vector<Vec3>& x2,
                                           const std::vector<double>& lambda) {
    const int n = p.n_slave + p.n_master;
    Evaluated ev;
    if (!evaluate(p, x1, x2, lambda, ev)) {
        return {};
    }
    std::vector<Eigen::Matrix3d> K(static_cast<size_t>(n) * n,
                                   Eigen::Matrix3d::Zero());
    tangent(p, x1, x2, lambda, ev,
            [&](int i, int j, const Eigen::Matrix3d& block) {
                K[static_cast<size_t>(i) * n + j] += block;
            });
    return K;
}

std::vector<Vec3> residual_flat(const Problem& p,
                                const std::vector<Vec3>& x1,
                                const std::vector<Vec3>& x2,
                                const std::vector<double>& lambda) {
    std::vector<Vec3> f1;
    std::vector<Vec3> f2;
    if (!residual(p, x1, x2, lambda, f1, f2)) {
        f1.clear();
        return {};
    }
    f1.insert(f1.end(), f2.begin(), f2.end());
    return f1;
}

// Central-difference directional derivative check.
void expect_tangent_matches_fd(const Problem& p,
                               const std::vector<Vec3>& x1,
                               const std::vector<Vec3>& x2,
                               const std::vector<double>& lambda,
                               uint64_t seed) {
    const int n = p.n_slave + p.n_master;
    const std::vector<Eigen::Matrix3d> K = dense_tangent(p, x1, x2, lambda);
    ASSERT_EQ(K.size(), static_cast<size_t>(n) * n);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    std::vector<Vec3> delta(n);
    for (int i = 0; i < n; ++i) {
        delta[i] = Vec3(uni(rng), uni(rng), uni(rng));
    }

    const double eps = 1.0e-6;
    auto xp1 = x1;
    auto xp2 = x2;
    auto xm1 = x1;
    auto xm2 = x2;
    for (int i = 0; i < p.n_slave; ++i) {
        xp1[i] += eps * delta[i];
        xm1[i] -= eps * delta[i];
    }
    for (int i = 0; i < p.n_master; ++i) {
        xp2[i] += eps * delta[p.n_slave + i];
        xm2[i] -= eps * delta[p.n_slave + i];
    }
    const std::vector<Vec3> fp = residual_flat(p, xp1, xp2, lambda);
    const std::vector<Vec3> fm = residual_flat(p, xm1, xm2, lambda);
    ASSERT_EQ(fp.size(), static_cast<size_t>(n));
    ASSERT_EQ(fm.size(), static_cast<size_t>(n));

    // K . delta
    Eigen::VectorXd kd = Eigen::VectorXd::Zero(3 * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            kd.segment<3>(3 * i) += K[static_cast<size_t>(i) * n + j] *
                                    delta[j];
        }
    }

    double scale = 0.0;
    for (int i = 0; i < n; ++i) {
        const Vec3 fd = (fp[i] - fm[i]) / (2.0 * eps);
        scale = std::max({scale, kd.segment<3>(3 * i).norm(), fd.norm()});
    }
    ASSERT_GT(scale, 1.0e-8) << "degenerate direction: test would be vacuous";
    for (int i = 0; i < n; ++i) {
        const Vec3 fd = (fp[i] - fm[i]) / (2.0 * eps);
        EXPECT_NEAR((kd.segment<3>(3 * i) - fd).norm(), 0.0, 1e-6 * scale)
            << "node " << i << " dof mismatch";
    }
}

// ---------------------------------------------------------------------------
// Residual sanity: force balance and activity
// ---------------------------------------------------------------------------

TEST(MortarAsmResidual, SinglePairActiveAndBalanced) {
    const Problem p = single_pair_problem();
    std::vector<Vec3> f1;
    std::vector<Vec3> f2;
    std::vector<NodeState> states;
    ASSERT_TRUE(residual(p, single_x1(), single_x2(), {}, f1, f2, &states));
    Vec3 sum = Vec3::Zero();
    for (const Vec3& f : f1) {
        sum += f;
    }
    for (const Vec3& f : f2) {
        sum += f;
    }
    EXPECT_NEAR(sum.norm(), 0.0, 1e-10 * f1[0].norm());
    int active = 0;
    for (const NodeState& s : states) {
        if (s.active) {
            ++active;
            EXPECT_DOUBLE_EQ(s.p, p.kappa * (-s.gap));
        }
    }
    EXPECT_EQ(active, 4);
}

TEST(MortarAsmResidual, TwoPairActiveAndBalanced) {
    const Problem p = two_pair_problem();
    std::vector<Vec3> x1;
    std::vector<Vec3> x2;
    fill_two_pair_config(x1, x2);
    std::vector<Vec3> f1;
    std::vector<Vec3> f2;
    ASSERT_TRUE(residual(p, x1, x2, {}, f1, f2));
    Vec3 sum = Vec3::Zero();
    for (const Vec3& f : f1) {
        sum += f;
    }
    for (const Vec3& f : f2) {
        sum += f;
    }
    EXPECT_NEAR(sum.norm(), 0.0, 1e-10 * f1[0].norm());
    for (int i = 0; i < p.n_slave; ++i) {
        EXPECT_GT(f1[i].norm(), 0.0) << "slave node " << i << " inactive";
    }
}

// ---------------------------------------------------------------------------
// Exact tangent vs central finite differences
// ---------------------------------------------------------------------------

TEST(MortarAsmTangent, SinglePairFiniteDifference) {
    const Problem p = single_pair_problem();
    expect_tangent_matches_fd(p, single_x1(), single_x2(), {}, 12345);
}

TEST(MortarAsmTangent, SinglePairFiniteDifferenceSecondDirection) {
    const Problem p = single_pair_problem();
    expect_tangent_matches_fd(p, single_x1(), single_x2(), {}, 777);
}

TEST(MortarAsmTangent, TwoPairFiniteDifference) {
    const Problem p = two_pair_problem();
    std::vector<Vec3> x1;
    std::vector<Vec3> x2;
    fill_two_pair_config(x1, x2);
    expect_tangent_matches_fd(p, x1, x2, {}, 424242);
}

TEST(MortarAsmTangent, TwoPairFiniteDifferenceAlm) {
    // With ALM multipliers the pressure law is p = max(0, lambda - kappa g_n);
    // the tangent must linearize the lambda-shifted law identically.
    const Problem p = two_pair_problem();
    std::vector<Vec3> x1;
    std::vector<Vec3> x2;
    fill_two_pair_config(x1, x2);
    std::vector<double> lambda(p.n_slave, 50.0);
    expect_tangent_matches_fd(p, x1, x2, lambda, 991);
}

// ---------------------------------------------------------------------------
// Pair-operator level FD checks (Gmap / P1 / P2 / E1 / E2)
// ---------------------------------------------------------------------------

TEST(MortarAsmTangent, PairOperatorFiniteDifference) {
    const Problem p = single_pair_problem();
    const auto x1 = single_x1();
    const auto x2 = single_x2();
    Evaluated ev0;
    ASSERT_TRUE(evaluate(p, x1, x2, {}, ev0));
    ASSERT_EQ(ev0.pairs.size(), 1u);

    std::mt19937_64 rng(555);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    std::vector<Vec3> d(8);
    for (int i = 0; i < 8; ++i) {
        d[static_cast<size_t>(i)] = Vec3(uni(rng), uni(rng), uni(rng));
    }
    const double eps = 1e-6;
    auto xp1 = x1;
    auto xp2 = x2;
    auto xm1 = x1;
    auto xm2 = x2;
    for (int i = 0; i < 4; ++i) {
        xp1[static_cast<size_t>(i)] += eps * d[static_cast<size_t>(i)];
        xm1[static_cast<size_t>(i)] -= eps * d[static_cast<size_t>(i)];
        xp2[static_cast<size_t>(i)] += eps * d[4 + static_cast<size_t>(i)];
        xm2[static_cast<size_t>(i)] -= eps * d[4 + static_cast<size_t>(i)];
    }
    Evaluated evp;
    Evaluated evm;
    ASSERT_TRUE(evaluate(p, xp1, xp2, {}, evp));
    ASSERT_TRUE(evaluate(p, xm1, xm2, {}, evm));

    Eigen::Matrix<double, 24, 1> dphi = Eigen::Matrix<double, 24, 1>::Zero();
    for (int q = 0; q < 4; ++q) {
        dphi.segment<3>(3 * q) = d[static_cast<size_t>(q)];
        dphi.segment<3>(12 + 3 * q) = d[4 + static_cast<size_t>(q)];
    }
    const PairEval& pe = ev0.pairs[0];

    // Gap-vector variation (Eqs. 26/41-43).
    for (int a = 0; a < 4; ++a) {
        const Vec3 dg_fd = (evp.g_vec[static_cast<size_t>(a)] -
                            evm.g_vec[static_cast<size_t>(a)]) / (2.0 * eps);
        const Vec3 dg_pred = pe.tan.Gmap[a] * dphi;
        EXPECT_NEAR((dg_fd - dg_pred).norm(), 0.0, 1e-9) << "A=" << a;
    }
    // Weight variations (Eq. 40).
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            const double dn1_fd =
                (evp.pairs[0].n1[a][b] - evm.pairs[0].n1[a][b]) / (2.0 * eps);
            const double dn2_fd =
                (evp.pairs[0].n2[a][b] - evm.pairs[0].n2[a][b]) / (2.0 * eps);
            EXPECT_NEAR(dn1_fd, pe.tan.P1[a][b].dot(dphi), 1e-9)
                << "P1(" << a << "," << b << ")";
            EXPECT_NEAR(dn2_fd, pe.tan.P2[a][b].dot(dphi), 1e-9)
                << "P2(" << a << "," << b << ")";
        }
    }
    // Projected-facet linearization (Eqs. B.3-B.5).
    auto flat_of = [&](const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
        mortar::Facet fk;
        fk.nnodes = 4;
        for (int i = 0; i < 4; ++i) {
            fk.x[static_cast<size_t>(i)] = a[static_cast<size_t>(i)];
        }
        mortar::Facet fl;
        fl.nnodes = 4;
        for (int i = 0; i < 4; ++i) {
            fl.x[static_cast<size_t>(i)] = b[static_cast<size_t>(i)];
        }
        Vec3 x0l, nl;
        mortar::facet_plane(fk, x0l, nl);
        return std::make_pair(mortar::project_facet(fk, x0l, nl),
                              mortar::project_facet(fl, x0l, nl));
    };
    const auto kp = flat_of(xp1, xp2);
    const auto km = flat_of(xm1, xm2);
    const auto k0 = flat_of(x1, x2);
    for (int side = 1; side <= 2; ++side) {
        const mortar::Facet& base = (side == 1) ? k0.first : k0.second;
        const mortar::Facet& fp = (side == 1) ? kp.first : kp.second;
        const mortar::Facet& fm = (side == 1) ? km.first : km.second;
        const auto& E = (side == 1) ? pe.tan.E1 : pe.tan.E2;
        for (int a = 0; a < 4; ++a) {
            for (int c = 0; c < 3; ++c) {
                const int col = 3 * a + c + (side == 2 ? 12 : 0);
                const double fd =
                    (fp.x[static_cast<size_t>(a)][c] -
                     fm.x[static_cast<size_t>(a)][c]) / (2.0 * eps);
                const double pred =
                    E.block<1, 24>(3 * a + c, 0).dot(dphi);
                EXPECT_NEAR(fd, pred, 1e-9)
                    << "E" << side << "(" << a << "," << c << ")";
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Analytic check: linear triangles (weights depend only on the area)
// ---------------------------------------------------------------------------

TEST(MortarAsmAnalytic, TriangleWeightsAreaOnly) {
    // Flat linear triangles: n1_AB = A(T) (1 + delta_AB) / 12 depends only on
    // the area, so an in-plane perturbation of node 0 gives the EXACT
    // d n1_AB = dA (1 + delta_AB) / 12 with dA = -(dx+dy)/2. The Delta-N
    // machinery must cancel internally and leave only the area term.
    Problem p;
    p.n_slave = 3;
    p.n_master = 3;
    p.slave_conn.push_back({0, 1, 2});
    p.slave_nnodes.push_back(3);
    p.master_conn.push_back({0, 1, 2});
    p.master_nnodes.push_back(3);
    for (int i = 0; i < 3; ++i) {
        p.corners.push_back({{Corner{(i + 2) % 3, (i + 1) % 3, 1.0}}});
        p.ref_sum_norm.push_back(1.0);
    }
    p.kappa = 1.0e6;
    p.n_gauss = 7;

    std::vector<Vec3> x1 = {Vec3(0, 0, -0.1), Vec3(1, 0, -0.1),
                            Vec3(0, 1, -0.1)};
    std::vector<Vec3> x2 = {Vec3(-0.5, -0.5, 0), Vec3(2, -0.5, 0),
                            Vec3(-0.5, 2, 0)};
    Evaluated ev0;
    ASSERT_TRUE(evaluate(p, x1, x2, {}, ev0));
    ASSERT_EQ(ev0.pairs.size(), 1u);
    const PairEval& pe = ev0.pairs[0];

    const double dx = 0.3e-6;
    const double dy = -0.2e-6;
    Eigen::Matrix<double, 24, 1> dphi = Eigen::Matrix<double, 24, 1>::Zero();
    dphi[0] = dx;
    dphi[1] = dy;

    const double dA = -(dx + dy) / 2.0;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            const double exact = dA * ((a == b) ? 2.0 : 1.0) / 12.0;
            EXPECT_NEAR(pe.tan.P1[a][b].dot(dphi), exact, 1e-12)
                << "(" << a << "," << b << ")";
        }
    }
}

// ---------------------------------------------------------------------------
// Averaged-normal jacobian vs finite differences
// ---------------------------------------------------------------------------

TEST(MortarAsmNormal, AveragedNormalJacobianFiniteDifference) {
    const Problem p = two_pair_problem();
    std::vector<Vec3> x1;
    std::vector<Vec3> x2;
    fill_two_pair_config(x1, x2);
    for (int a = 0; a < p.n_slave; ++a) {
        std::vector<std::pair<int, Eigen::Matrix3d>> jac;
        const Vec3 v = averaged_normal(p, x1, a, &jac);
        ASSERT_FALSE(jac.empty());
        std::mt19937_64 rng(1000 + static_cast<uint64_t>(a));
        std::uniform_real_distribution<double> uni(-1.0, 1.0);
        std::vector<Vec3> delta(p.n_slave);
        for (int i = 0; i < p.n_slave; ++i) {
            delta[i] = Vec3(uni(rng), uni(rng), uni(rng));
        }
        const double eps = 1.0e-6;
        auto xp = x1;
        auto xm = x1;
        for (int i = 0; i < p.n_slave; ++i) {
            xp[i] += eps * delta[i];
            xm[i] -= eps * delta[i];
        }
        const Vec3 vp = averaged_normal(p, xp, a, nullptr);
        const Vec3 vm = averaged_normal(p, xm, a, nullptr);
        const Vec3 fd = (vp - vm) / (2.0 * eps);
        Eigen::Vector3d jd = Eigen::Vector3d::Zero();
        for (const auto& [node, block] : jac) {
            jd += block * delta[node];
        }
        const double scale = std::max({jd.norm(), fd.norm(), 1e-30});
        EXPECT_NEAR((jd - fd).norm(), 0.0, 1e-6 * scale) << "node A=" << a;
    }
}

}  // namespace
