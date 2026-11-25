// tests/element/c3d8_mass_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Hex8 集中质量分配单元测试。
//
// 回归重点：C3D8R 的节点质量必须取一致质量矩阵的行和
// (m_i = rho * integral(N_i dV))，与 Abaqus 的集中方式一致。旧的均分规则
// rho*V/8 只在仿射（未畸变）单元上与行和相等；畸变单元上两者相差约 1%，
// 模态频率因此超出 1e-5 容差（seg2seg tie modal s42）。
//
// 参考值在测试内用独立的 2x2x2 高斯积分实现，不复用生产代码的 helper。

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <entt/entt.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "TopologyData.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "mass/c3d8/C3D8Mass.h"

namespace {

// Abaqus 六面体节点参数符号
constexpr double kSigns[8][3] = {
    {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
    {-1, -1,  1}, {1, -1,  1}, {1, 1,  1}, {-1, 1,  1}};

// 独立参考：2x2x2 高斯积分的一致质量行和 S_i = integral(N_i dV) 与单元体积。
void reference_row_sums(const double (&coords)[8][3], double S[8], double& volume) {
    const double g = 1.0 / std::sqrt(3.0);
    const double points[2] = {-g, g};

    Eigen::Matrix<double, 8, 3> xyz;
    for (int i = 0; i < 8; ++i) {
        for (int d = 0; d < 3; ++d) xyz(i, d) = coords[i][d];
    }

    for (int i = 0; i < 8; ++i) S[i] = 0.0;
    volume = 0.0;

    for (const double xi : points) {
        for (const double eta : points) {
            for (const double zeta : points) {
                double N[8];
                Eigen::Matrix<double, 8, 3> dN;
                for (int i = 0; i < 8; ++i) {
                    const double xi_i = kSigns[i][0];
                    const double eta_i = kSigns[i][1];
                    const double zeta_i = kSigns[i][2];
                    N[i] = 0.125 * (1.0 + xi_i * xi) * (1.0 + eta_i * eta) *
                           (1.0 + zeta_i * zeta);
                    dN(i, 0) = 0.125 * xi_i * (1.0 + eta_i * eta) * (1.0 + zeta_i * zeta);
                    dN(i, 1) = 0.125 * eta_i * (1.0 + xi_i * xi) * (1.0 + zeta_i * zeta);
                    dN(i, 2) = 0.125 * zeta_i * (1.0 + xi_i * xi) * (1.0 + eta_i * eta);
                }
                const double det_j = (dN.transpose() * xyz).determinant();
                volume += det_j;
                for (int i = 0; i < 8; ++i) S[i] += det_j * N[i];
            }
        }
    }
}

entt::entity make_hex(entt::registry& registry, const double (&coords)[8][3]) {
    std::vector<entt::entity> nodes;
    nodes.reserve(8);
    for (int i = 0; i < 8; ++i) {
        const entt::entity n = registry.create();
        auto& pos = registry.emplace<Component::Position>(n);
        pos.x = coords[i][0];
        pos.y = coords[i][1];
        pos.z = coords[i][2];
        nodes.push_back(n);
    }
    const entt::entity element = registry.create();
    registry.emplace<Component::Connectivity>(element).nodes = std::move(nodes);
    registry.emplace<Component::ElementUid>(element, Component::ElementUid{1});
    return element;
}

void bind_material(entt::registry& registry, double rho) {
    const entt::entity material = registry.create();
    registry.emplace<Component::LinearElasticParams>(
        material, Component::LinearElasticParams{rho, 210.0e3, 0.3});
    auto topology = std::make_unique<TopologyData>();
    topology->element_uid_to_material_map.assign(2, entt::null);
    topology->element_uid_to_material_map[1] = material;
    registry.ctx().emplace<std::unique_ptr<TopologyData>>(std::move(topology));
}

std::vector<double> nodal_masses(const entt::registry& registry, entt::entity element) {
    const auto& conn = registry.get<Component::Connectivity>(element);
    std::vector<double> masses;
    masses.reserve(conn.nodes.size());
    for (const entt::entity node : conn.nodes) {
        masses.push_back(registry.get<Component::Mass>(node).value);
    }
    return masses;
}

}  // namespace

// 仿射（未畸变）单元：行和精确等于 rho*V/8，行为与旧均分规则一致。
TEST(C3D8Mass, UndistortedCubeGivesUniformEighth) {
    constexpr double rho = 7.85e-9;
    double coords[8][3];
    for (int i = 0; i < 8; ++i) {
        for (int d = 0; d < 3; ++d) coords[i][d] = 0.5 * kSigns[i][d];
    }

    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);
    bind_material(registry, rho);

    ASSERT_TRUE(compute_c3d8_mass(registry, element, 1));
    const std::vector<double> m = nodal_masses(registry, element);
    ASSERT_EQ(8u, m.size());

    const double expected = rho / 8.0;  // V = 1
    for (double value : m) {
        EXPECT_NEAR(value, expected, 1.0e-15 * rho);
    }
}

// 畸变单元：节点质量按行和分配，比例与参考积分一致，总量守恒。
TEST(C3D8Mass, DistortedHexUsesConsistentRowSums) {
    constexpr double rho = 7.85e-9;
    double coords[8][3];
    for (int i = 0; i < 8; ++i) {
        for (int d = 0; d < 3; ++d) coords[i][d] = 0.5 * kSigns[i][d];
    }
    // 单角节点面内偏移 8% 边长，单元体积不变但质量分布改变。
    coords[6][0] += 0.08;
    coords[6][1] -= 0.05;

    double S[8];
    double volume = 0.0;
    reference_row_sums(coords, S, volume);
    double S_total = 0.0;
    for (int i = 0; i < 8; ++i) S_total += S[i];
    ASSERT_GT(S_total, 0.0);

    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);
    bind_material(registry, rho);

    ASSERT_TRUE(compute_c3d8_mass(registry, element, 1));
    const std::vector<double> m = nodal_masses(registry, element);
    ASSERT_EQ(8u, m.size());

    double m_total = 0.0;
    for (double value : m) m_total += value;
    ASSERT_GT(m_total, 0.0);

    // 分布必须复现行和比例（与单元总体积的定义无关）。
    for (int i = 0; i < 8; ++i) {
        EXPECT_NEAR(m[i] / m_total, S[i] / S_total, 1.0e-13);
    }

    // 同时确认该单元的均分结果确实偏离行和，否则本测试无效。
    double max_uniform_deviation = 0.0;
    for (double value : m) {
        max_uniform_deviation =
            std::max(max_uniform_deviation, std::abs(value - m_total / 8.0) / (m_total / 8.0));
    }
    EXPECT_GT(max_uniform_deviation, 1.0e-3);
}
