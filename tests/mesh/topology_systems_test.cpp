// tests/mesh/topology_systems_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// 二阶实体面节点（TopologySystems::get_face_nodes_quadratic）回归测试。
//
// 契约（见 TopologySystems.h 与 Hex20StiffnessMatrix.h）：面的节点序为
// 「角点环在前，随后是按同一环序排列的边中点」，即第 k 个边中点连接角点环
// 的第 k 与第 (k+1)%n 个角点。C3D20 的后面（Abaqus S5，局部面 3）曾误用右
// 面的边中点（mid(1,2)=nodes[9]、mid(5,6)=nodes[13]，而非 mid(3,4)=nodes[10]、
// mid(7,8)=nodes[14]），使背面 mortar tie 用面外节点插值。
//
// 用例分两层：
//   1) 逐面几何断言：六个 C3D20 面与四个 C3D10 面的边中点必须是对应角点边的
//      几何中点（覆盖全部面，不只底面/顶面）；
//   2) 取面路径断言：extract_exterior_faces(..., include_mids=true) 是
//      build_tie_mortar 实际调用的入口，其返回的 Q8 面必须落在该面的平面内。

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <vector>

#include "TopologyData.h"
#include "components/mesh_components.h"
#include "contact/ContactPreprocessGeometry.h"
#include "mesh/TopologySystems.h"

namespace {

constexpr double kTol = 1e-12;

using Coords = std::array<double, 3>;

// Abaqus C3D20 边表（0-based）：8=mid(0,1) 9=mid(1,2) 10=mid(2,3)
// 11=mid(3,0) 12=mid(4,5) 13=mid(5,6) 14=mid(6,7) 15=mid(7,4)
// 16=mid(0,4) 17=mid(1,5) 18=mid(2,6) 19=mid(3,7)
// （与 Hex20StiffnessMatrix.h 中 C3D20 的节点定义一致）
constexpr int kHex20Edges[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},
    {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7}};

// Abaqus C3D10 边表（0-based）：4=mid(0,1) 5=mid(1,2) 6=mid(2,0)
// 7=mid(0,3) 8=mid(1,3) 9=mid(2,3)
constexpr int kTet10Edges[6][2] = {
    {0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};

Coords midpoint(const Coords& a, const Coords& b) {
    return {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]),
            0.5 * (a[2] + b[2])};
}

// 由角点坐标按 Abaqus 边表补出边中点：返回节点 ID 列表（1-based，角点在前、
// 边中点在后的 Abaqus 顺序），并填充 ID -> 坐标表。
std::vector<NodeID> make_second_order_nodes(const std::vector<Coords>& corners,
                                            const int (*edges)[2],
                                            int edge_count,
                                            std::map<NodeID, Coords>& coords) {
    std::vector<NodeID> nodes;
    nodes.reserve(corners.size() + static_cast<size_t>(edge_count));
    for (size_t i = 0; i < corners.size(); ++i) {
        const NodeID id = static_cast<NodeID>(i) + 1;
        nodes.push_back(id);
        coords[id] = corners[i];
    }
    for (int e = 0; e < edge_count; ++e) {
        const NodeID id = static_cast<NodeID>(corners.size()) + e + 1;
        nodes.push_back(id);
        coords[id] = midpoint(corners[static_cast<size_t>(edges[e][0])],
                              corners[static_cast<size_t>(edges[e][1])]);
    }
    return nodes;
}

// 规则 1x1x1 立方体角点（Abaqus 节点序 1..8）
std::vector<Coords> unit_cube_corners() {
    return {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
            {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
}

// 非仿射（扭曲）立方体角点：排除“轴向/正交假设”的巧合
std::vector<Coords> warped_cube_corners() {
    return {{0, 0, 0},     {1.2, 0.1, 0},   {1.1, 1.1, 0.2}, {0, 0.9, 0.1},
            {0.05, 0.05, 1.3}, {1.1, 0, 1.0},  {1.2, 1.0, 1.1}, {0, 1.2, 0.9}};
}

// 逐面断言：角点项与 get_faces_from_element 完全相同；第 k 个边中点是角点环
// 第 k、k+1 个角点的几何中点（因此必然落在该面的棱上）。
void expect_midsides_follow_corner_loop(
    const std::vector<NodeID>& nodes, const std::map<NodeID, Coords>& coords,
    int element_type, int corner_count) {
    const auto corner_faces =
        TopologySystems::get_faces_from_element(nodes, element_type);
    const auto full_faces =
        TopologySystems::get_face_nodes_quadratic(nodes, element_type);
    ASSERT_EQ(full_faces.size(), corner_faces.size());
    for (size_t f = 0; f < full_faces.size(); ++f) {
        SCOPED_TRACE(::testing::Message() << "face " << f);
        ASSERT_EQ(static_cast<int>(corner_faces[f].size()), corner_count);
        ASSERT_EQ(static_cast<int>(full_faces[f].size()), 2 * corner_count);
        for (int k = 0; k < corner_count; ++k) {
            const NodeID corner = full_faces[f][static_cast<size_t>(k)];
            EXPECT_EQ(corner, corner_faces[f][static_cast<size_t>(k)]);
            const NodeID next =
                corner_faces[f][static_cast<size_t>((k + 1) % corner_count)];
            const NodeID mid =
                full_faces[f][static_cast<size_t>(corner_count + k)];
            const Coords expect = midpoint(coords.at(corner), coords.at(next));
            const Coords got = coords.at(mid);
            EXPECT_NEAR(got[0], expect[0], kTol) << "midside node " << mid;
            EXPECT_NEAR(got[1], expect[1], kTol) << "midside node " << mid;
            EXPECT_NEAR(got[2], expect[2], kTol) << "midside node " << mid;
        }
    }
}

// 单个 C3D20 单位立方体（20 节点 + 一个单元 + 一个 eleset）的 registry
struct Hex20UnitCube {
    entt::registry registry;
    entt::entity element = entt::null;
    entt::entity eleset = entt::null;
    std::vector<NodeID> ids;

    Hex20UnitCube() {
        std::map<NodeID, Coords> coords;
        ids = make_second_order_nodes(unit_cube_corners(), kHex20Edges, 12,
                                      coords);
        std::vector<entt::entity> node_entities;
        node_entities.reserve(ids.size());
        for (const NodeID id : ids) {
            const auto node = registry.create();
            registry.emplace<Component::NodeUid>(node, Component::NodeUid{id});
            const Coords& p = coords.at(id);
            registry.emplace<Component::Position>(
                node, Component::Position{p[0], p[1], p[2]});
            node_entities.push_back(node);
        }
        element = registry.create();
        registry.emplace<Component::ElementUid>(element,
                                               Component::ElementUid{1});
        registry.emplace<Component::ElementType>(element,
                                                Component::ElementType{320});
        registry.emplace<Component::Connectivity>(
            element, Component::Connectivity{node_entities});
        eleset = registry.create();
        registry.emplace<Component::ElementSetMembers>(
            eleset, Component::ElementSetMembers{{element}});
        TopologySystems::extract_topology(registry);
    }

    TopologyData& topology() {
        return *registry.ctx().get<std::unique_ptr<TopologyData>>();
    }

    NodeID id_of(entt::entity node) const {
        return registry.get<Component::NodeUid>(node).value;
    }
};

// 面片所有节点（含边中点）落在前三个角点确定的平面上
void expect_face_planar(const entt::registry& registry,
                        const contact_preprocess::TieFace& face) {
    ASSERT_GE(face.nnodes, 4);
    const auto pos = [&](int i) {
        const auto& p =
            registry.get<Component::Position>(face.nodes[static_cast<size_t>(i)]);
        return Coords{p.x, p.y, p.z};
    };
    const Coords a = pos(0);
    const Coords b = pos(1);
    const Coords c = pos(2);
    const Coords u{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const Coords v{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const Coords n{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                   u[0] * v[1] - u[1] * v[0]};
    const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    ASSERT_GT(len, kTol);  // 非退化面
    for (int i = 0; i < face.nnodes; ++i) {
        const Coords p = pos(i);
        const double d = (n[0] * (p[0] - a[0]) + n[1] * (p[1] - a[1]) +
                          n[2] * (p[2] - a[2])) /
                         len;
        EXPECT_NEAR(d, 0.0, 1e-10) << "face node " << i;
    }
}

TEST(TopologyQuadraticFaces, Hex20MidsidesFollowCornerLoop) {
    std::map<NodeID, Coords> coords;
    const auto nodes =
        make_second_order_nodes(unit_cube_corners(), kHex20Edges, 12, coords);
    ASSERT_EQ(nodes.size(), 20u);
    expect_midsides_follow_corner_loop(nodes, coords, 320, 4);
}

TEST(TopologyQuadraticFaces, Hex20WarpedMidsidesFollowCornerLoop) {
    std::map<NodeID, Coords> coords;
    const auto nodes =
        make_second_order_nodes(warped_cube_corners(), kHex20Edges, 12, coords);
    ASSERT_EQ(nodes.size(), 20u);
    expect_midsides_follow_corner_loop(nodes, coords, 320, 4);
}

TEST(TopologyQuadraticFaces, Tet10MidsidesFollowCornerLoop) {
    const std::vector<Coords> corners = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    std::map<NodeID, Coords> coords;
    const auto nodes = make_second_order_nodes(corners, kTet10Edges, 6, coords);
    ASSERT_EQ(nodes.size(), 10u);
    expect_midsides_follow_corner_loop(nodes, coords, 310, 3);
}

TEST(TopologyQuadraticFaces, LinearHexFallsBackToCornerFaces) {
    std::vector<NodeID> nodes(8);
    for (int i = 0; i < 8; ++i) nodes[static_cast<size_t>(i)] = i + 1;
    const auto corners =
        TopologySystems::get_faces_from_element(nodes, 308);
    const auto full =
        TopologySystems::get_face_nodes_quadratic(nodes, 308);
    ASSERT_EQ(full.size(), corners.size());
    for (size_t f = 0; f < full.size(); ++f) {
        EXPECT_EQ(full[f], corners[f]) << "face " << f;
    }
}

// build_tie_mortar 的取面路径：显式选择 Abaqus S5（C3D20 后面）时，返回的
// Q8 面必须全部落在后面所在平面上。
TEST(TopologyQuadraticFaces, Hex20BackFaceSelectionStaysOnPlane) {
    Hex20UnitCube cube;
    const int abaqus_s5 = 5;  // S5 = 3-4-8-7
    const auto faces = contact_preprocess::extract_exterior_faces(
        cube.registry, cube.topology(), cube.eleset, {{cube.element, abaqus_s5}},
        true);
    ASSERT_EQ(faces.size(), 1u);
    const auto& face = faces.front();
    ASSERT_EQ(face.nnodes, 8);

    std::vector<NodeID> corner_ids;
    corner_ids.reserve(4);
    for (int i = 0; i < 4; ++i) {
        corner_ids.push_back(cube.id_of(face.nodes[static_cast<size_t>(i)]));
    }
    std::sort(corner_ids.begin(), corner_ids.end());
    EXPECT_EQ(corner_ids, (std::vector<NodeID>{3, 4, 7, 8}));

    expect_face_planar(cube.registry, face);
    for (int i = 0; i < face.nnodes; ++i) {
        const auto& p =
            cube.registry.get<Component::Position>(face.nodes[static_cast<size_t>(i)]);
        EXPECT_NEAR(p.y, 1.0, kTol) << "face node " << i << " (id "
                                    << cube.id_of(face.nodes[static_cast<size_t>(i)])
                                    << ")";
    }
}

// 不选面时六个外表面都必须是平面的（背面同样覆盖）
TEST(TopologyQuadraticFaces, Hex20AllExteriorFacesArePlanar) {
    Hex20UnitCube cube;
    const auto faces = contact_preprocess::extract_exterior_faces(
        cube.registry, cube.topology(), cube.eleset, {}, true);
    ASSERT_EQ(faces.size(), 6u);
    for (size_t f = 0; f < faces.size(); ++f) {
        SCOPED_TRACE(::testing::Message() << "exterior face " << f);
        ASSERT_EQ(faces[f].nnodes, 8);
        expect_face_planar(cube.registry, faces[f]);
    }
}

}  // namespace
