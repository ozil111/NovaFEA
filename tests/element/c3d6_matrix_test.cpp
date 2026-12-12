// tests/element/c3d6_matrix_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// C3D6 单元刚度与集中质量的矩阵级验证。
//
// 取值点：实际参与装配的算子 —— 刚度走 AssemblySystem::compute_element_stiffness_dispatcher
// （与 assemble_stiffness 同一条分发路径），质量走 MassSystem::compute_lumped_mass
// （模态与显式求解器使用的同一个入口）。不直接调用任何 C3D6 专用核函数，
// 因此内核实现后本测试自动覆盖真实装配行为。
//
// 参考值：Abaqus/Standard R2019x 对同一无约束单单元模型运行
//   *MATRIX GENERATE, STIFFNESS, MASS
//   *MATRIX OUTPUT, STIFFNESS, MASS, FORMAT=MATRIX INPUT
// 得到的 <case>_STIF1.mtx / <case>_MASS1.mtx（随本测试纳入版本控制）。
// .mtx 只存上三角且省略精确零元，读取时按对称重建并补零；
// 两个参考矩阵秩均为 11，第 7 个零模态也保留在矩阵参考中。
//
// 设计来自 Obsidian 2026-12-09「C3D6 线弹性小变形 TDD」。

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <entt/entt.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "DataContext.h"
#include "TopologyData.h"
#include "assemble/AssemblySystem.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "components/property_components.h"
#include "element/FormulationRegistry.h"
#include "mass/MassSystem.h"
#include "material/mat1/LinearElasticMatrixSystem.h"
#include "prepare/PrepareAnalysis.h"

namespace {

constexpr double kE = 1000.0;      // MPa
constexpr double kNu = 0.3;
constexpr double kRho = 7.85e-9;   // tonne/mm^3
constexpr int kNodes = 6;
constexpr int kDofs = 18;

// 规则楔形：底面 (0,0,0)-(2,0,0)-(0,1,0)，顶面沿 z 平移 1.5 mm。
constexpr double kRegular[kNodes][3] = {
    {0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
    {0.0, 0.0, 1.5}, {2.0, 0.0, 1.5}, {0.0, 1.0, 1.5}};

// 畸变楔形：同一底面，顶面 (0.15,-0.10,1.30)-(2.25,0.15,1.75)-(-0.20,1.15,1.40)。
constexpr double kDistorted[kNodes][3] = {
    {0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
    {0.15, -0.10, 1.30}, {2.25, 0.15, 1.75}, {-0.20, 1.15, 1.40}};

/// 本测试文件所在目录（tests/element）下的案例参考目录。
std::filesystem::path case_dir(const std::string& name) {
    return std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() /
           "test_case" / "implicit" / "element" / "c3d6" / name;
}

/// 读取 Abaqus MATRIX INPUT 格式：每行 `行节点,行自由度, 列节点,列自由度, 值`。
/// 文件只含上三角且省略精确零元，因此按对称重建，未出现的条目保持 0。
Eigen::MatrixXd read_matrix_input(const std::filesystem::path& path) {
    std::ifstream stream(path);
    if (!stream.is_open()) {
        throw std::runtime_error("cannot open matrix reference: " + path.string());
    }
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDofs, kDofs);
    std::string line;
    int entries = 0;
    while (std::getline(stream, line)) {
        if (line.empty() || line[0] == '*') continue;
        std::stringstream fields(line);
        std::string token;
        std::vector<std::string> parts;
        while (std::getline(fields, token, ',')) parts.push_back(token);
        if (parts.size() < 5) continue;
        const int row = (std::stoi(parts[0]) - 1) * 3 + (std::stoi(parts[1]) - 1);
        const int col = (std::stoi(parts[2]) - 1) * 3 + (std::stoi(parts[3]) - 1);
        if (row < 0 || row >= kDofs || col < 0 || col >= kDofs) {
            throw std::runtime_error("matrix reference index out of range: " + path.string());
        }
        const double value = std::stod(parts[4]);
        matrix(row, col) = value;
        matrix(col, row) = value;
        ++entries;
    }
    if (entries == 0) {
        throw std::runtime_error("matrix reference has no entries: " + path.string());
    }
    return matrix;
}

/// 一个无约束 C3D6 单元（标签 101，节点 1-6），绑定线弹性材料。
/// 装配与质量入口只消费已准备的离散问题，因此使用前必须先 prepare。
struct WedgeFixture {
    DataContext data;
    entt::entity element = entt::null;
};

WedgeFixture make_wedge(const double (&coords)[kNodes][3]) {
    WedgeFixture fixture;
    auto& registry = fixture.data.registry;

    std::vector<entt::entity> nodes;
    nodes.reserve(kNodes);
    for (int i = 0; i < kNodes; ++i) {
        const entt::entity node = registry.create();
        registry.emplace<Component::Position>(node, coords[i][0], coords[i][1], coords[i][2]);
        registry.emplace<Component::NodeUid>(node, i + 1);
        nodes.push_back(node);
    }

    const entt::entity element = registry.create();
    registry.emplace<Component::ElementUid>(element, 101);
    registry.emplace<Component::ElementType>(element, 306);
    registry.emplace<Component::Connectivity>(element).nodes = nodes;
    registry.emplace<Component::ElementFormulation>(
        element, Component::ElementFormulation{"C3D6", 2, "tests/element/c3d6_matrix_test.cpp"});
    fixture.element = element;

    const entt::entity material = registry.create();
    registry.emplace<Component::MaterialID>(material, 1);
    registry.emplace<Component::MaterialModel>(
        material, Component::MaterialModel{"IsotropicElastic"});
    registry.emplace<Component::LinearElasticParams>(
        material, Component::LinearElasticParams{kRho, kE, kNu});
    compute_single_linear_elastic_matrix(registry, material);

    auto topology = std::make_unique<TopologyData>();
    topology->element_uid_to_material_map.assign(102, entt::null);
    topology->element_uid_to_material_map[101] = material;
    registry.ctx().emplace<std::unique_ptr<TopologyData>>(std::move(topology));

    return fixture;
}

/// 经装配分发器取单元刚度（与 assemble_stiffness 同一条路径）。
Eigen::MatrixXd element_stiffness(entt::registry& registry, entt::entity element) {
    std::vector<double> buffer(
        static_cast<std::size_t>(AssemblySystem::MAX_ELEMENT_DOFS) * AssemblySystem::MAX_ELEMENT_DOFS,
        0.0);
    int element_dofs = 0;
    EXPECT_TRUE(AssemblySystem::compute_element_stiffness_dispatcher(
        registry, element, buffer.data(), element_dofs));
    EXPECT_EQ(element_dofs, kDofs);
    Eigen::MatrixXd ke(kDofs, kDofs);
    for (int i = 0; i < kDofs; ++i) {
        for (int j = 0; j < kDofs; ++j) {
            ke(i, j) = buffer[static_cast<std::size_t>(i * kDofs + j)];
        }
    }
    return ke;
}

/// 6 个刚体位移模式（3 平动 + 3 转动），按节点顺序排列。
Eigen::MatrixXd rigid_body_modes(const double (&coords)[kNodes][3]) {
    Eigen::MatrixXd q = Eigen::MatrixXd::Zero(kDofs, 6);
    // 平动：全体节点沿同一方向的单位位移（刚体平动，不是只平移单个节点）
    for (int n = 0; n < kNodes; ++n) {
        for (int d = 0; d < 3; ++d) q(3 * n + d, d) = 1.0;
    }
    const Eigen::Vector3d omega[3] = {
        Eigen::Vector3d(1.0, 0.0, 0.0),
        Eigen::Vector3d(0.0, 1.0, 0.0),
        Eigen::Vector3d(0.0, 0.0, 1.0)};
    for (int n = 0; n < kNodes; ++n) {
        const Eigen::Vector3d x(coords[n][0], coords[n][1], coords[n][2]);
        for (int k = 0; k < 3; ++k) {
            q.block<3, 1>(3 * n, 3 + k) = omega[k].cross(x);
        }
    }
    return q;
}

/// 按 ‖Kref‖2 归一化的秩：|λ| 超过阈值的特征值个数。
int numerical_rank(const Eigen::MatrixXd& matrix, double reference_norm2) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(matrix);
    const Eigen::VectorXd eigenvalues = solver.eigenvalues();
    int rank = 0;
    for (int i = 0; i < eigenvalues.size(); ++i) {
        if (std::abs(eigenvalues(i)) > 1e-10 * reference_norm2) ++rank;
    }
    return rank;
}

/// 刚度与质量同时对照 Abaqus 矩阵参考的公共检查。
void expect_matches_abaqus(const std::string& name, const double (&coords)[kNodes][3]) {
    WedgeFixture fixture = make_wedge(coords);
    const prepare::Result prepared =
        prepare::prepare(fixture.data, formulation::AnalysisKind::LinearStatic);
    ASSERT_TRUE(prepared.ok) << (prepared.errors.empty() ? "" : prepared.errors.front());

    const Eigen::MatrixXd k_ref = read_matrix_input(case_dir(name) / (name + "_STIF1.mtx"));
    const Eigen::MatrixXd m_ref = read_matrix_input(case_dir(name) / (name + "_MASS1.mtx"));
    const double k_ref_norm2 = k_ref.norm();

    // 参考矩阵自身必须对称，且秩为 11（第 7 个零模态保留在参考中）。
    EXPECT_LT((k_ref - k_ref.transpose()).cwiseAbs().maxCoeff(), 1e-12 * k_ref_norm2);
    EXPECT_EQ(numerical_rank(k_ref, k_ref_norm2), 11) << name;

    const Eigen::MatrixXd ke = element_stiffness(fixture.data.registry, fixture.element);

    // K 对称，且与 Abaqus 参考的相对 Frobenius 误差 <= 1e-10。
    EXPECT_LT((ke - ke.transpose()).cwiseAbs().maxCoeff(), 1e-10 * ke.cwiseAbs().maxCoeff());
    const double rel_frobenius = (ke - k_ref).norm() / k_ref.norm();
    EXPECT_LE(rel_frobenius, 1e-10) << name;

    // 6 个刚体位移满足 Kq ≈ 0（按 ‖Kref‖2 归一化）。
    const Eigen::MatrixXd q = rigid_body_modes(coords);
    const Eigen::MatrixXd residual = ke * q;
    for (int k = 0; k < 6; ++k) {
        EXPECT_LT(residual.col(k).norm() / k_ref_norm2, 1e-10)
            << name << " rigid mode " << k;
    }

    // 集中质量：每节点三个平动对角项相同，节点质量之和为 rho*V。
    MassSystem::compute_lumped_mass(fixture.data.registry);
    const auto& connectivity =
        fixture.data.registry.get<Component::Connectivity>(fixture.element);
    ASSERT_EQ(connectivity.nodes.size(), static_cast<std::size_t>(kNodes));

    double max_reference_nodal_mass = 0.0;
    double total_reference = 0.0;
    for (int n = 0; n < kNodes; ++n) {
        const double reference = m_ref(3 * n, 3 * n);
        max_reference_nodal_mass = std::max(max_reference_nodal_mass, reference);
        total_reference += reference;
    }
    ASSERT_GT(max_reference_nodal_mass, 0.0);

    double total_actual = 0.0;
    for (int n = 0; n < kNodes; ++n) {
        const entt::entity node = connectivity.nodes[static_cast<std::size_t>(n)];
        ASSERT_TRUE(fixture.data.registry.all_of<Component::Mass>(node)) << "node " << n + 1;
        const double actual = fixture.data.registry.get<Component::Mass>(node).value;
        const double reference = m_ref(3 * n, 3 * n);
        EXPECT_NEAR(actual, reference, 1e-10 * std::abs(reference) + 1e-20)
            << name << " node " << n + 1;
        // 三个平动对角项相同。
        EXPECT_NEAR(m_ref(3 * n, 3 * n), m_ref(3 * n + 1, 3 * n + 1), 1e-20);
        EXPECT_NEAR(m_ref(3 * n, 3 * n), m_ref(3 * n + 2, 3 * n + 2), 1e-20);
        total_actual += actual;
    }
    // 节点质量之和为 rho*V（与参考总量一致）。
    EXPECT_NEAR(total_actual, total_reference, 1e-10 * total_reference) << name;
}

}  // namespace

// 规则楔形：刚度与质量对照 Abaqus 矩阵参考。
TEST(C3D6Matrix, RegularWedgeMatchesAbaqusStiffnessAndMass) {
    expect_matches_abaqus("c3d6_matrix_regular", kRegular);
}

// 畸变楔形：各节点质量不等，可检出"均分总质量"的错误实现。
TEST(C3D6Matrix, DistortedWedgeMatchesAbaqusStiffnessAndMass) {
    expect_matches_abaqus("c3d6_matrix_distorted", kDistorted);
}

// 畸变楔形的参考节点质量确实互不相等，否则上例无法检出均分实现。
TEST(C3D6Matrix, DistortedReferenceMassesAreNotUniform) {
    const Eigen::MatrixXd m_ref =
        read_matrix_input(case_dir("c3d6_matrix_distorted") / "c3d6_matrix_distorted_MASS1.mtx");
    double max_deviation = 0.0;
    const double uniform = m_ref(0, 0);
    for (int n = 0; n < kNodes; ++n) {
        max_deviation = std::max(max_deviation, std::abs(m_ref(3 * n, 3 * n) - uniform) / uniform);
    }
    EXPECT_GT(max_deviation, 1e-3)
        << "distorted reference masses must differ from a uniform split";
}
