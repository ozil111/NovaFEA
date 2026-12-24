// tests/element/c3d8_stiffness_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// C3D8 全积分单元核几何校验单元测试。
//
// 重点回归：detJ 奇异性判定必须使用几何相对准则（相对 Hadamard 上界
// ‖J₀‖‖J₁‖‖J₂‖ 的比值，量纲为一），而不是绝对阈值——detJ 具有长度³
// 量纲，绝对阈值会把边长 ~1e-5 的正常小单元误判为退化，且判定结果
// 随坐标单位换算改变。
//
// 退化 / 负 Jacobian 用例坐标与 t09 回归算例一致
// （test_case/tools/gen_c3d8_element_cases.py）。

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <entt/entt.hpp>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "components/mesh_components.h"
#include "element/c3d8/C3D8StiffnessMatrix.h"
#include "element/c3d8r/C3D8RStiffnessMatrix.h"

namespace {

// 各向同性线弹性 D（Voigt 行序 XX,YY,ZZ,XY,YZ,XZ，工程剪应变），
// 与 compute_isotropic_D（system/material/mat1/isotropic_D_gen.cpp）一致。
Eigen::Matrix<double, 6, 6> isotropic_D(double E, double nu) {
    const double G = E / (2.0 * (1.0 + nu));
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Zero();
    D(0, 0) = D(1, 1) = D(2, 2) = 2.0 * G + lam;
    D(0, 1) = D(0, 2) = D(1, 0) = D(1, 2) = D(2, 0) = D(2, 1) = lam;
    D(3, 3) = D(4, 4) = D(5, 5) = G;
    return D;
}

constexpr double kE = 210.0e3;  // MPa 单位制
constexpr double kNu = 0.3;

// Abaqus 六面体节点参数符号（与核内 kXiNode/kEtaNode/kZetaNode 一致）
constexpr double kHexSigns[8][3] = {
    {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
    {-1, -1,  1}, {1, -1,  1}, {1, 1,  1}, {-1, 1,  1}};

// 生成边长 L 的未扭曲正立方体节点坐标（中心平移 (ox,oy,oz)），
// 可叠加 x += k·y 的线性剪切：
//   J = (L/2)·[[1, k, 0], [0, 1, 0], [0, 0, 1]]
//   detJ = (L/2)³（与 k 无关），列范数乘积 = (L/2)³·√(1+k²)，
//   Hadamard 比值 = 1/√(1+k²)（量纲无关，对 L 缩放不变）。
void cube_coords(double L, double (&out)[8][3], double k = 0.0,
                 double ox = 0.0, double oy = 0.0, double oz = 0.0) {
    for (int i = 0; i < 8; ++i) {
        out[i][0] = ox + 0.5 * L * (kHexSigns[i][0] + k * kHexSigns[i][1]);
        out[i][1] = oy + 0.5 * L * kHexSigns[i][1];
        out[i][2] = oz + 0.5 * L * kHexSigns[i][2];
    }
}

// 用给定坐标创建单元（8 个节点实体 + Connectivity + ElementUid）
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
    auto& conn = registry.emplace<Component::Connectivity>(element);
    conn.nodes = std::move(nodes);
    registry.emplace<Component::ElementUid>(element, Component::ElementUid{1});
    return element;
}

double max_abs(const Eigen::Matrix<double, 24, 24, Eigen::RowMajor>& K) {
    return K.cwiseAbs().maxCoeff();
}

}  // namespace

// -------------------------------------------------------------------
// 微小但形状完美的单元必须被接受
// -------------------------------------------------------------------
TEST(C3D8StiffnessGeometry, TinyUndistortedCubeIsAccepted) {
    // 边长 1e-5：每个高斯点 detJ = (5e-6)³ = 1.25e-16，
    // 旧绝对阈值 1e-14 会误判为退化
    double coords[8][3];
    cube_coords(1.0e-5, coords);
    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    double Ke[24 * 24];
    EXPECT_NO_THROW(
        compute_c3d8_stiffness_matrix(registry, element, isotropic_D(kE, kNu), Ke));

    // 后处理路径同样通过，单元体积 = L³
    Eigen::Matrix<double, 8, 6> stress, strain;
    double evol = 0.0;
    EXPECT_TRUE(compute_c3d8_stress_strain_ip(
        registry, element, isotropic_D(kE, kNu), stress, strain, evol));
    EXPECT_NEAR(evol, 1.0e-15, 1.0e-15 * 1.0e-9);
}

// -------------------------------------------------------------------
// 刚度随单元尺寸线性缩放（小应变线弹性下 Ke ∝ L），且与单位换算无关
// -------------------------------------------------------------------
TEST(C3D8StiffnessGeometry, StiffnessScalesLinearlyWithElementSize) {
    double tiny[8][3], unit[8][3];
    cube_coords(1.0e-5, tiny);
    cube_coords(1.0, unit);
    entt::registry reg_tiny, reg_unit;
    const entt::entity e_tiny = make_hex(reg_tiny, tiny);
    const entt::entity e_unit = make_hex(reg_unit, unit);

    double Ke_tiny[24 * 24], Ke_unit[24 * 24];
    compute_c3d8_stiffness_matrix(reg_tiny, e_tiny, isotropic_D(kE, kNu), Ke_tiny);
    compute_c3d8_stiffness_matrix(reg_unit, e_unit, isotropic_D(kE, kNu), Ke_unit);

    Eigen::Map<Eigen::Matrix<double, 24, 24, Eigen::RowMajor>> K_tiny(Ke_tiny);
    Eigen::Map<Eigen::Matrix<double, 24, 24, Eigen::RowMajor>> K_unit(Ke_unit);
    const double scale = 1.0e-5;
    EXPECT_TRUE(K_tiny.isApprox(scale * K_unit, 1.0e-9))
        << "Ke(L) should equal L * Ke(1) for a uniformly scaled element";
}

// -------------------------------------------------------------------
// 平移不变性：远离原点的单元与原点处单元刚度一致（浮点精度内）
// -------------------------------------------------------------------
TEST(C3D8StiffnessGeometry, TranslatedCubeGivesSameStiffness) {
    double base[8][3], shifted[8][3];
    cube_coords(1.0, base);
    cube_coords(1.0, shifted, 0.0, 1.0e6, -2.0e6, 3.0e6);
    entt::registry reg_base, reg_shift;
    const entt::entity e_base = make_hex(reg_base, base);
    const entt::entity e_shift = make_hex(reg_shift, shifted);

    double Ke_base[24 * 24], Ke_shift[24 * 24];
    compute_c3d8_stiffness_matrix(reg_base, e_base, isotropic_D(kE, kNu), Ke_base);
    compute_c3d8_stiffness_matrix(reg_shift, e_shift, isotropic_D(kE, kNu), Ke_shift);

    Eigen::Map<Eigen::Matrix<double, 24, 24, Eigen::RowMajor>> K_base(Ke_base);
    Eigen::Map<Eigen::Matrix<double, 24, 24, Eigen::RowMajor>> K_shift(Ke_shift);
    const double ref = max_abs(K_base);
    EXPECT_GT(ref, 0.0);
    EXPECT_LT((K_shift - K_base).cwiseAbs().maxCoeff(), ref * 1.0e-8);
}

// -------------------------------------------------------------------
// 轻度剪切的单元（Jacobian 列向量非正交但 detJ 正常）被接受
// -------------------------------------------------------------------
TEST(C3D8StiffnessGeometry, MildlyShearedCubeIsAccepted) {
    double coords[8][3];
    cube_coords(1.0, coords, /*k=*/1.0);  // 45° 剪切，Hadamard 比值 1/√2
    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    double Ke[24 * 24];
    EXPECT_NO_THROW(
        compute_c3d8_stiffness_matrix(registry, element, isotropic_D(kE, kNu), Ke));
}

// -------------------------------------------------------------------
// detJ 为正但 Jacobian 列向量近共线（近奇异映射）必须被拒绝。
// k=1e13 剪切：detJ = 1/8 > 0（旧绝对阈值检不出），Hadamard 比值
// ≈ 1e-13 < 1e-12（相对准则检出）
// -------------------------------------------------------------------
TEST(C3D8StiffnessGeometry, NearlyCollinearJacobianIsRejected) {
    double coords[8][3];
    cube_coords(1.0, coords, /*k=*/1.0e13);
    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    double Ke[24 * 24];
    EXPECT_THROW(
        compute_c3d8_stiffness_matrix(registry, element, isotropic_D(kE, kNu), Ke),
        std::runtime_error);
}

// -------------------------------------------------------------------
// 退化单元（节点重合，t09 DEGENERATE）仍被拒绝：detJ ≡ 0
// -------------------------------------------------------------------
TEST(C3D8StiffnessGeometry, DegenerateCollapsedElementIsRejected) {
    double coords[8][3] = {
        {0, 0, 0}, {0, 0, 0}, {0, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {0, 0, 1}, {0, 1, 1}, {0, 1, 1}};
    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    double Ke[24 * 24];
    EXPECT_THROW(
        compute_c3d8_stiffness_matrix(registry, element, isotropic_D(kE, kNu), Ke),
        std::runtime_error);
}

// -------------------------------------------------------------------
// 负 Jacobian（t09 NEG_J_CONN 的 η 节点对交换）仍被拒绝：detJ < 0
// -------------------------------------------------------------------
TEST(C3D8StiffnessGeometry, NegativeJacobianIsRejected) {
    double cube[8][3];
    cube_coords(1.0, cube);
    // NEG_J_CONN = (1,4,3,2,5,8,7,6)：连接顺序交换每个参数面内的 η 节点对
    static constexpr int kNegJPerm[8] = {0, 3, 2, 1, 4, 7, 6, 5};
    double coords[8][3];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 3; ++j) coords[i][j] = cube[kNegJPerm[i]][j];
    }
    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    double Ke[24 * 24];
    EXPECT_THROW(
        compute_c3d8_stiffness_matrix(registry, element, isotropic_D(kE, kNu), Ke),
        std::runtime_error);
}

// -------------------------------------------------------------------
// C3D8R: 公式护栏改为相对特征长度后，边长 1e-7 的微小单元仍被接受
// （物理体积 1e-21、中心 detJ 1.25e-22，旧绝对阈值 1e-20 会误拒）
// -------------------------------------------------------------------
TEST(C3D8RStiffnessGeometry, TinyUndistortedCubeIsAcceptedByRelativeFormulaGuard) {
    double small_coords[8][3];
    cube_coords(1.0e-7, small_coords);
    double unit_coords[8][3];
    cube_coords(1.0, unit_coords);

    entt::registry small_registry;
    const entt::entity small_element = make_hex(small_registry, small_coords);
    entt::registry unit_registry;
    const entt::entity unit_element = make_hex(unit_registry, unit_coords);

    Eigen::Matrix<double, 24, 24, Eigen::RowMajor> k_small;
    Eigen::Matrix<double, 24, 24, Eigen::RowMajor> k_unit;
    const auto D = isotropic_D(kE, kNu);
    ASSERT_NO_THROW(compute_c3d8r_stiffness_matrix(
        small_registry, small_element, D, k_small.data()));
    ASSERT_NO_THROW(compute_c3d8r_stiffness_matrix(
        unit_registry, unit_element, D, k_unit.data()));
    EXPECT_TRUE(k_small.allFinite());
    EXPECT_LE((k_small - 1.0e-7 * k_unit).cwiseAbs().maxCoeff(),
              1.0e-9 * max_abs(k_small));

    Eigen::Vector<double, 6> stress_small;
    Eigen::Vector<double, 6> strain_small;
    double evol_small = 0.0;
    EXPECT_TRUE(compute_c3d8r_stress_strain(
        small_registry, small_element, D, stress_small, strain_small, &evol_small));
    EXPECT_NEAR(evol_small, 8.0 * std::pow(0.5e-7, 3), 1.0e-15 * evol_small);
}
