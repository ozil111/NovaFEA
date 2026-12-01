// tests/element/c3d8i_stiffness_test.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// C3D8I 不可压缩模式单元核的物理性质测试。
//
// 覆盖三项与 Abaqus 公式直接对应的性质：
//   1. 畸变网格上的常应变 patch test：体积因子 j(0)/j(ξ) 使 ∫G̃ dV = 0，
//      仿射位移下 8 个积分点应变必须与解析值一致；
//   2. 刚体运动不产生应变（内部模态自由度不被刚体位移激活）；
//   3. 体积模态 ϑ={ξη, ξζ, ηζ, ξηζ} 消去近不可压缩的双线性静水压力模态：
//      u=(0.002xyz,0,0) 的兼容场 tr ε ≠ 0，增强后 tr ε = 0。
//
// 数值对照见 validation 套件 element_c3d8i_*（与 Abaqus C3D8I 同网格比较）。

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <entt/entt.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "components/mesh_components.h"
#include "element/c3d8/C3D8StiffnessMatrix.h"
#include "element/c3d8i/C3D8IStiffnessMatrix.h"

namespace {

// 各向同性线弹性 D（Voigt 行序 XX,YY,ZZ,XY,YZ,XZ，工程剪应变）
Eigen::Matrix<double, 6, 6> isotropic_D(double E, double nu) {
    const double G = E / (2.0 * (1.0 + nu));
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Zero();
    D(0, 0) = D(1, 1) = D(2, 2) = 2.0 * G + lam;
    D(0, 1) = D(0, 2) = D(1, 0) = D(1, 2) = D(2, 0) = D(2, 1) = lam;
    D(3, 3) = D(4, 4) = D(5, 5) = G;
    return D;
}

constexpr double kE = 1000.0;  // MPa
constexpr double kNu = 0.3;

// Abaqus 六面体节点参数符号（与核内 kXiNode/kEtaNode/kZetaNode 一致）
constexpr double kHexSigns[8][3] = {
    {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
    {-1, -1,  1}, {1, -1,  1}, {1, 1,  1}, {-1, 1,  1}};

// 以中心 (cx,cy,cz)、半边长 (hx,hy,hz) 生成六面体节点坐标
void box_coords(double (&out)[8][3], double cx, double cy, double cz,
                double hx, double hy, double hz) {
    for (int i = 0; i < 8; ++i) {
        out[i][0] = cx + hx * kHexSigns[i][0];
        out[i][1] = cy + hy * kHexSigns[i][1];
        out[i][2] = cz + hz * kHexSigns[i][2];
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
        auto& init = registry.emplace<Component::InitialPosition>(n);
        init.x0 = coords[i][0];
        init.y0 = coords[i][1];
        init.z0 = coords[i][2];
        nodes.push_back(n);
    }
    const entt::entity element = registry.create();
    auto& conn = registry.emplace<Component::Connectivity>(element);
    conn.nodes = std::move(nodes);
    registry.emplace<Component::ElementUid>(element, Component::ElementUid{1});
    return element;
}

// 按节点顺序写入 24 个位移分量（3 个一行）
void set_displacement(entt::registry& registry, entt::entity element,
                      const Eigen::Vector<double, 24>& u) {
    const auto& conn = registry.get<Component::Connectivity>(element);
    for (size_t i = 0; i < conn.nodes.size(); ++i) {
        auto& d = registry.emplace<Component::Displacement>(conn.nodes[i]);
        d.dx = u(3 * static_cast<Eigen::Index>(i) + 0);
        d.dy = u(3 * static_cast<Eigen::Index>(i) + 1);
        d.dz = u(3 * static_cast<Eigen::Index>(i) + 2);
    }
}

Eigen::Matrix<double, 6, 1> voigt_strain(const Eigen::Matrix3d& sym) {
    Eigen::Matrix<double, 6, 1> e;
    e << sym(0, 0), sym(1, 1), sym(2, 2),
        2.0 * sym(0, 1), 2.0 * sym(1, 2), 2.0 * sym(0, 2);
    return e;
}

}  // namespace

// -------------------------------------------------------------------
// 畸变网格常应变 patch test：仿射位移在 8 个积分点给出解析常应变
// -------------------------------------------------------------------
TEST(C3D8IStiffness, WarpedElementReproducesConstantStrain) {
    double coords[8][3];
    box_coords(coords, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5);
    // 三个角点畸变，使命中非仿射几何（积分点 Jacobian 随 ξ 变化）
    coords[1][0] += 0.12;
    coords[2][1] -= 0.09;
    coords[6][2] += 0.15;
    coords[7][0] += 0.05;
    coords[7][1] += 0.07;

    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    // u = A·x 的仿射场（A 含对称与非对称部分，后者不影响小应变）
    Eigen::Matrix3d A;
    A << 1e-3, 2e-3, 3e-3,
         4e-3, 5e-3, 6e-3,
         7e-3, 8e-3, 9e-3;
    Eigen::Vector<double, 24> u;
    for (int i = 0; i < 8; ++i) {
        const Eigen::Vector3d X(coords[i][0], coords[i][1], coords[i][2]);
        const Eigen::Vector3d d = A * X;
        u.segment<3>(3 * i) = d;
    }
    set_displacement(registry, element, u);

    const Eigen::Matrix<double, 6, 1> expected = voigt_strain(0.5 * (A + A.transpose()));

    Eigen::Matrix<double, 8, 6> stress, strain;
    double evol = 0.0;
    ASSERT_TRUE(compute_c3d8i_stress_strain_ip(
        registry, element, isotropic_D(kE, kNu), stress, strain, evol));

    for (int ip = 0; ip < 8; ++ip) {
        EXPECT_LT((strain.row(ip).transpose() - expected).cwiseAbs().maxCoeff(), 1e-14)
            << "integration point " << ip + 1;
    }

    // 常应变下内部模态不被激活的等价判据：应力 = D·ε 匀速分布
    const Eigen::Matrix<double, 6, 6> D = isotropic_D(kE, kNu);
    for (int ip = 0; ip < 8; ++ip) {
        EXPECT_LT((stress.row(ip).transpose() - D * expected).cwiseAbs().maxCoeff(), 1e-11)
            << "integration point " << ip + 1;
    }
}

// -------------------------------------------------------------------
// 刚体运动：平动 + 转动不产生应变
// -------------------------------------------------------------------
TEST(C3D8IStiffness, RigidBodyMotionHasZeroStrain) {
    double coords[8][3];
    box_coords(coords, 0.3, -0.2, 0.1, 0.4, 0.6, 0.5);
    coords[2][2] += 0.08;  // 再叠加一处畸变

    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    const Eigen::Vector3d omega(2e-3, -3e-3, 1e-3);
    const Eigen::Vector3d t(1e-3, -2e-3, 2e-3);
    Eigen::Vector<double, 24> u;
    for (int i = 0; i < 8; ++i) {
        const Eigen::Vector3d X(coords[i][0], coords[i][1], coords[i][2]);
        u.segment<3>(3 * i) = omega.cross(X) + t;
    }
    set_displacement(registry, element, u);

    Eigen::Matrix<double, 8, 6> stress, strain;
    double evol = 0.0;
    ASSERT_TRUE(compute_c3d8i_stress_strain_ip(
        registry, element, isotropic_D(kE, kNu), stress, strain, evol));
    EXPECT_LT(stress.cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT(strain.cwiseAbs().maxCoeff(), 1e-14);
}

// -------------------------------------------------------------------
// 体积模态：u=(0.002xyz,0,0) 的兼容场 tr ε ≠ 0，增强后 tr ε = 0
// -------------------------------------------------------------------
TEST(C3D8IStiffness, VolumetricModesRemoveDilatationalPattern) {
    double coords[8][3];
    box_coords(coords, 0.0, 0.0, 0.0, 1.0, 0.5, 0.75);

    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    Eigen::Vector<double, 24> u = Eigen::Vector<double, 24>::Zero();
    for (int i = 0; i < 8; ++i) {
        u(3 * i + 0) = 0.002 * coords[i][0] * coords[i][1] * coords[i][2];
    }
    set_displacement(registry, element, u);

    Eigen::Matrix<double, 8, 6> stress, strain;
    double evol = 0.0;
    ASSERT_TRUE(compute_c3d8i_stress_strain_ip(
        registry, element, isotropic_D(kE, 0.49), stress, strain, evol));

    for (int ip = 0; ip < 8; ++ip) {
        const double trace = strain(ip, 0) + strain(ip, 1) + strain(ip, 2);
        EXPECT_LT(std::abs(trace), 1e-12) << "integration point " << ip + 1;
        // 偏应变仍然保留（不是把所有分量压成零）
        EXPECT_GT(std::abs(strain(ip, 0) - strain(ip, 1)), 1e-6);
    }
}

// -------------------------------------------------------------------
// 刚度对称，且弯曲场下比 C3D8 全积分软（消除寄生剪应变）
// -------------------------------------------------------------------
TEST(C3D8IStiffness, StiffnessIsSymmetricAndSofterInBendingThanC3D8) {
    double coords[8][3];
    box_coords(coords, 4.0, 0.0, 0.0, 4.0, 0.5, 0.5);  // 8×1×1 梁

    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    const Eigen::Matrix<double, 6, 6> D = isotropic_D(kE, kNu);

    double Ke_i[24 * 24];
    compute_c3d8i_stiffness_matrix(registry, element, D, Ke_i);
    using Mat24 = Eigen::Matrix<double, 24, 24, Eigen::RowMajor>;
    const Eigen::Map<Mat24> Ki(Ke_i);

    EXPECT_LT((Ki - Ki.transpose()).cwiseAbs().maxCoeff(), 1e-9 * Ki.cwiseAbs().maxCoeff());

    double Ke_f[24 * 24];
    compute_c3d8_stiffness_matrix(registry, element, D, Ke_f);
    const Eigen::Map<Mat24> Kf(Ke_f);

    // 纯弯曲位移场 u1 = -κ·x·y（其余分量 0）
    const double kappa = 1e-4;
    Eigen::Vector<double, 24> u;
    for (int i = 0; i < 8; ++i) {
        u(3 * i + 0) = -kappa * coords[i][0] * coords[i][1];
        u(3 * i + 1) = 0.0;
        u(3 * i + 2) = 0.0;
    }
    const double energy_i = 0.5 * u.dot(Ki * u);
    const double energy_f = 0.5 * u.dot(Kf * u);
    EXPECT_GT(energy_i, 0.0);
    // 单元素弯曲场下 C3D8I 的寄生剪应变被不可压缩模式吸收，能量更低
    //（多单元梁的曲率判据见 validation 套件 element_c3d8i_bend_rect）。
    EXPECT_LT(energy_i, 0.9 * energy_f)
        << "incompatible modes must remove part of the parasitic shear of full integration";
}

// -------------------------------------------------------------------
// 几何非法（8 节点共面，体积为零）时报错并带单元编号
// -------------------------------------------------------------------
TEST(C3D8IStiffness, DegenerateElementThrows) {
    double coords[8][3];
    box_coords(coords, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5);
    for (int i = 0; i < 8; ++i) coords[i][2] = 0.0;  // 摊平成平面 -> detJ = 0

    entt::registry registry;
    const entt::entity element = make_hex(registry, coords);

    try {
        double Ke[24 * 24];
        compute_c3d8i_stiffness_matrix(registry, element, isotropic_D(kE, kNu), Ke);
        FAIL() << "expected invalid geometry to throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("C3D8I element 1"), std::string::npos);
    }
}
