// Tet10StiffnessMatrix.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */

#include "Tet10StiffnessMatrix.h"
#include "../ElementFailure.h"
#include "Tet10Geometry.h"
#include "components/mesh_components.h"
#include <spdlog/spdlog.h>
#include <array>
#include <cmath>
#include <cstring>
#include <string>

// ===================================================================
// **C3D10 二阶四面体单元核（线弹性小变形）**
//
// 参考模板：C3D8 全积分核（C3D8StiffnessMatrix.cpp）的等参框架
// （参数梯度 -> Jacobian -> 物理梯度 -> B 矩阵 -> 高斯积分），
// 但 Tet10 为标准二次四面体，无 B-bar / 选择性缩减积分。
//
// 约定（与其余单元核保持一致）：
//   - 节点编号（Abaqus C3D10 / VTK_QUADRATIC_TETRA）：
//     1..4 角点；5=mid(1,2), 6=mid(2,3), 7=mid(1,3),
//     8=mid(1,4), 9=mid(2,4), 10=mid(3,4)
//   - 体积坐标 L1..L4（ΣLi = 1），参数坐标 (ξ,η,ζ) = (L2,L3,L4)，
//     L1 = 1-ξ-η-ζ；参数域（单位四面体）体积 = 1/6
//   - B 矩阵 Voigt 顺序：XX, YY, ZZ, XY, YZ, XZ（工程剪）
//   - 4 点高斯积分：每个积分点一个体积坐标取 b、其余取 a，
//     权重 w = 1/24（参数域体积 1/6 均分到 4 点）；
//     对二次单元刚度（BᵀDB 为二次多项式）精确积分
// ===================================================================

namespace {

using namespace element::tet10;

// -------------------------------------------------------------------
// 单个积分点处的物理梯度与 Jacobian 行列式
// (ξ,η,ζ) = (L2,L3,L4)，链式法则：∂N/∂ξ = -∂N/∂L1 + ∂N/∂L2 等
// 物理梯度：∂N/∂x = J^{-T} · ∂N/∂ξ
// -------------------------------------------------------------------
bool gradients_at_point(
    const double (&L)[4],
    const Eigen::Matrix<double, 10, 3>& coords,
    Eigen::Matrix<double, 10, 3>& dNdx,
    double& detJ
) {
    double dNdL[10][4];
    shape_derivatives_L(L, dNdL);

    // 链式法则到参数坐标 (ξ,η,ζ) = (L2,L3,L4)
    double dNdx_[10][3];
    for (int A = 0; A < 10; ++A) {
        dNdx_[A][0] = -dNdL[A][0] + dNdL[A][1];  // ∂N/∂ξ
        dNdx_[A][1] = -dNdL[A][0] + dNdL[A][2];  // ∂N/∂η
        dNdx_[A][2] = -dNdL[A][0] + dNdL[A][3];  // ∂N/∂ζ
    }

    // J(i,j) = ∂X_i/∂ξ_j = Σ_A X_i^A · ∂N_A/∂ξ_j
    Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
    for (int A = 0; A < 10; ++A) {
        J(0, 0) += coords(A, 0) * dNdx_[A][0];
        J(0, 1) += coords(A, 0) * dNdx_[A][1];
        J(0, 2) += coords(A, 0) * dNdx_[A][2];
        J(1, 0) += coords(A, 1) * dNdx_[A][0];
        J(1, 1) += coords(A, 1) * dNdx_[A][1];
        J(1, 2) += coords(A, 1) * dNdx_[A][2];
        J(2, 0) += coords(A, 2) * dNdx_[A][0];
        J(2, 1) += coords(A, 2) * dNdx_[A][1];
        J(2, 2) += coords(A, 2) * dNdx_[A][2];
    }

    detJ = J.determinant();
    if (!element::geometry_check::check_jacobian(J).ok) {
        return false;  // 非有限 / 非正 / 相对奇异 Jacobian，由调用者报错
    }

    // 物理梯度 g = J^{-T} q（q 为参数梯度）
    const Eigen::Matrix3d JinvT = J.inverse().transpose();
    for (int A = 0; A < 10; ++A) {
        const Eigen::Vector3d q(dNdx_[A][0], dNdx_[A][1], dNdx_[A][2]);
        const Eigen::Vector3d g = JinvT * q;
        dNdx(A, 0) = g(0);
        dNdx(A, 1) = g(1);
        dNdx(A, 2) = g(2);
    }
    return true;
}

// -------------------------------------------------------------------
// 组装 B 矩阵（6x30，标准小应变，无 B-bar）
// 行序：0->XX, 1->YY, 2->ZZ, 3->XY, 4->YZ, 5->XZ
// -------------------------------------------------------------------
void form_b_matrix(
    const Eigen::Matrix<double, 10, 3>& dNdx,
    Eigen::Matrix<double, 6, 30>& B
) {
    B.setZero();
    for (int K = 0; K < 10; ++K) {
        B(0, 3 * K + 0) = dNdx(K, 0);
        B(1, 3 * K + 1) = dNdx(K, 1);
        B(2, 3 * K + 2) = dNdx(K, 2);
        B(3, 3 * K + 0) = dNdx(K, 1);  // XY: ∂u/∂y
        B(3, 3 * K + 1) = dNdx(K, 0);  // XY: ∂v/∂x
        B(4, 3 * K + 1) = dNdx(K, 2);  // YZ: ∂v/∂z
        B(4, 3 * K + 2) = dNdx(K, 1);  // YZ: ∂w/∂y
        B(5, 3 * K + 0) = dNdx(K, 2);  // XZ: ∂u/∂z
        B(5, 3 * K + 2) = dNdx(K, 0);  // XZ: ∂w/∂x
    }
}

// -------------------------------------------------------------------
// 收集单元节点坐标（小应变参考构型：Position 即参考构形，求解器不写它）
// -------------------------------------------------------------------
bool gather_reference_coords(
    const entt::registry& registry,
    const Component::Connectivity& connectivity,
    Eigen::Matrix<double, 10, 3>& coords
) {
    for (size_t i = 0; i < 10; ++i) {
        const entt::entity node = connectivity.nodes[i];
        if (!registry.all_of<Component::Position>(node))
            return false;
        const auto& pos = registry.get<Component::Position>(node);
        coords(static_cast<Eigen::Index>(i), 0) = pos.x;
        coords(static_cast<Eigen::Index>(i), 1) = pos.y;
        coords(static_cast<Eigen::Index>(i), 2) = pos.z;
    }
    return true;
}

// 报错信息带单元编号（与 C3D8 核同约定：明确失败并报告单元编号）
[[noreturn]] void throw_invalid_geometry(int eid, int ip, double detJ) {
    throw std::runtime_error(
        "C3D10 element " + std::to_string(eid) + ": invalid geometry at integration point " +
        std::to_string(ip + 1) + " (detJ = " + std::to_string(detJ) +
        "). Element is degenerate or has a non-positive Jacobian; analysis aborted.");
}

} // namespace

// -------------------------------------------------------------------
// **主函数：Tet10 刚度矩阵（raw 缓冲区版本）**
// -------------------------------------------------------------------
void compute_tet10_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    double* Ke_output
) {
    // 1. 组件检查
    if (!registry.all_of<Component::Connectivity>(element_entity)) {
        throw std::runtime_error("Element entity missing Connectivity component");
    }
    const auto& connectivity = registry.get<Component::Connectivity>(element_entity);
    if (connectivity.nodes.size() != 10) {
        throw std::runtime_error("C3D10 element must have exactly 10 nodes");
    }

    int eid = -1;
    if (registry.all_of<Component::ElementUid>(element_entity)) {
        eid = registry.get<Component::ElementUid>(element_entity).value;
    }

    // 2. 参考构型坐标
    Eigen::Matrix<double, 10, 3> coords;
    if (!gather_reference_coords(registry, connectivity, coords)) {
        throw std::runtime_error("C3D10 element " + std::to_string(eid) +
                                 ": node missing Position component");
    }
    {
        std::array<double, 30> raw{};
        for (int a = 0; a < 10; ++a)
            for (int c = 0; c < 3; ++c) raw[static_cast<size_t>(3 * a + c)] = coords(a, c);
        const auto check = element::geometry_check::check_element(
            element::tet10::geometry_spec(), raw.data());
        if (!check.ok) {
            const auto failure = element::make_geometry_failure(check, element::Configuration::Reference);
            throw std::runtime_error(
                "C3D10 element " + std::to_string(eid) + ": invalid geometry: " +
                element::describe_failure(failure));
        }
    }

    // 3. 4 点高斯积分：Ke = Σ w·detJ·Bᵀ·D·B
    Eigen::Matrix<double, 30, 30, Eigen::RowMajor> Ke;
    Ke.setZero();
    Eigen::Matrix<double, 10, 3> dNdx;
    Eigen::Matrix<double, 6, 30> B;
    Eigen::Matrix<double, 6, 30> DB;

    for (int ip = 0; ip < 4; ++ip) {
        double detJ = 0.0;
        if (!gradients_at_point(kGaussL[ip], coords, dNdx, detJ)) {
            throw_invalid_geometry(eid, ip, detJ);
        }
        form_b_matrix(dNdx, B);
        DB.noalias() = D * B;
        Ke.noalias() += B.transpose() * DB * (kGaussWeight * detJ);
    }

    std::memcpy(Ke_output, Ke.data(), 30 * 30 * sizeof(double));
}

// -------------------------------------------------------------------
// 后处理：4 个积分点的应力 / 应变 + 单元体积
// -------------------------------------------------------------------
bool compute_tet10_stress_strain_ip(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Matrix<double, 4, 6>& stress,
    Eigen::Matrix<double, 4, 6>& strain,
    double& evol
) {
    stress.setZero();
    strain.setZero();
    evol = 0.0;

    if (!registry.all_of<Component::Connectivity>(element_entity))
        return false;
    const auto& connectivity = registry.get<Component::Connectivity>(element_entity);
    if (connectivity.nodes.size() != 10)
        return false;

    int eid = -1;
    if (registry.all_of<Component::ElementUid>(element_entity)) {
        eid = registry.get<Component::ElementUid>(element_entity).value;
    }

    Eigen::Matrix<double, 10, 3> coords;
    if (!gather_reference_coords(registry, connectivity, coords))
        return false;

    // 单元节点位移（当前位移场）
    Eigen::Vector<double, 30> u_elem = Eigen::Vector<double, 30>::Zero();
    for (size_t i = 0; i < 10; ++i) {
        const entt::entity node = connectivity.nodes[i];
        if (registry.all_of<Component::Displacement>(node)) {
            const auto& disp = registry.get<Component::Displacement>(node);
            u_elem(3 * static_cast<Eigen::Index>(i) + 0) = disp.dx;
            u_elem(3 * static_cast<Eigen::Index>(i) + 1) = disp.dy;
            u_elem(3 * static_cast<Eigen::Index>(i) + 2) = disp.dz;
        }
    }

    Eigen::Matrix<double, 10, 3> dNdx;
    Eigen::Matrix<double, 6, 30> B;
    for (int ip = 0; ip < 4; ++ip) {
        double detJ = 0.0;
        if (!gradients_at_point(kGaussL[ip], coords, dNdx, detJ)) {
            throw_invalid_geometry(eid, ip, detJ);
        }
        evol += kGaussWeight * detJ;

        form_b_matrix(dNdx, B);
        Eigen::Vector<double, 6> strain_ip = B * u_elem;
        strain.row(ip) = strain_ip.transpose();
        stress.row(ip) = (D * strain_ip).transpose();
    }

    return true;
}
