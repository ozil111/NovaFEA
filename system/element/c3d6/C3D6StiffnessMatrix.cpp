// C3D6StiffnessMatrix.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "C3D6StiffnessMatrix.h"
#include "../ElementFailure.h"
#include "C3D6Geometry.h"
#include "../../../data_center/components/mesh_components.h"
#include <spdlog/spdlog.h>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

// ===================================================================
// **C3D6 楔形单元核（小应变线弹性）**
//
// 约定与 C3D8 / Tet4 核保持一致：
//   - B 矩阵 Voigt 顺序：XX, YY, ZZ, XY, YZ, XZ（工程剪应变）
//   - 物理梯度：∂N/∂x = J^{-T} · ∂N/∂(r,s,t)，J(i,j) = ∂X_i/∂ξ_j
//   - 几何非法（退化 / 负 Jacobian）抛异常并带单元编号，不静默跳过
// ===================================================================

namespace {

constexpr int kNodes = 6;
constexpr int kDofs = 18;

using namespace element::wedge6;

// -------------------------------------------------------------------
// 单个积分点处的物理梯度与 Jacobian 行列式
// -------------------------------------------------------------------
bool gradients_at_point(
    double r, double s, double t,
    const Eigen::Matrix<double, kNodes, 3>& coords,
    Eigen::Matrix<double, kNodes, 3>& dNdx,  // dNdx(A, i) = ∂N_A/∂x_i
    double& detJ
) {
    double N[kNodes], dNdr[kNodes], dNds[kNodes], dNdt[kNodes];
    shape_functions_and_derivatives(r, s, t, N, dNdr, dNds, dNdt);

    // J(i,j) = ∂X_i/∂ξ_j = Σ_A X_i^A · ∂N_A/∂ξ_j
    Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
    for (int A = 0; A < kNodes; ++A) {
        J(0, 0) += coords(A, 0) * dNdr[A];
        J(0, 1) += coords(A, 0) * dNds[A];
        J(0, 2) += coords(A, 0) * dNdt[A];
        J(1, 0) += coords(A, 1) * dNdr[A];
        J(1, 1) += coords(A, 1) * dNds[A];
        J(1, 2) += coords(A, 1) * dNdt[A];
        J(2, 0) += coords(A, 2) * dNdr[A];
        J(2, 1) += coords(A, 2) * dNds[A];
        J(2, 2) += coords(A, 2) * dNdt[A];
    }

    detJ = J.determinant();
    if (!element::geometry_check::check_jacobian(J).ok) {
        return false;  // 非有限 / 非正 / 相对奇异 Jacobian，由调用者报错
    }

    // 物理梯度 g = J^{-T} q（q 为参数梯度）
    const Eigen::Matrix3d JinvT = J.inverse().transpose();
    for (int A = 0; A < kNodes; ++A) {
        const Eigen::Vector3d q(dNdr[A], dNds[A], dNdt[A]);
        const Eigen::Vector3d g = JinvT * q;
        dNdx(A, 0) = g(0);
        dNdx(A, 1) = g(1);
        dNdx(A, 2) = g(2);
    }
    return true;
}

// -------------------------------------------------------------------
// B 矩阵（6x18），行序 XX, YY, ZZ, XY, YZ, XZ（工程剪应变）
// -------------------------------------------------------------------
void form_b_matrix(
    const Eigen::Matrix<double, kNodes, 3>& dNdx,
    Eigen::Matrix<double, 6, kDofs>& B
) {
    B.setZero();
    for (int K = 0; K < kNodes; ++K) {
        B(0, 3 * K + 0) = dNdx(K, 0);  // XX: ∂u/∂x
        B(1, 3 * K + 1) = dNdx(K, 1);  // YY: ∂v/∂y
        B(2, 3 * K + 2) = dNdx(K, 2);  // ZZ: ∂w/∂z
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
    Eigen::Matrix<double, kNodes, 3>& coords
) {
    for (size_t i = 0; i < static_cast<size_t>(kNodes); ++i) {
        const entt::entity node = connectivity.nodes[i];
        if (!registry.all_of<Component::Position>(node)) return false;
        const auto& pos = registry.get<Component::Position>(node);
        coords(static_cast<int>(i), 0) = pos.x;
        coords(static_cast<int>(i), 1) = pos.y;
        coords(static_cast<int>(i), 2) = pos.z;
    }
    return true;
}

// 报错信息带单元编号（与 C3D8 的 t09 约定一致）
[[noreturn]] void throw_invalid_geometry(int eid, int ip, double detJ) {
    throw std::runtime_error(
        "C3D6 element " + std::to_string(eid) + ": invalid geometry at integration point " +
        std::to_string(ip + 1) + " (detJ = " + std::to_string(detJ) +
        "). Element is degenerate or has a non-positive Jacobian; analysis aborted.");
}

}  // namespace

// -------------------------------------------------------------------
// **主函数：C3D6 刚度矩阵（raw 缓冲区版本，零堆分配）**
// -------------------------------------------------------------------
void compute_c3d6_stiffness_matrix(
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
    if (connectivity.nodes.size() != static_cast<size_t>(kNodes)) {
        throw std::runtime_error("C3D6 element must have exactly 6 nodes");
    }

    int eid = -1;
    if (registry.all_of<Component::ElementUid>(element_entity)) {
        eid = registry.get<Component::ElementUid>(element_entity).value;
    }

    // 2. 参考构型坐标
    Eigen::Matrix<double, kNodes, 3> coords;
    if (!gather_reference_coords(registry, connectivity, coords)) {
        throw std::runtime_error("C3D6 element " + std::to_string(eid) +
                                 ": node missing Position component");
    }
    {
        std::array<double, 18> raw{};
        for (int a = 0; a < 6; ++a)
            for (int c = 0; c < 3; ++c) raw[static_cast<size_t>(3 * a + c)] = coords(a, c);
        const auto check = element::geometry_check::check_element(
            element::wedge6::geometry_spec(), raw.data());
        if (!check.ok) {
            const auto failure = element::make_geometry_failure(check, element::Configuration::Reference);
            throw std::runtime_error(
                "C3D6 element " + std::to_string(eid) + ": invalid geometry: " +
                element::describe_failure(failure));
        }
    }

    // 3. 两个积分点：三角形重心 × t = ∓1/√3（IP1 对应 t<0，IP2 对应 t>0，
    //    与 Abaqus 楔形单元积分点编号一致）
    const double kT[2] = {-kGauss, kGauss};

    Eigen::Matrix<double, kDofs, kDofs, Eigen::RowMajor> Ke;
    Ke.setZero();
    Eigen::Matrix<double, 6, kDofs> B;
    Eigen::Matrix<double, 6, kDofs> DB;
    Eigen::Matrix<double, kNodes, 3> dNdx;

    for (int ip = 0; ip < 2; ++ip) {
        double detJ = 0.0;
        if (!gradients_at_point(kCentroid, kCentroid, kT[ip], coords, dNdx, detJ)) {
            throw_invalid_geometry(eid, ip, detJ);
        }
        form_b_matrix(dNdx, B);
        DB.noalias() = D * B;
        Ke.noalias() += B.transpose() * DB * (kWeight * detJ);
    }

    std::memcpy(Ke_output, Ke.data(), kDofs * kDofs * sizeof(double));
}

// -------------------------------------------------------------------
// **后处理：2 个积分点的应力 / 应变 + 单元体积**
// -------------------------------------------------------------------
bool compute_c3d6_stress_strain_ip(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Matrix<double, 2, 6>& stress,
    Eigen::Matrix<double, 2, 6>& strain,
    double& evol
) {
    stress.setZero();
    strain.setZero();
    evol = 0.0;

    if (!registry.all_of<Component::Connectivity>(element_entity))
        return false;
    const auto& connectivity = registry.get<Component::Connectivity>(element_entity);
    if (connectivity.nodes.size() != static_cast<size_t>(kNodes))
        return false;

    int eid = -1;
    if (registry.all_of<Component::ElementUid>(element_entity)) {
        eid = registry.get<Component::ElementUid>(element_entity).value;
    }

    Eigen::Matrix<double, kNodes, 3> coords;
    if (!gather_reference_coords(registry, connectivity, coords))
        return false;

    // 单元节点位移（当前位移场）
    Eigen::Vector<double, kDofs> u_elem = Eigen::Vector<double, kDofs>::Zero();
    for (size_t i = 0; i < static_cast<size_t>(kNodes); ++i) {
        const entt::entity node = connectivity.nodes[i];
        if (registry.all_of<Component::Displacement>(node)) {
            const auto& disp = registry.get<Component::Displacement>(node);
            const Eigen::Index base = 3 * static_cast<Eigen::Index>(i);
            u_elem(base + 0) = disp.dx;
            u_elem(base + 1) = disp.dy;
            u_elem(base + 2) = disp.dz;
        }
    }

    // 与刚度核相同的积分点：IP1 对应 t<0，IP2 对应 t>0
    const double kT[2] = {-kGauss, kGauss};

    Eigen::Matrix<double, kNodes, 3> dNdx;
    Eigen::Matrix<double, 6, kDofs> B;
    for (int ip = 0; ip < 2; ++ip) {
        double detJ = 0.0;
        if (!gradients_at_point(kCentroid, kCentroid, kT[ip], coords, dNdx, detJ)) {
            throw_invalid_geometry(eid, ip, detJ);
        }
        evol += kWeight * detJ;

        form_b_matrix(dNdx, B);
        Eigen::Vector<double, 6> strain_ip = B * u_elem;
        strain.row(ip) = strain_ip.transpose();
        stress.row(ip) = (D * strain_ip).transpose();
    }

    return true;
}
