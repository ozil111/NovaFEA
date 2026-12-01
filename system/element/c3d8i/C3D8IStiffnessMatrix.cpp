// C3D8IStiffnessMatrix.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "C3D8IStiffnessMatrix.h"
#include "../../../data_center/components/mesh_components.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

// ===================================================================
// **C3D8I 不可压缩模式单元核（几何线性）**
//
// 公式来源：Abaqus Theory "Continuum elements with incompatible modes"，
// 几何线性一节：
//   Ḡ = ∂u/∂x + G̃
//   G̃(ξ) = α_i·[j(0)/j(ξ)]·ξ_i·t⁻¹ + β_j·[j(0)/j(ξ)]·ϑ_j·I
//   t   = ∂x/∂ξ|ξ=0（单元中心 Jacobian），j(ξ) = det(∂x/∂ξ)
//   ϑ   = {ξη, ξζ, ηζ, ξηζ}（消除近不可压缩时的双线性静水压力模态）
// 13 个内部自由度：α 为 3×3（每个参数方向 3 个分量），β 为 4 个标量。
// 体积因子 j(0)/j(ξ) 保证 ∫G̃ dV ≡ 0，畸变网格上的常应变 patch test
// 精确通过（与 solver_simdroid Hex8I 的 ct = detJc/detJ 同源）。
//
// 约定与 C3D8 核一致：
//   - 节点参数坐标（Abaqus 六面体节点编号）：
//     ξ_i  = [-1, 1, 1,-1,-1, 1, 1,-1]
//     η_i  = [-1,-1, 1, 1,-1,-1, 1, 1]
//     ζ_i  = [-1,-1,-1,-1, 1, 1, 1, 1]
//   - B 矩阵 Voigt 顺序：XX, YY, ZZ, XY, YZ, XZ（工程剪应变）
//   - 积分点编号顺序与 Abaqus 一致（ζ 外层、η 中层、ξ 内层）
// ===================================================================

namespace {

// 节点参数坐标（与 C3D8 / C3D8R 核一致）
constexpr double kXiNode[8]   = {-1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0};
constexpr double kEtaNode[8]  = {-1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0};
constexpr double kZetaNode[8] = {-1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0};

// 2×2×2 高斯点（权重恒为 1，积分号含于 detJ）
constexpr double kGauss = 0.57735026918962576451;  // 1/√3
constexpr double kGpXi[8]   = {-kGauss,  kGauss, -kGauss,  kGauss,
                               -kGauss,  kGauss, -kGauss,  kGauss};
constexpr double kGpEta[8]  = {-kGauss, -kGauss,  kGauss,  kGauss,
                               -kGauss, -kGauss,  kGauss,  kGauss};
constexpr double kGpZeta[8] = {-kGauss, -kGauss, -kGauss, -kGauss,
                                kGauss,  kGauss,  kGauss,  kGauss};

// detJ 奇异性判定与 C3D8 核一致：非有限 / 非正 / 相对 Hadamard 上界过小
constexpr double kMinRelDetJ = 1.0e-12;

using Mat24  = Eigen::Matrix<double, 24, 24>;
using Mat24x13 = Eigen::Matrix<double, 24, 13>;
using Mat13  = Eigen::Matrix<double, 13, 13>;
using Mat6x24 = Eigen::Matrix<double, 6, 24>;
using Mat6x13 = Eigen::Matrix<double, 6, 13>;

// -------------------------------------------------------------------
// 形函数导数 ∂N_A/∂ξ, ∂N_A/∂η, ∂N_A/∂ζ（8 个节点）
// -------------------------------------------------------------------
void shape_derivatives(
    double xi, double eta, double zeta,
    double (&dNdxi)[8], double (&dNdeta)[8], double (&dNdzeta)[8]
) {
    for (int A = 0; A < 8; ++A) {
        const double xi_A   = kXiNode[A];
        const double eta_A  = kEtaNode[A];
        const double zeta_A = kZetaNode[A];
        dNdxi[A]   = 0.125 * xi_A   * (1.0 + eta  * eta_A)  * (1.0 + zeta * zeta_A);
        dNdeta[A]  = 0.125 * eta_A  * (1.0 + xi   * xi_A)   * (1.0 + zeta * zeta_A);
        dNdzeta[A] = 0.125 * zeta_A * (1.0 + xi   * xi_A)   * (1.0 + eta  * eta_A);
    }
}

// -------------------------------------------------------------------
// 单元中心 Jacobian t = ∂x/∂ξ|ξ=0（用于不可压缩模式梯度）
// -------------------------------------------------------------------
bool center_jacobian(
    const Eigen::Matrix<double, 8, 3>& coords,
    Eigen::Matrix3d& t,
    double& det_t
) {
    double dNdxi[8], dNdeta[8], dNdzeta[8];
    shape_derivatives(0.0, 0.0, 0.0, dNdxi, dNdeta, dNdzeta);

    t.setZero();
    for (int A = 0; A < 8; ++A) {
        t(0, 0) += coords(A, 0) * dNdxi[A];
        t(0, 1) += coords(A, 0) * dNdeta[A];
        t(0, 2) += coords(A, 0) * dNdzeta[A];
        t(1, 0) += coords(A, 1) * dNdxi[A];
        t(1, 1) += coords(A, 1) * dNdeta[A];
        t(1, 2) += coords(A, 1) * dNdzeta[A];
        t(2, 0) += coords(A, 2) * dNdxi[A];
        t(2, 1) += coords(A, 2) * dNdeta[A];
        t(2, 2) += coords(A, 2) * dNdzeta[A];
    }
    det_t = t.determinant();
    if (!std::isfinite(det_t) || det_t <= 0.0) return false;
    const double hadamard = t.col(0).norm() * t.col(1).norm() * t.col(2).norm();
    if (det_t < kMinRelDetJ * hadamard) return false;
    return true;
}

// -------------------------------------------------------------------
// 单个积分点处的 Jacobian、物理梯度与行列式
// 物理梯度：∂N/∂x = J^{-T}·∂N/∂ξ（dNdx(A,i) = ∂N_A/∂x_i）
// -------------------------------------------------------------------
bool gradients_at_point(
    double xi, double eta, double zeta,
    const Eigen::Matrix<double, 8, 3>& coords,
    Eigen::Matrix<double, 8, 3>& dNdx,
    double& detJ
) {
    double dNdxi[8], dNdeta[8], dNdzeta[8];
    shape_derivatives(xi, eta, zeta, dNdxi, dNdeta, dNdzeta);

    Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
    for (int A = 0; A < 8; ++A) {
        J(0, 0) += coords(A, 0) * dNdxi[A];
        J(0, 1) += coords(A, 0) * dNdeta[A];
        J(0, 2) += coords(A, 0) * dNdzeta[A];
        J(1, 0) += coords(A, 1) * dNdxi[A];
        J(1, 1) += coords(A, 1) * dNdeta[A];
        J(1, 2) += coords(A, 1) * dNdzeta[A];
        J(2, 0) += coords(A, 2) * dNdxi[A];
        J(2, 1) += coords(A, 2) * dNdeta[A];
        J(2, 2) += coords(A, 2) * dNdzeta[A];
    }

    detJ = J.determinant();
    if (!std::isfinite(detJ) || detJ <= 0.0) return false;
    const double hadamard = J.col(0).norm() * J.col(1).norm() * J.col(2).norm();
    if (detJ < kMinRelDetJ * hadamard) return false;

    const Eigen::Matrix3d JinvT = J.inverse().transpose();
    for (int A = 0; A < 8; ++A) {
        const Eigen::Vector3d q(dNdxi[A], dNdeta[A], dNdzeta[A]);
        const Eigen::Vector3d g = JinvT * q;
        dNdx(A, 0) = g(0);
        dNdx(A, 1) = g(1);
        dNdx(A, 2) = g(2);
    }
    return true;
}

// -------------------------------------------------------------------
// 常规应变-位移矩阵 B_u（6×24），工程剪应变
// 行序：0->XX, 1->YY, 2->ZZ, 3->XY, 4->YZ, 5->XZ
// -------------------------------------------------------------------
void form_b_matrix(const Eigen::Matrix<double, 8, 3>& dNdx, Mat6x24& B) {
    B.setZero();
    for (int K = 0; K < 8; ++K) {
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
// 不可压缩模式应变矩阵 B_q = [B_α (6×9), B_β (6×4)]
//
// 主模态（列 3·i+m：参数方向 i、位移分量 m）：
//   G̃_mj = ξ_i·(t⁻¹)_ij·[j(0)/j(ξ)]·α_{i,m}
// 体积模态（列 9+l）：ε_11 = ε_22 = ε_33 = ϑ_l·[j(0)/j(ξ)]
// -------------------------------------------------------------------
void form_enhanced_matrices(
    double xi, double eta, double zeta,
    const Eigen::Matrix3d& t_inv,
    double j0_over_j,
    Mat6x13& Bq
) {
    Bq.setZero();
    const double par[3] = {xi, eta, zeta};
    for (int i = 0; i < 3; ++i) {
        // g_j = ξ_i·(t⁻¹)_ij·j(0)/j(ξ)
        const Eigen::Vector3d g = j0_over_j * par[i] * t_inv.row(i).transpose();
        for (int m = 0; m < 3; ++m) {
            const int col = 3 * i + m;
            Bq(m, col) += g(m);
            if (m == 1) Bq(3, col) += g(0);  // γ_12: ∂u_2/∂x_1
            if (m == 0) Bq(3, col) += g(1);  // γ_12: ∂u_1/∂x_2
            if (m == 2) Bq(4, col) += g(1);  // γ_23: ∂u_3/∂x_2
            if (m == 1) Bq(4, col) += g(2);  // γ_23: ∂u_2/∂x_3
            if (m == 2) Bq(5, col) += g(0);  // γ_13: ∂u_3/∂x_1
            if (m == 0) Bq(5, col) += g(2);  // γ_13: ∂u_1/∂x_3
        }
    }
    const double theta[4] = {xi * eta, xi * zeta, eta * zeta, xi * eta * zeta};
    for (int l = 0; l < 4; ++l) {
        const double value = j0_over_j * theta[l];
        Bq(0, 9 + l) = value;
        Bq(1, 9 + l) = value;
        Bq(2, 9 + l) = value;
    }
}

// -------------------------------------------------------------------
// 收集单元节点坐标（小应变参考构型：InitialPosition 优先，回退 Position）
// -------------------------------------------------------------------
bool gather_reference_coords(
    const entt::registry& registry,
    const Component::Connectivity& connectivity,
    Eigen::Matrix<double, 8, 3>& coords
) {
    for (size_t i = 0; i < 8; ++i) {
        const entt::entity node = connectivity.nodes[i];
        if (registry.all_of<Component::InitialPosition>(node)) {
            const auto& pos = registry.get<Component::InitialPosition>(node);
            coords(i, 0) = pos.x0;
            coords(i, 1) = pos.y0;
            coords(i, 2) = pos.z0;
        } else {
            if (!registry.all_of<Component::Position>(node)) return false;
            const auto& pos = registry.get<Component::Position>(node);
            coords(i, 0) = pos.x;
            coords(i, 1) = pos.y;
            coords(i, 2) = pos.z;
        }
    }
    return true;
}

[[noreturn]] void throw_invalid_geometry(int eid, int ip, double detJ) {
    if (ip < 0) {
        throw std::runtime_error(
            "C3D8I element " + std::to_string(eid) +
            ": invalid geometry at the element center (detJ = " + std::to_string(detJ) +
            "). Element is degenerate or has a non-positive Jacobian; analysis aborted.");
    }
    throw std::runtime_error(
        "C3D8I element " + std::to_string(eid) + ": invalid geometry at integration point " +
        std::to_string(ip + 1) + " (detJ = " + std::to_string(detJ) +
        "). Element is degenerate or has a non-positive Jacobian; analysis aborted.");
}

// -------------------------------------------------------------------
// 单元几何缓存：中心 Jacobian 与 8 个积分点的梯度 / detJ
// -------------------------------------------------------------------
struct GeometryCache {
    Eigen::Matrix3d t_inv = Eigen::Matrix3d::Zero();
    double det_t = 0.0;
    Eigen::Matrix<double, 8, 3> dNdx[8];
    double detJ[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double volume = 0.0;
};

bool build_geometry(const Eigen::Matrix<double, 8, 3>& coords, int eid, GeometryCache& geo) {
    Eigen::Matrix3d t = Eigen::Matrix3d::Zero();
    if (!center_jacobian(coords, t, geo.det_t)) {
        throw_invalid_geometry(eid, -1, geo.det_t);
    }
    geo.t_inv = t.inverse();
    geo.volume = 0.0;
    for (int ip = 0; ip < 8; ++ip) {
        double detJ = 0.0;
        if (!gradients_at_point(kGpXi[ip], kGpEta[ip], kGpZeta[ip], coords, geo.dNdx[ip], detJ)) {
            throw_invalid_geometry(eid, ip, detJ);
        }
        geo.detJ[ip] = detJ;
        geo.volume += detJ;
    }
    return true;
}

// -------------------------------------------------------------------
// 组装 Kuu / Kuq / Kqq（6×37 的 B 分块累加）
// -------------------------------------------------------------------
void assemble_blocks(
    const GeometryCache& geo,
    const Eigen::Matrix<double, 6, 6>& D,
    Mat24& Kuu,
    Mat24x13& Kuq,
    Mat13& Kqq
) {
    Kuu.setZero();
    Kuq.setZero();
    Kqq.setZero();

    Mat6x24 Bu;
    Mat6x13 Bq;
    Eigen::Matrix<double, 6, 24> DBu;
    Eigen::Matrix<double, 6, 13> DBq;

    for (int ip = 0; ip < 8; ++ip) {
        form_b_matrix(geo.dNdx[ip], Bu);
        form_enhanced_matrices(kGpXi[ip], kGpEta[ip], kGpZeta[ip], geo.t_inv,
                               geo.det_t / geo.detJ[ip], Bq);

        DBu.noalias() = D * Bu;
        DBq.noalias() = D * Bq;

        const double w = geo.detJ[ip];
        Kuu.noalias() += Bu.transpose() * DBu * w;
        Kuq.noalias() += Bu.transpose() * DBq * w;
        Kqq.noalias() += Bq.transpose() * DBq * w;
    }
}

// 检查与单元组件（供两个入口复用）
bool check_and_gather(
    const entt::registry& registry,
    entt::entity element_entity,
    Eigen::Matrix<double, 8, 3>& coords,
    int& eid
) {
    if (!registry.all_of<Component::Connectivity>(element_entity)) return false;
    const auto& connectivity = registry.get<Component::Connectivity>(element_entity);
    if (connectivity.nodes.size() != 8) return false;
    eid = registry.all_of<Component::ElementUid>(element_entity)
              ? registry.get<Component::ElementUid>(element_entity).value
              : -1;
    return gather_reference_coords(registry, connectivity, coords);
}

} // namespace

// -------------------------------------------------------------------
// **主函数：C3D8I 凝聚刚度矩阵（raw 缓冲区版本）**
// -------------------------------------------------------------------
void compute_c3d8i_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    double* Ke_output
) {
    Eigen::Matrix<double, 8, 3> coords;
    int eid = -1;
    if (!check_and_gather(registry, element_entity, coords, eid)) {
        throw std::runtime_error(
            "C3D8I element " + std::to_string(eid) +
            ": missing Connectivity (8 nodes) or node Position/InitialPosition component");
    }

    GeometryCache geo;
    build_geometry(coords, eid, geo);

    Mat24 Kuu;
    Mat24x13 Kuq;
    Mat13 Kqq;
    assemble_blocks(geo, D, Kuu, Kuq, Kqq);

    // 静力凝聚：K* = K_uu - K_uq·K_qq⁻¹·K_qu
    Eigen::LDLT<Mat13> ldlt(Kqq);
    if (ldlt.info() != Eigen::Success) {
        throw std::runtime_error("C3D8I element " + std::to_string(eid) +
                                 ": incompatible-mode stiffness is singular; analysis aborted.");
    }
    const Eigen::Matrix<double, 13, 24> Kqq_inv_Kqu = ldlt.solve(Kuq.transpose());
    Mat24 Ke = Kuu - Kuq * Kqq_inv_Kqu;

    std::memcpy(Ke_output, Ke.data(), 24 * 24 * sizeof(double));
}

// -------------------------------------------------------------------
// 后处理：8 个积分点的应力 / 应变 + 单元体积
// -------------------------------------------------------------------
bool compute_c3d8i_stress_strain_ip(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Matrix<double, 8, 6>& stress,
    Eigen::Matrix<double, 8, 6>& strain,
    double& evol
) {
    stress.setZero();
    strain.setZero();
    evol = 0.0;

    Eigen::Matrix<double, 8, 3> coords;
    int eid = -1;
    if (!check_and_gather(registry, element_entity, coords, eid)) return false;

    const auto& connectivity = registry.get<Component::Connectivity>(element_entity);
    Eigen::Vector<double, 24> u_elem;
    for (size_t i = 0; i < 8; ++i) {
        const entt::entity node = connectivity.nodes[i];
        double dx = 0.0, dy = 0.0, dz = 0.0;
        if (registry.all_of<Component::Displacement>(node)) {
            const auto& disp = registry.get<Component::Displacement>(node);
            dx = disp.dx;
            dy = disp.dy;
            dz = disp.dz;
        }
        u_elem(3 * i + 0) = dx;
        u_elem(3 * i + 1) = dy;
        u_elem(3 * i + 2) = dz;
    }

    GeometryCache geo;
    build_geometry(coords, eid, geo);
    evol = geo.volume;

    Mat24 Kuu;
    Mat24x13 Kuq;
    Mat13 Kqq;
    assemble_blocks(geo, D, Kuu, Kuq, Kqq);

    // 内部模态回代：q = -K_qq⁻¹·K_qu·u
    Eigen::LDLT<Mat13> ldlt(Kqq);
    if (ldlt.info() != Eigen::Success) {
        throw std::runtime_error("C3D8I element " + std::to_string(eid) +
                                 ": incompatible-mode stiffness is singular during stress recovery");
    }
    const Eigen::Matrix<double, 13, 1> q = ldlt.solve(-(Kuq.transpose() * u_elem));

    Mat6x24 Bu;
    Mat6x13 Bq;
    for (int ip = 0; ip < 8; ++ip) {
        form_b_matrix(geo.dNdx[ip], Bu);
        form_enhanced_matrices(kGpXi[ip], kGpEta[ip], kGpZeta[ip], geo.t_inv,
                               geo.det_t / geo.detJ[ip], Bq);
        const Eigen::Matrix<double, 6, 1> strain_ip = Bu * u_elem + Bq * q;
        strain.row(ip) = strain_ip.transpose();
        stress.row(ip) = (D * strain_ip).transpose();
    }
    return true;
}
