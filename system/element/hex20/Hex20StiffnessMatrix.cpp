// Hex20StiffnessMatrix.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */

#include "Hex20StiffnessMatrix.h"
#include "../../../data_center/components/mesh_components.h"
#include <spdlog/spdlog.h>
#include <cmath>
#include <cstring>
#include <string>

// ===================================================================
// **C3D20 二阶六面体单元核（线弹性小变形）**
//
// 参考模板：Tet10 核（Tet10StiffnessMatrix.cpp）的等参框架
// （参数梯度 -> Jacobian -> 物理梯度 -> B 矩阵 -> 高斯积分），
// C3D20 为标准二阶 Serendipity 六面体，无 B-bar / 选择性缩减积分。
//
// 约定（与其余单元核保持一致）：
//   - 节点编号（Abaqus C3D20 / VTK_QUADRATIC_HEXAHEDRON）：
//     1..8 角点（与 C3D8 相同）；边中点 9..20：
//     9=mid(1,2), 10=mid(2,3), 11=mid(3,4), 12=mid(4,1),
//     13=mid(5,6), 14=mid(6,7), 15=mid(7,8), 16=mid(8,5),
//     17=mid(1,5), 18=mid(2,6), 19=mid(3,7), 20=mid(4,8)
//   - 节点参数坐标 ∈ {-1,0,1}³：角点全 ±1，边中点恰有一个 0
//     （Serendipity 空间，无内部节点/面节点）
//   - B 矩阵 Voigt 顺序：XX, YY, ZZ, XY, YZ, XZ（工程剪）
//   - 3×3×3 高斯积分：每方向点 ±√(3/5)、0，权重 5/9、8/9、5/9；
//     积分点编号顺序沿用 C3D8 核已对拍验证的 ζ 外层、η 中层、
//     ξ 内层循环（IP 顺序与 Abaqus C3D20 输出的对应关系待对拍确认）
// ===================================================================

namespace {

// 节点参数坐标（0 基，Abaqus 1..20 顺序）
constexpr double kNodeXi[20] = {
    -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0,   // 角点 1..8
     0.0,  1.0,  0.0, -1.0,  0.0,  1.0,  0.0, -1.0,   // 边中点 9..16
    -1.0,  1.0,  1.0, -1.0,                           // 边中点 17..20
};
constexpr double kNodeEta[20] = {
    -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0,   // 角点 1..8
    -1.0,  0.0,  1.0,  0.0, -1.0,  0.0,  1.0,  0.0,   // 边中点 9..16
    -1.0, -1.0,  1.0,  1.0,                           // 边中点 17..20
};
constexpr double kNodeZeta[20] = {
    -1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0,   // 角点 1..8
    -1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0,   // 边中点 9..16
     0.0,  0.0,  0.0,  0.0,                           // 边中点 17..20
};

// 3 点高斯（每方向）：点 ±√(3/5)、0，权重 5/9、8/9、5/9
constexpr double kGaussP = 0.77459666924148337704;  // √(3/5)
constexpr double kGaussPt[3]  = {-kGaussP, 0.0, kGaussP};
constexpr double kGaussWt[3]  = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

// detJ 奇异性判定（与 C3D8 / C3D10 核同一几何相对准则）：
//   - 非有限 / 非正 detJ：负连接顺序 detJ < 0，节点重合 detJ ≡ 0；
//   - 相对奇异性：detJ < kMinRelDetJ · ‖J₀‖·‖J₁‖·‖J₂‖（Hadamard 上界），
//     无量纲、对坐标单位换算不变。
constexpr double kMinRelDetJ = 1.0e-12;

// -------------------------------------------------------------------
// 形函数导数 ∂N/∂ξ, ∂N/∂η, ∂N/∂ζ（20 个节点）
// 角点: N = 1/8·u1·u2·u3·L（u1,u2,u3,L 均为参数坐标的函数）
//   ∂N/∂ξ = 1/8·a·u2·u3·(L+u1)，其余方向轮换
// 边中点: 自由坐标方向 ∂N/∂s_j = 1/4·(-2s_j)·(1+s_k k₀)(1+s_l l₀)，
//   固定坐标方向 ∂N/∂s_k = 1/4·k₀·(1-s_j²)(1+s_l l₀)
// -------------------------------------------------------------------
void shape_derivatives(
    double xi, double eta, double zeta,
    double (&dNdxi)[20], double (&dNdeta)[20], double (&dNdzeta)[20]
) {
    for (int A = 0; A < 20; ++A) {
        const double a = kNodeXi[A];
        const double b = kNodeEta[A];
        const double c = kNodeZeta[A];
        if (a != 0.0 && b != 0.0 && c != 0.0) {
            const double u1 = 1.0 + xi * a;
            const double u2 = 1.0 + eta * b;
            const double u3 = 1.0 + zeta * c;
            const double L = xi * a + eta * b + zeta * c - 2.0;
            dNdxi[A]   = 0.125 * a * u2 * u3 * (L + u1);
            dNdeta[A]  = 0.125 * b * u1 * u3 * (L + u2);
            dNdzeta[A] = 0.125 * c * u1 * u2 * (L + u3);
        } else if (a == 0.0) {
            dNdxi[A]   = 0.25 * (-2.0 * xi) * (1.0 + eta * b) * (1.0 + zeta * c);
            dNdeta[A]  = 0.25 * (1.0 - xi * xi) * b * (1.0 + zeta * c);
            dNdzeta[A] = 0.25 * (1.0 - xi * xi) * (1.0 + eta * b) * c;
        } else if (b == 0.0) {
            dNdxi[A]   = 0.25 * a * (1.0 - eta * eta) * (1.0 + zeta * c);
            dNdeta[A]  = 0.25 * (1.0 + xi * a) * (-2.0 * eta) * (1.0 + zeta * c);
            dNdzeta[A] = 0.25 * (1.0 + xi * a) * (1.0 - eta * eta) * c;
        } else {
            dNdxi[A]   = 0.25 * a * (1.0 + eta * b) * (1.0 - zeta * zeta);
            dNdeta[A]  = 0.25 * (1.0 + xi * a) * b * (1.0 - zeta * zeta);
            dNdzeta[A] = 0.25 * (1.0 + xi * a) * (1.0 + eta * b) * (-2.0 * zeta);
        }
    }
}

// -------------------------------------------------------------------
// 单个积分点处的物理梯度与 Jacobian 行列式
// 物理梯度：∂N/∂x = J^{-T} · ∂N/∂ξ
// -------------------------------------------------------------------
bool gradients_at_point(
    double xi, double eta, double zeta,
    const Eigen::Matrix<double, 20, 3>& coords,
    Eigen::Matrix<double, 20, 3>& dNdx,  // dNdx(A, i) = ∂N_A/∂x_i
    double& detJ
) {
    double dNdxi[20], dNdeta[20], dNdzeta[20];
    shape_derivatives(xi, eta, zeta, dNdxi, dNdeta, dNdzeta);

    // J(i,j) = ∂X_i/∂ξ_j = Σ_A X_i^A · ∂N_A/∂ξ_j
    Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
    for (int A = 0; A < 20; ++A) {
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
    if (!std::isfinite(detJ) || detJ <= 0.0) {
        return false;  // 非有限 / 非正 Jacobian，由调用者报错
    }
    // 相对奇异性兜底数值噪声：detJ 相对 Hadamard 上界（列范数乘积）过小。
    // 注：hadamard = 0 时必有 detJ = 0，已被上面的非正检查拦截。
    const double hadamard = J.col(0).norm() * J.col(1).norm() * J.col(2).norm();
    if (detJ < kMinRelDetJ * hadamard) {
        return false;  // 近奇异 Jacobian（相对意义下），由调用者报错
    }

    // 物理梯度 g = J^{-T} q（q 为参数梯度）
    const Eigen::Matrix3d JinvT = J.inverse().transpose();
    for (int A = 0; A < 20; ++A) {
        const Eigen::Vector3d q(dNdxi[A], dNdeta[A], dNdzeta[A]);
        const Eigen::Vector3d g = JinvT * q;
        dNdx(A, 0) = g(0);
        dNdx(A, 1) = g(1);
        dNdx(A, 2) = g(2);
    }
    return true;
}

// -------------------------------------------------------------------
// 组装标准小应变 B 矩阵（6x60，无 B-bar）
// 行序：0->XX, 1->YY, 2->ZZ, 3->XY, 4->YZ, 5->XZ
// -------------------------------------------------------------------
void form_b_matrix(
    const Eigen::Matrix<double, 20, 3>& dNdx,
    Eigen::Matrix<double, 6, 60>& B
) {
    B.setZero();
    for (int K = 0; K < 20; ++K) {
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
// 收集单元节点坐标（小应变参考构型：InitialPosition 优先，回退 Position）
// -------------------------------------------------------------------
bool gather_reference_coords(
    const entt::registry& registry,
    const Component::Connectivity& connectivity,
    Eigen::Matrix<double, 20, 3>& coords
) {
    for (size_t i = 0; i < 20; ++i) {
        const entt::entity node = connectivity.nodes[i];
        if (registry.all_of<Component::InitialPosition>(node)) {
            const auto& pos = registry.get<Component::InitialPosition>(node);
            coords(static_cast<Eigen::Index>(i), 0) = pos.x0;
            coords(static_cast<Eigen::Index>(i), 1) = pos.y0;
            coords(static_cast<Eigen::Index>(i), 2) = pos.z0;
        } else {
            if (!registry.all_of<Component::Position>(node))
                return false;
            const auto& pos = registry.get<Component::Position>(node);
            coords(static_cast<Eigen::Index>(i), 0) = pos.x;
            coords(static_cast<Eigen::Index>(i), 1) = pos.y;
            coords(static_cast<Eigen::Index>(i), 2) = pos.z;
        }
    }
    return true;
}

// 报错信息带单元编号（与 C3D8 / C3D10 核同约定：明确失败并报告单元编号）
[[noreturn]] void throw_invalid_geometry(int eid, int ip, double detJ) {
    throw std::runtime_error(
        "C3D20 element " + std::to_string(eid) + ": invalid geometry at integration point " +
        std::to_string(ip + 1) + " (detJ = " + std::to_string(detJ) +
        "). Element is degenerate or has a non-positive Jacobian; analysis aborted.");
}

} // namespace

// -------------------------------------------------------------------
// **主函数：Hex20 刚度矩阵（raw 缓冲区版本）**
// -------------------------------------------------------------------
void compute_hex20_stiffness_matrix(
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
    if (connectivity.nodes.size() != 20) {
        throw std::runtime_error("C3D20 element must have exactly 20 nodes");
    }

    int eid = -1;
    if (registry.all_of<Component::ElementUid>(element_entity)) {
        eid = registry.get<Component::ElementUid>(element_entity).value;
    }

    // 2. 参考构型坐标
    Eigen::Matrix<double, 20, 3> coords;
    if (!gather_reference_coords(registry, connectivity, coords)) {
        throw std::runtime_error("C3D20 element " + std::to_string(eid) +
                                 ": node missing Position/InitialPosition component");
    }

    // 3. 3×3×3 高斯积分（ζ 外层、η 中层、ξ 内层循环）：Ke = Σ w·detJ·Bᵀ·D·B
    Eigen::Matrix<double, 60, 60, Eigen::RowMajor> Ke;
    Ke.setZero();
    Eigen::Matrix<double, 20, 3> dNdx;
    Eigen::Matrix<double, 6, 60> B;
    Eigen::Matrix<double, 6, 60> DB;

    for (int iz = 0; iz < 3; ++iz) {
        for (int iy = 0; iy < 3; ++iy) {
            for (int ix = 0; ix < 3; ++ix) {
                const int ip = iz * 9 + iy * 3 + ix;
                const double weight = kGaussWt[iz] * kGaussWt[iy] * kGaussWt[ix];
                double detJ = 0.0;
                if (!gradients_at_point(kGaussPt[ix], kGaussPt[iy], kGaussPt[iz],
                                        coords, dNdx, detJ)) {
                    throw_invalid_geometry(eid, ip, detJ);
                }
                form_b_matrix(dNdx, B);
                DB.noalias() = D * B;
                Ke.noalias() += B.transpose() * DB * (weight * detJ);
            }
        }
    }

    std::memcpy(Ke_output, Ke.data(), 60 * 60 * sizeof(double));
}

// -------------------------------------------------------------------
// 后处理：27 个积分点的应力 / 应变 + 单元体积
// -------------------------------------------------------------------
bool compute_hex20_stress_strain_ip(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Matrix<double, 27, 6>& stress,
    Eigen::Matrix<double, 27, 6>& strain,
    double& evol
) {
    stress.setZero();
    strain.setZero();
    evol = 0.0;

    if (!registry.all_of<Component::Connectivity>(element_entity))
        return false;
    const auto& connectivity = registry.get<Component::Connectivity>(element_entity);
    if (connectivity.nodes.size() != 20)
        return false;

    int eid = -1;
    if (registry.all_of<Component::ElementUid>(element_entity)) {
        eid = registry.get<Component::ElementUid>(element_entity).value;
    }

    Eigen::Matrix<double, 20, 3> coords;
    if (!gather_reference_coords(registry, connectivity, coords))
        return false;

    // 单元节点位移（当前位移场）
    Eigen::Vector<double, 60> u_elem = Eigen::Vector<double, 60>::Zero();
    for (size_t i = 0; i < 20; ++i) {
        const entt::entity node = connectivity.nodes[i];
        if (registry.all_of<Component::Displacement>(node)) {
            const auto& disp = registry.get<Component::Displacement>(node);
            u_elem(3 * static_cast<Eigen::Index>(i) + 0) = disp.dx;
            u_elem(3 * static_cast<Eigen::Index>(i) + 1) = disp.dy;
            u_elem(3 * static_cast<Eigen::Index>(i) + 2) = disp.dz;
        }
    }

    Eigen::Matrix<double, 20, 3> dNdx;
    Eigen::Matrix<double, 6, 60> B;
    for (int iz = 0; iz < 3; ++iz) {
        for (int iy = 0; iy < 3; ++iy) {
            for (int ix = 0; ix < 3; ++ix) {
                const int ip = iz * 9 + iy * 3 + ix;
                double detJ = 0.0;
                if (!gradients_at_point(kGaussPt[ix], kGaussPt[iy], kGaussPt[iz],
                                        coords, dNdx, detJ)) {
                    throw_invalid_geometry(eid, ip, detJ);
                }
                evol += kGaussWt[iz] * kGaussWt[iy] * kGaussWt[ix] * detJ;

                form_b_matrix(dNdx, B);
                Eigen::Vector<double, 6> strain_ip = B * u_elem;
                strain.row(ip) = strain_ip.transpose();
                stress.row(ip) = (D * strain_ip).transpose();
            }
        }
    }

    return true;
}
