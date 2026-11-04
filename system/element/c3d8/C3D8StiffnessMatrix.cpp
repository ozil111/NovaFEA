// C3D8StiffnessMatrix.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "C3D8StiffnessMatrix.h"
#include "../../../data_center/components/mesh_components.h"
#include <spdlog/spdlog.h>
#include <cmath>
#include <cstring>
#include <string>

// ===================================================================
// **C3D8 全积分单元核（选择性缩减积分）**
//
// 公式来源：NovaFea\docs\reference_abaqus\Solid_isoparametric_quadrilaterals_
// and_hexahedra\Solid_isoparametric_quadrilaterals_and_hexahedra.md
//   - 一阶砖单元形函数（等参插值）
//   - 全积分 = 2×2×2 高斯积分（每方向 ±1/√3）
//   - "Fully integrated first-order isoparametric elements"：Abaqus 的
//     全积分一阶单元对体积项使用单元平均值（β̄ / selectively reduced
//     integration，Nagtegaal et al. 1974）——偏量部分逐积分点、体积部分
//     单元平均，防止（近）不可压缩锁定。规则网格 / 常应变场退化为标准
//     全积分。t01 对照确认：标准全积分与 Abaqus 位移差 ~60%，必须用 B-bar。
//
// 约定与 C3D8R 核保持一致：
//   - 节点参数坐标（Abaqus 六面体节点编号）：
//     ξ_i  = [-1, 1, 1,-1,-1, 1, 1,-1]
//     η_i  = [-1,-1, 1, 1,-1,-1, 1, 1]
//     ζ_i  = [-1,-1,-1,-1, 1, 1, 1, 1]
//   - B 矩阵 Voigt 顺序：XX, YY, ZZ, XY, YZ, XZ
//     （与 form_b_matrix / CsvExporter 的 g_abaqus_order 映射一致）
//   - 积分点编号顺序与 Abaqus 一致（与节点编号同型，见头文件注释）
// ===================================================================

namespace {

// 节点参数坐标（与 C3D8RStiffnessMatrix.cpp 的 XiI / jacobian_at_point 一致）
constexpr double kXiNode[8]   = {-1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0};
constexpr double kEtaNode[8]  = {-1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0};
constexpr double kZetaNode[8] = {-1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0};

// 2×2×2 高斯点，顺序与 Abaqus 六面体积分点编号一致：
//   IP1..IP4 为 ζ=- 层、IP5..IP8 为 ζ=+ 层；每层内 ξ 最先翻转、η 其次
//   （即 ζ 外层、η 中层、ξ 内层循环）。t01 对照验证：与节点编号同型的
//   顺序会导致 IP3/IP4、IP7/IP8 输出对调。
constexpr double kGauss = 0.57735026918962576451;  // 1/√3
constexpr double kGpXi[8]   = {-kGauss,  kGauss, -kGauss,  kGauss,
                               -kGauss,  kGauss, -kGauss,  kGauss};
constexpr double kGpEta[8]  = {-kGauss, -kGauss,  kGauss,  kGauss,
                               -kGauss, -kGauss,  kGauss,  kGauss};
constexpr double kGpZeta[8] = {-kGauss, -kGauss, -kGauss, -kGauss,
                                kGauss,  kGauss,  kGauss,  kGauss};
// 权重恒为 1（参数域 [-1,1]³ 上 2 点高斯求积），积分号含于 detJ

// detJ 奇异性判定（几何相对准则）：
//   - 非有限 / 非正 detJ：负连接顺序 detJ < 0，节点重合 detJ ≡ 0；
//   - 相对奇异性：detJ < kMinRelDetJ · ‖J₀‖·‖J₁‖·‖J₂‖（Hadamard 上界）。
//     列范数乘积与 detJ 同量纲（长度³）且同随整体缩放变化，比值为
//     无量纲、对坐标单位换算不变：正交六面体（任意尺寸 / 长宽比）比值
//     为 1，Jacobian 列向量近共线（近退化）时趋于 0。
//     旧绝对阈值（detJ < 1e-14）会把边长 ~1e-5 的正常小单元误判为退化
//     ——detJ 具有长度³量纲，仅换算模型单位即可翻转判定结果。
constexpr double kMinRelDetJ = 1.0e-12;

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
// 单个积分点处的物理梯度与 Jacobian 行列式
// 物理梯度：∂N/∂x = J^{-T} · ∂N/∂ξ
// -------------------------------------------------------------------
bool gradients_at_point(
    double xi, double eta, double zeta,
    const Eigen::Matrix<double, 8, 3>& coords,
    Eigen::Matrix<double, 8, 3>& dNdx,  // dNdx(A, i) = ∂N_A/∂x_i
    double& detJ
) {
    double dNdxi[8], dNdeta[8], dNdzeta[8];
    shape_derivatives(xi, eta, zeta, dNdxi, dNdeta, dNdzeta);

    // J(i,j) = ∂X_i/∂ξ_j = Σ_A X_i^A · ∂N_A/∂ξ_j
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
// 组装选择性缩减积分的 B-bar 矩阵（6x24）
//
// Abaqus 全积分一阶单元（参考文档 "Fully integrated first-order
// isoparametric elements"）对体积项使用单元平均值（β̄ / selectively
// reduced integration 技术，Nagtegaal et al. 1974）：
//   ε̄ᵢᵢ = εᵢᵢ + (1/3)(⟨tr ε⟩ - tr ε)δᵢⱼ
// 矩阵形式：正应变行 (i) 的所有三个位移列 (j) 均加分量方向的
// 平均梯度修正 (⟨∂N_K/∂x_j⟩ - ∂N_K/∂x_j)/3 —— 体积应变之迹是三个
// 位移分量的混合泛函，修正必须落在整个对角块上（t01 对照验证：
// 此构造与 Abaqus 位移逐位一致；t04 无散剪切场正应变保持为 0）。
// 剪切行不变。规则平行六面体 / 常应变 / 无散场下 B̄ = B。
// 行序：0->XX, 1->YY, 2->ZZ, 3->XY, 4->YZ, 5->XZ（与 C3D8R 一致）
// -------------------------------------------------------------------
void form_bbar_matrix(
    const Eigen::Matrix<double, 8, 3>& dNdx,   // 当前积分点的物理梯度
    const double (&avg_grad)[8][3],            // 各节点各方向的体积平均梯度 ⟨∂N_K/∂x_j⟩
    Eigen::Matrix<double, 6, 24>& B
) {
    B.setZero();
    for (int K = 0; K < 8; ++K) {
        for (int i = 0; i < 3; ++i) {          // 正应变行 ε11, ε22, ε33
            for (int j = 0; j < 3; ++j) {      // 位移列 u1, u2, u3
                const double base = (i == j) ? dNdx(K, j) : 0.0;
                B(i, 3 * K + j) = base + (avg_grad[K][j] - dNdx(K, j)) / 3.0;
            }
        }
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
            if (!registry.all_of<Component::Position>(node))
                return false;
            const auto& pos = registry.get<Component::Position>(node);
            coords(i, 0) = pos.x;
            coords(i, 1) = pos.y;
            coords(i, 2) = pos.z;
        }
    }
    return true;
}

// 报错信息带单元编号（t09 验收：明确失败并报告单元编号）
[[noreturn]] void throw_invalid_geometry(int eid, int ip, double detJ) {
    throw std::runtime_error(
        "C3D8 element " + std::to_string(eid) + ": invalid geometry at integration point " +
        std::to_string(ip + 1) + " (detJ = " + std::to_string(detJ) +
        "). Element is degenerate or has a non-positive Jacobian; analysis aborted.");
}

} // namespace

// -------------------------------------------------------------------
// **主函数：C3D8 全积分刚度矩阵（raw 缓冲区版本，零堆分配）**
// -------------------------------------------------------------------
void compute_c3d8_stiffness_matrix(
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
    if (connectivity.nodes.size() != 8) {
        throw std::runtime_error("C3D8 element must have exactly 8 nodes");
    }

    int eid = -1;
    if (registry.all_of<Component::ElementUid>(element_entity)) {
        eid = registry.get<Component::ElementUid>(element_entity).value;
    }

    // 2. 参考构型坐标
    Eigen::Matrix<double, 8, 3> coords;
    if (!gather_reference_coords(registry, connectivity, coords)) {
        throw std::runtime_error("C3D8 element " + std::to_string(eid) +
                                 ": node missing Position/InitialPosition component");
    }

    // 3. 选择性缩减积分（Abaqus C3D8 β̄ 技术）：
    //    Pass 1 收集各高斯点物理梯度与 detJ，计算各方向体积平均梯度；
    //    Pass 2 用 B-bar 组装 Ke = Σ B̄ᵀ·D·B̄·detJ（权重 1）。
    Eigen::Matrix<double, 8, 3> dNdx_ip[8];
    double detJ_ip[8];
    double vol = 0.0;
    for (int ip = 0; ip < 8; ++ip) {
        double detJ = 0.0;
        if (!gradients_at_point(kGpXi[ip], kGpEta[ip], kGpZeta[ip], coords, dNdx_ip[ip], detJ)) {
            throw_invalid_geometry(eid, ip, detJ);
        }
        detJ_ip[ip] = detJ;
        vol += detJ;
    }
    // ⟨∂N_K/∂x_j⟩ = (1/V) Σ_ip detJ_ip · ∂N_K/∂x_j|_ip
    double avg_grad[8][3];
    for (int K = 0; K < 8; ++K) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int ip = 0; ip < 8; ++ip) {
                s += detJ_ip[ip] * dNdx_ip[ip](K, j);
            }
            avg_grad[K][j] = s / vol;
        }
    }

    Eigen::Matrix<double, 24, 24, Eigen::RowMajor> Ke;
    Ke.setZero();
    Eigen::Matrix<double, 6, 24> B;
    Eigen::Matrix<double, 6, 24> DB;

    for (int ip = 0; ip < 8; ++ip) {
        form_bbar_matrix(dNdx_ip[ip], avg_grad, B);
        DB.noalias() = D * B;
        Ke.noalias() += B.transpose() * DB * detJ_ip[ip];
    }

    std::memcpy(Ke_output, Ke.data(), 24 * 24 * sizeof(double));
}

// -------------------------------------------------------------------
// 后处理：8 个积分点的应力 / 应变 + 单元体积
// -------------------------------------------------------------------
bool compute_c3d8_stress_strain_ip(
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

    if (!registry.all_of<Component::Connectivity>(element_entity))
        return false;
    const auto& connectivity = registry.get<Component::Connectivity>(element_entity);
    if (connectivity.nodes.size() != 8)
        return false;

    int eid = -1;
    if (registry.all_of<Component::ElementUid>(element_entity)) {
        eid = registry.get<Component::ElementUid>(element_entity).value;
    }

    Eigen::Matrix<double, 8, 3> coords;
    if (!gather_reference_coords(registry, connectivity, coords))
        return false;

    // 单元节点位移（当前位移场）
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

    Eigen::Matrix<double, 8, 3> dNdx_ip[8];
    double detJ_ip[8];
    double vol = 0.0;
    for (int ip = 0; ip < 8; ++ip) {
        double detJ = 0.0;
        if (!gradients_at_point(kGpXi[ip], kGpEta[ip], kGpZeta[ip], coords, dNdx_ip[ip], detJ)) {
            throw_invalid_geometry(eid, ip, detJ);
        }
        detJ_ip[ip] = detJ;
        vol += detJ;
    }
    double avg_grad[8][3];
    for (int K = 0; K < 8; ++K) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int ip = 0; ip < 8; ++ip) {
                s += detJ_ip[ip] * dNdx_ip[ip](K, j);
            }
            avg_grad[K][j] = s / vol;
        }
    }
    evol = vol;

    Eigen::Matrix<double, 6, 24> B;
    for (int ip = 0; ip < 8; ++ip) {
        form_bbar_matrix(dNdx_ip[ip], avg_grad, B);
        Eigen::Vector<double, 6> strain_ip = B * u_elem;
        strain.row(ip) = strain_ip.transpose();
        stress.row(ip) = (D * strain_ip).transpose();
    }

    return true;
}
