// C3D6Mass.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "C3D6Mass.h"
#include "../../../data_center/TopologyData.h"
#include "../../../data_center/components/mesh_components.h"
#include "../../../data_center/components/material_components.h"
#include <Eigen/Dense>
#include <spdlog/spdlog.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

constexpr int kNodes = 6;

// 轴向两点 Gauss：t = ±1/√3，权重 1
constexpr double kGauss = 0.57735026918962576451;  // 1/√3
// 三角形二次精确三点规则（参数三角形面积 1/2，每点权重 1/6）
constexpr double kTriWeight = 1.0 / 6.0;
constexpr double kTriPoints[3][2] = {
    {2.0 / 3.0, 1.0 / 6.0},
    {1.0 / 6.0, 2.0 / 3.0},
    {1.0 / 6.0, 1.0 / 6.0}};

// 形函数 N_A（底面 L_i (1-t)/2，顶面 L_i (1+t)/2）
void shape_functions(double r, double s, double t, double (&N)[kNodes]) {
    const double L[3] = {1.0 - r - s, r, s};
    for (int i = 0; i < 3; ++i) {
        N[i]     = L[i] * (1.0 - t) / 2.0;
        N[3 + i] = L[i] * (1.0 + t) / 2.0;
    }
}

// detJ = det(∂X_i/∂ξ_j)，ξ = (r, s, t)
double jacobian_det(const Eigen::Matrix<double, kNodes, 3>& coords, double r, double s, double t) {
    const double L[3]    = {1.0 - r - s, r, s};
    const double dLdr[3] = {-1.0, 1.0, 0.0};
    const double dLds[3] = {-1.0, 0.0, 1.0};
    double dNdr[kNodes], dNds[kNodes], dNdt[kNodes];
    for (int i = 0; i < 3; ++i) {
        dNdr[i]     = dLdr[i] * (1.0 - t) / 2.0;
        dNds[i]     = dLds[i] * (1.0 - t) / 2.0;
        dNdt[i]     = -L[i] / 2.0;
        dNdr[3 + i] = dLdr[i] * (1.0 + t) / 2.0;
        dNds[3 + i] = dLds[i] * (1.0 + t) / 2.0;
        dNdt[3 + i] = L[i] / 2.0;
    }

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
    return J.determinant();
}

}  // namespace

bool compute_c3d6_mass(entt::registry& registry, entt::entity element_entity) {
    const auto& connectivity = registry.get<Component::Connectivity>(element_entity);

    if (connectivity.nodes.size() != static_cast<size_t>(kNodes)) {
        spdlog::warn("Element has {} nodes, expected 6 for C3D6. Skipping.",
                     connectivity.nodes.size());
        return false;
    }

    // 单元 -> TopologyData -> 材料（密度）
    if (!registry.all_of<Component::ElementUid>(element_entity)) {
        spdlog::warn("Element missing ElementID. Skipping mass calculation.");
        return false;
    }
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::warn("TopologyData not found. Skipping mass calculation.");
        return false;
    }
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();
    const int eid = registry.get<Component::ElementUid>(element_entity).value;
    if (eid < 0 || static_cast<size_t>(eid) >= topology.element_uid_to_material_map.size()) {
        spdlog::warn("Element ID out of range. Skipping mass calculation.");
        return false;
    }
    const entt::entity material_entity =
        topology.element_uid_to_material_map[static_cast<size_t>(eid)];
    if (material_entity == entt::null) {
        spdlog::warn("No material bound to element. Skipping mass calculation.");
        return false;
    }
    if (!registry.all_of<Component::LinearElasticParams>(material_entity)) {
        spdlog::warn("Material missing LinearElasticParams. Skipping mass calculation.");
        return false;
    }
    const double rho = registry.get<Component::LinearElasticParams>(material_entity).rho;

    // 节点坐标
    Eigen::Matrix<double, kNodes, 3> coords;
    for (size_t i = 0; i < static_cast<size_t>(kNodes); ++i) {
        const entt::entity node_entity = connectivity.nodes[i];
        if (!registry.all_of<Component::Position>(node_entity)) {
            spdlog::warn("Node missing Position component. Skipping element.");
            return false;
        }
        const auto& pos = registry.get<Component::Position>(node_entity);
        coords(static_cast<int>(i), 0) = pos.x;
        coords(static_cast<int>(i), 1) = pos.y;
        coords(static_cast<int>(i), 2) = pos.z;
    }

    // 行和集中：S_i = ∫ N_i dV（三角形三点 × 轴向两点 Gauss）
    const double kT[2] = {-kGauss, kGauss};
    double row_sum[kNodes] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double volume = 0.0;
    for (const auto& tri : kTriPoints) {
        for (const double t : kT) {
            double N[kNodes];
            shape_functions(tri[0], tri[1], t, N);
            const double detJ = jacobian_det(coords, tri[0], tri[1], t);
            if (!std::isfinite(detJ) || detJ <= 0.0) {
                // 几何非法不能静默跳过：缺失该单元质量会让模态/显式求解在只有
                // 刚度没有质量的情况下继续。与 C3D6 刚度核一致，抛带单元编号的
                // 异常，经 MassSystem::compute_lumped_mass 传到求解入口。
                throw std::runtime_error(
                    "C3D6 element " + std::to_string(eid) +
                    ": invalid geometry at mass quadrature point (r = " +
                    std::to_string(tri[0]) + ", s = " + std::to_string(tri[1]) +
                    ", t = " + std::to_string(t) + ") (detJ = " +
                    std::to_string(detJ) +
                    "). Element is degenerate or has a non-positive Jacobian; "
                    "lumped mass assembly aborted.");
            }
            const double w = kTriWeight * detJ;
            volume += w;
            for (int i = 0; i < kNodes; ++i) {
                row_sum[i] += w * N[i];
            }
        }
    }

    if (!(volume > 0.0) || !std::isfinite(volume)) {
        spdlog::warn("C3D6 element {}: invalid volume ({:.6e}). Skipping mass.", eid, volume);
        return false;
    }

    // 累加到节点质量（Σ m_i = ρ·V 由行和恒等式保证）
    for (size_t i = 0; i < static_cast<size_t>(kNodes); ++i) {
        const entt::entity node_entity = connectivity.nodes[i];
        const double nodal_mass = rho * row_sum[i];
        if (!registry.all_of<Component::Mass>(node_entity)) {
            registry.emplace<Component::Mass>(node_entity, nodal_mass);
        } else {
            registry.get<Component::Mass>(node_entity).value += nodal_mass;
        }
    }

    return true;
}
