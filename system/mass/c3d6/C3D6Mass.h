// C3D6Mass.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <entt/entt.hpp>

/**
 * @brief Compute lumped mass for 6-node wedge (C3D6 / penta) elements
 * @param registry EnTT registry containing elements and nodes
 * @param element_entity Element entity to process
 * @return true if mass was successfully computed and distributed, false otherwise
 * @throws std::runtime_error 质量积分点处 Jacobian 非正或非有限时抛出，消息带单元编号与
 *         积分点位置；由 MassSystem::compute_lumped_mass 传到求解入口，不静默跳过。
 * @details 行和集中：节点 i 得到 m_i = ρ ∫ N_i dV，与 Abaqus 的集中质量口径一致。
 *          积分用三角形二次精确三点规则 × 轴向两点 Gauss（权重 1/6 × 1）。
 *          畸变楔形下各节点质量不等，可检出"均分总质量"的错误实现。
 */
bool compute_c3d6_mass(entt::registry& registry, entt::entity element_entity);
