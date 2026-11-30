// system/prepare/SpcConstraints.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "SpcConstraints.h"

#include <spdlog/spdlog.h>

#include "DofMap.h"
#include "components/mesh_components.h"
#include "components/load_components.h"
#include "curve/CurveSystem.h"

#include <array>

namespace prepare {

namespace {

inline void mark_dofs_from_string(const std::string& dof_str_raw,
                                  std::array<char, 3>& mask_xyz) {
    const unsigned char mask = Component::parse_dof_mask(dof_str_raw);
    mask_xyz = {
        static_cast<char>((mask & Component::DOF_MASK_X) ? 1 : 0),
        static_cast<char>((mask & Component::DOF_MASK_Y) ? 1 : 0),
        static_cast<char>((mask & Component::DOF_MASK_Z) ? 1 : 0)};
}

}  // namespace

SpcInfo SpcInfo::build(entt::registry& registry, int ndof) {
    SpcInfo info;
    info.is_constrained.assign(static_cast<std::size_t>(ndof), 0);
    info.value.assign(static_cast<std::size_t>(ndof), 0.0);
    info.curve.assign(static_cast<std::size_t>(ndof), entt::null);

    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("Constraints: DofMap not found in Context. Build DOF map first.");
        return info;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();

    auto boundary_view = registry.view<Component::AppliedBoundaryRef>();
    for (auto node_entity : boundary_view) {
        const auto& boundary_ref = registry.get<Component::AppliedBoundaryRef>(node_entity);
        if (!dof_map.has_node(node_entity)) {
            continue;
        }

        for (const auto boundary_entity : boundary_ref.boundary_entities) {
            if (!registry.valid(boundary_entity) ||
                !registry.all_of<Component::BoundarySPC>(boundary_entity)) {
                continue;
            }
            const auto& spc = registry.get<Component::BoundarySPC>(boundary_entity);
            std::array<char, 3> mask{};
            mark_dofs_from_string(spc.dof, mask);

            for (int d = 0; d < 3; ++d) {
                if (!mask[static_cast<std::size_t>(d)]) continue;
                const int gi = dof_map.get_dof_index(node_entity, d);
                if (gi >= 0 && gi < ndof) {
                    info.is_constrained[static_cast<std::size_t>(gi)] = 1;
                    info.value[static_cast<std::size_t>(gi)] = spc.value;
                    info.curve[static_cast<std::size_t>(gi)] = spc.curve_entity;
                }
            }
        }
    }

    // Free-dof mapping: constrained dof -> -1, the rest keep their order.
    info.old_to_free.assign(static_cast<std::size_t>(ndof), -1);
    info.free_to_old.reserve(static_cast<std::size_t>(ndof));
    for (int i = 0; i < ndof; ++i) {
        if (!info.is_constrained[static_cast<std::size_t>(i)]) {
            info.old_to_free[static_cast<std::size_t>(i)] =
                static_cast<int>(info.free_to_old.size());
            info.free_to_old.push_back(i);
        }
    }
    info.nfree = static_cast<int>(info.free_to_old.size());
    return info;
}

Eigen::VectorXd SpcInfo::prescribed_displacements(entt::registry& registry, double t_new,
                                                  double lambda) const {
    const int ndof = static_cast<int>(is_constrained.size());
    Eigen::VectorXd u_presc = Eigen::VectorXd::Zero(ndof);
    for (int i = 0; i < ndof; ++i) {
        if (!is_constrained[static_cast<std::size_t>(i)]) continue;
        const entt::entity curve_e = curve[static_cast<std::size_t>(i)];
        const double scale = (curve_e != entt::null)
                                 ? CurveSystem::evaluate_curve(registry, curve_e, t_new)
                                 : lambda;
        u_presc[i] = value[static_cast<std::size_t>(i)] * scale;
    }
    return u_presc;
}

}  // namespace prepare
