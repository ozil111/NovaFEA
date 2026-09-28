// data_center/components/contact_components.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <utility>
#include <vector>
#include <entt/entt.hpp>

/**
 * @namespace Component
 * @brief ECS components - Contact section
 * @details Contact follows the same Plan B pattern as loads/boundaries:
 *   - A Contact entity is a pure DEFINITION (ContactID + ContactGeneral) that
 *     references EleSet entities for its contact surfaces.
 *   - No components are attached to nodes/elements: contact geometry is
 *     derivable data, materialized at preprocessing time into
 *     ContactSurfaceData (see system/contact/ContactPreprocessor.h).
 */
namespace Component {

    /**
     * @brief Attached to Contact entity, stores its user-defined ID (ctid)
     * @details Named ctid (not cid) to avoid clashing with the Curve ID.
     */
    struct ContactID {
        int value;
    };

    /**
     * @brief Attached to Contact entity, stores the general contact definition
     * @details Corresponds to the "contact" object in JSON (type "general").
     *  - surface_elesets: EleSet entities whose exterior faces form the
     *    contact surfaces (auto-extracted via TopologyData).
     *  - self_contact: reserved. Phase 1 parses the flag but the solver
     *    reports "not supported" (same-body pairs are always excluded).
     *  - exclusions: EleSet entity pairs whose mutual contacts are skipped.
     *  - stiffness_scale: user scale factor on the mass-based penalty
     *    stiffness k = stiffness_scale * m_slave / dt^2.
     */
    struct ContactGeneral {
        std::vector<entt::entity> surface_elesets;
        bool self_contact = false;
        std::vector<std::pair<entt::entity, entt::entity>> exclusions;
        double stiffness_scale = 1.0;
    };

    /**
     * @brief Attached to Contact entity, stores the tie (bonded) definition
     * @details Corresponds to the "contact" object in JSON (type "tie").
     *  - slave_eleset / master_eleset: explicitly named slave and master
     *    surfaces (JSON "slave" / "master", referencing EleSet entities).
     *  - position_tolerance: max distance from a slave node to the master
     *    surface for the node to be tied; 0 means the solver default
     *    (a fraction of the master element characteristic length).
     *  - stiffness_scale: user scale factor on the implicit penalty
     *    stiffness k = stiffness_scale * E_ref * h_char (stiffness-based;
     *    the explicit path keeps its mass-based definition).
     */
    struct ContactTie {
        entt::entity slave_eleset = entt::null;
        entt::entity master_eleset = entt::null;
        double position_tolerance = 0.0;
        double stiffness_scale = 1.0;
    };

    /**
     * @brief Node contact force contribution (explicit dynamics)
     * @details Attached to node entities alongside ExternalForce/InternalForce.
     * Computed by ContactSystem each step from the current configuration and
     * summed into the net force by ExplicitSolver::integrate.
     */
    struct ContactForce {
        double fx, fy, fz;
    };

} // namespace Component
