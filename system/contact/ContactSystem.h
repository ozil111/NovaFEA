// system/contact/ContactSystem.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <vector>
#include <entt/entt.hpp>

/**
 * @brief Per-step contact diagnostics (registry.ctx() storage)
 * @details Aggregated over all contact definitions; surface_force holds 3
 *          components per contact surface (global surface index across all
 *          contacts, matching the order materialized by ContactPreprocessor).
 */
struct ContactDiagnostics {
    int active_pairs = 0;
    double max_penetration = 0.0;
    std::vector<double> surface_force;  // fx,fy,fz per surface
};

/**
 * @brief One sampled row of contact/system diagnostics (written to <prefix>_contact.csv)
 */
struct ContactHistoryRow {
    double time = 0.0;
    int active_pairs = 0;
    double max_penetration = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;  // total system momentum
    double ke = 0.0;                       // total kinetic energy
    std::vector<double> surface_force;     // fx,fy,fz per surface
};

/** History of diagnostic rows (registry.ctx() storage, appended by the runner). */
struct ContactHistory {
    std::vector<ContactHistoryRow> rows;
};

/**
 * @class ContactSystem
 * @brief Frictionless node-to-face penalty contact for the explicit solver
 * @details Per step: bucket (uniform grid) global search over the materialized
 *          contact surfaces, closest-point projection of slave nodes onto
 *          master faces, and a mass-based penalty force
 *              k = stiffness_scale * m_slave / dt^2
 *          applied when the signed gap is negative. Master reaction is
 *          distributed to the face nodes with the projection barycentric
 *          weights, so pair forces cancel exactly (exact momentum conservation
 *          under central-difference integration).
 *
 * Same-body pairs are excluded (self_contact is a phase-2 capability), as are
 * pairs matching the user-declared exclusion list.
 */
class ContactSystem {
public:
    /**
     * @brief Zero the ContactForce component of every node
     * @pre ContactForce components were preallocated before the time loop.
     */
    static void reset_contact_forces(entt::registry& registry);

    /**
     * @brief Compute contact forces for the current configuration
     * @details Reads node positions (current configuration) and lumped masses,
     *          accumulates Component::ContactForce on the involved nodes and
     *          writes aggregated ContactDiagnostics to registry.ctx().
     *          No component is created or destroyed here.
     * @param registry EnTT registry (ContactSurfaceCollection must exist in ctx)
     * @param dt Current time step (penalty stiffness reference)
     */
    static void compute_contact_forces(entt::registry& registry, double dt);
};
