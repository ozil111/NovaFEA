// system/contact/ContactState.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <array>
#include <unordered_map>
#include <vector>

#include <entt/entt.hpp>
#include <Eigen/Dense>

/**
 * @brief Per-slave-node contact history state (friction anchor/traction, ALM
 *        multiplier)
 * @details Identity (P3): one state per (contact index, slave node entity).
 *          With the deepest-penetration single-master rule each slave node
 *          owns at most one active pair, so the key uniquely names a pair's
 *          history.
 *
 *          P5 acceptance semantics: the accepted fields below are ONLY
 *          mutated by ImplicitContact::commit_contact_state at an accepted
 *          increment boundary. Newton trial evaluations are pure functions of
 *          (u_trial, accepted state) — they never write here, so a cutback
 *          cannot pollute the accepted history and no restore hook is needed.
 */
struct ContactNodeState {
    // ---- accepted state (mutated only at increment commit) ----

    /// Pair engaged at the last accepted state (anchor valid).
    bool anchored = false;
    /// Anchor master face index into ContactSurfaceData::faces.
    int anchor_face = -1;
    /// Anchor projection weights frozen at commit (convected material point).
    std::array<double, 4> anchor_weights{};
    /// Relative position r = x_s - sum_i w_i x_m,i at commit (anchor origin).
    Eigen::Vector3d anchor_offset = Eigen::Vector3d::Zero();
    /// Accepted tangential contact force on the slave node (Coulomb traction).
    Eigen::Vector3d traction = Eigen::Vector3d::Zero();
    /// Accepted stick/slip status (diagnostics).
    bool slipping = false;
    /// Accepted ALM normal multiplier estimate (force units, >= 0).
    double normal_lambda = 0.0;

    // ---- ALM trial multiplier (P5: distinct from accepted state) ----

    /// Scratch multiplier for the outer augmentation loop of the current
    /// increment; becomes accepted only at commit. Valid flag guards reuse:
    /// Newton reads lambda_trial when valid, else normal_lambda.
    double lambda_trial = 0.0;
    bool lambda_trial_valid = false;
};

/**
 * @brief Collection of all contact pair history states (registry.ctx() storage)
 * @details One map per contact definition (index aligned with
 *          ContactSurfaceCollection::contacts), keyed by slave node entity.
 *          Created by the implicit solver when general contact exists.
 */
struct ContactStateCollection {
    std::vector<std::unordered_map<entt::entity, ContactNodeState>> per_contact;

    void resize_for(size_t contact_count) { per_contact.resize(contact_count); }
};
