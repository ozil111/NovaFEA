// system/contact/ImplicitContact.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <vector>

#include <entt/entt.hpp>
#include <Eigen/Dense>

#include "assemble/AssemblySystem.h"
#include "contact/ContactSystem.h"  // ContactDiagnostics

/**
 * @class ImplicitContact
 * @brief Penalty contact/constraint assembly for the implicit solvers
 * @details Contact and tie contributions enter the residual as additional
 *          internal force (constraint reaction) and the tangent as symmetric
 *          penalty blocks, so the existing Newton loop, free-DOF reduction
 *          and LDLT solve are reused unchanged (penalty scheme: no DOF is
 *          added or eliminated).
 *
 *          Determinism: pair iteration follows the materialized
 *          preprocessing order and the assembly is serial, so results are
 *          bitwise reproducible (P7 regression contract).
 */
struct ImplicitContact {
    /**
     * @brief Assemble tie (bonded) penalty contributions
     * @details For each tied pair the position-adjusted constraint reduces to
     *          the homogeneous form g = u_s - sum_i w_i u_m,i (the initial
     *          offset is part of the constraint definition, not the residual).
     *          Residual (internal force): F_int_s += k*g, F_int_m,i -= k*w_i*g.
     *          Tangent: k * G^T G with G = [I, -w_1 I, ...] (symmetric,
     *          node-level 3x3 blocks k*c_a*c_b*I).
     * @param registry  registry with TiePairCollection in ctx (preprocessing)
     * @param u         total displacement vector of the current state
     * @param F_int     optional residual target (null: tangent only)
     * @param triplets  optional tangent triplet target (null: residual only)
     * @return false when TiePairCollection/DofMap is missing (caller error)
     */
    static bool assemble_tie(entt::registry& registry,
                             const Eigen::VectorXd& u,
                             Eigen::VectorXd* F_int,
                             std::vector<AssemblySystem::Triplet>* triplets);

    /**
     * @brief Assemble frictionless penalty general-contact contributions
     * @details Stateless active-set scheme (P5): the pair set is re-evaluated
     *          from x0 + u_trial on every call, Position is never modified.
     *          A pair is ENGAGED (stiffness on) when its signed gap
     *          g_n <= activation band = 0.05 x search cell size — pairs at
     *          g_n = 0 contribute tangent but no force, which keeps the
     *          tangent non-singular at the start of an increment. A pair
     *          carries residual force f = k * max(0, -g_n) * n only when
     *          penetrating (g_n < 0).
     *          Penalty stiffness k = stiffness_scale * E_ref * h_char with
     *          E_ref the slave-side material modulus and h_char the master
     *          parent element characteristic length (parallelepiped
     *          volume^(1/3)) — stiffness-based, distinct from the explicit
     *          mass-based definition (documented in json_format_reference).
     *          Tangent: frozen-normal symmetric blocks k * n n^T * c_a c_b
     *          (no geometric stiffness in phase 1), keeps LDLT applicable.
     * @return false on missing ContactSurfaceCollection/DofMap (caller error)
     */
    static bool assemble_contact(entt::registry& registry,
                                 const Eigen::VectorXd& u,
                                 Eigen::VectorXd* F_int,
                                 std::vector<AssemblySystem::Triplet>* triplets);

    /**
     * @brief Evaluate contact diagnostics for a converged state
     * @details Re-runs the pair evaluation at u and aggregates active pair
     *          count, max penetration and net force per contact surface
     *          (same conventions as the explicit ContactDiagnostics).
     */
    static bool evaluate_contact_diagnostics(entt::registry& registry,
                                             const Eigen::VectorXd& u,
                                             ContactDiagnostics& out);
};
