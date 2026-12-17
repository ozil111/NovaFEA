// system/contact/ImplicitContact.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <optional>
#include <vector>

#include <entt/entt.hpp>
#include <Eigen/Dense>

#include "assemble/AssemblySystem.h"
#include "contact/ContactState.h"   // ContactStateCollection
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
     * @brief Assemble general-contact contributions (friction + ALM aware)
     * @details Active-set scheme (P5): the pair set is re-evaluated from
     *          x0 + u_trial on every call, Position is never modified.
     *          A pair is ENGAGED (stiffness on) when its signed gap
     *          g_n <= activation band = 0.05 x search cell size — pairs at
     *          g_n = 0 contribute tangent but no force, which keeps the
     *          tangent non-singular at the start of an increment.
     *
     *          Normal force (per pair):
     *            penalty:            p_n = k * max(0, -g_n)
     *            augmented_lagrange: p_n = max(0, lambda + k * max(0, -g_n))
     *          with lambda the per-pair multiplier estimate held in
     *          ContactStateCollection (accepted value, or the outer-loop
     *          trial value during augmentation).
     *
     *          Tangential force (Coulomb penalty friction, implicit path):
     *          incremental return mapping against the per-pair anchor frozen
     *          at the last commit (convected master weights + offset):
     *            t_trial = t_n - k_t * S_t,   S_t = P (r(u) - r_anchor)
     *            stick  if |t_trial| <= mu * p_n (t = t_trial)
     *            slip   otherwise (t = mu * p_n * t_trial/|t_trial|)
     *          with P = I - n n^T the frozen-normal tangent projector and
     *          k_t = shear_stiffness_scale * k_n. The trial evaluation is a
     *          PURE function of (u, accepted state): nothing is written
     *          during Newton, so cutbacks cannot pollute history; the state
     *          is committed only by commit_contact_state at an accepted
     *          increment.
     *
     *          Penalty stiffness k = stiffness_scale * E_ref * h_char with
     *          E_ref the slave-side material modulus and h_char the master
     *          parent element characteristic length (parallelepiped
     *          volume^(1/3)) — stiffness-based, distinct from the explicit
     *          mass-based definition (documented in json_format_reference).
     *          Tangent: frozen-normal symmetric blocks. Stick pairs carry
     *          k_n n n^T + k_t (I - n n^T); slip pairs keep only the normal
     *          part (documented symmetric approximation: the non-symmetric
     *          mu-coupling d t / d g_n term is dropped to keep LDLT
     *          applicable); frictionless pairs keep the plain k_n n n^T.
     * @param states contact history of the state being assembled; trial
     *               evaluations read it and never write it.
     * @return false on missing ContactSurfaceCollection/DofMap (caller error)
     */
    static bool assemble_contact(entt::registry& registry,
                                 const ContactStateCollection& states,
                                 const Eigen::VectorXd& u,
                                 Eigen::VectorXd* F_int,
                                 std::vector<AssemblySystem::Triplet>* triplets);

    /**
     * @brief Commit per-pair contact history at an accepted increment state
     * @details Re-evaluates the pair set at u (the accepted configuration)
     *          and, for each engaged pair, freezes the friction anchor
     *          (master face + convected weights + relative-position offset)
     *          and stores the return-mapped traction and stick/slip status.
     *          ALM multiplier estimates (trial values from the outer
     *          augmentation loop) become accepted here. Pairs that are no
     *          longer engaged lose their history (anchor cleared, traction
     *          and lambda reset) — separation forgets the friction state.
     *          Must be called exactly once per accepted increment, after
     *          u_n has been updated; never during Newton iterations.
     * @param states contact history of the candidate increment. The state
     *               layer owns this object; a failure leaves it unreferenced
     *               by the accepted state, so a rejected increment cannot
     *               expose a partially committed history.
     * @return false when the pair evaluation fails (caller aborts the
     *         increment instead of accepting it)
     */
    static bool commit_contact_state(entt::registry& registry,
                                     ContactStateCollection& states,
                                     const Eigen::VectorXd& u);

    /**
     * @brief One ALM augmentation step at a converged trial configuration
     * @details For every engaged pair with a carrying normal force
     *          (penetration > 0 or lambda > 0), updates the trial multiplier
     *          lambda_trial <- max(0, lambda - k * g_n) (signed gap:
     *          penetrating pairs raise lambda, opening pairs reduce it
     *          toward zero) and returns the largest correction.
     *          Plain-penalty contacts return 0.
     *          The caller re-runs Newton while the returned correction
     *          exceeds the convergence tolerance; commit_contact_state then
     *          promotes the trial multipliers.
     * @param states contact history of the current trial. Staged multipliers
     *               live in this trial object only and disappear with it.
     * @return max |lambda update| over active ALM pairs (0.0 when converged/none)
     *         nullopt on evaluation failure. Discard the entire trial in that case.
     */
    [[nodiscard]] static std::optional<double> alm_augment_if_needed(entt::registry& registry,
                                        ContactStateCollection& states,
                                        const Eigen::VectorXd& u);

    /**
     * @brief Evaluate contact diagnostics for a converged state
     * @details Re-runs the pair evaluation at u and aggregates active pair
     *          count, max penetration and net force per contact surface
     *          (same conventions as the explicit ContactDiagnostics).
     */
    static bool evaluate_contact_diagnostics(entt::registry& registry,
                                             const ContactStateCollection& states,
                                             const Eigen::VectorXd& u,
                                             ContactDiagnostics& out);
};
