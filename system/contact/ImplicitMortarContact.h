// system/contact/ImplicitMortarContact.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Implicit mortar segment-to-segment contact (Puso & Laursen 2003).
//
// entt-backed layer on top of the plain-data core (contact/MortarAssembly.h):
// materializes the mortar_asm::Problem from MortarSurfaceData at assembly
// time, maps node entities to DOFs and emits the residual / exact tangent.
//
// Sign convention (matches ImplicitContact): F_int is the internal RESISTING
// force; the assembled contribution is MINUS the physical contact force on
// each node (f1 = slave-side push, f2 = master-side reaction).
//
// State (P5): ALM multipliers per slave node are accepted-state only; trial
// evaluations are pure functions of the accepted state, so cutbacks need no
// restore hook.

#pragma once

#include <optional>
#include <vector>

#include <entt/entt.hpp>
#include <Eigen/Dense>

#include "assemble/AssemblySystem.h"
#include "contact/ContactState.h"   // ContactStateCollection/MortarStateCollection
#include "contact/ContactSystem.h"  // ContactDiagnostics

class ImplicitMortarContact {
public:
    /**
     * @brief Assemble mortar contact residual and exact tangent (Eq. 25).
     * @param registry registry with MortarSurfaceCollection/DofMap in ctx
     * @param states   mortar history of the state being assembled (accepted
     *                 state during Newton, trial state during augmentation)
     * @param u        total displacement vector of the trial state
     * @param F_int    optional residual target (null: tangent only)
     * @param triplets optional tangent triplet target (null: residual only)
     * @return false when MortarSurfaceCollection/DofMap is missing
     */
    static bool assemble_mortar(entt::registry& registry,
                                const MortarStateCollection& states,
                                const Eigen::VectorXd& u,
                                Eigen::VectorXd* F_int,
                                std::vector<AssemblySystem::Triplet>* triplets);

    /**
     * @brief ALM augmentation on the converged trial state.
     * @return max |multiplier correction| (0.0 when converged / no ALM)
     *         nullopt on evaluation failure. Discard the entire trial in that case.
     */
    [[nodiscard]] static std::optional<double> alm_augment_mortar(entt::registry& registry,
                                     MortarStateCollection& states,
                                     const Eigen::VectorXd& u);

    /**
     * @brief Finalize ALM multipliers in the candidate increment (P5).
     * @return false if history could not be finalized. Discard the candidate.
     */
    [[nodiscard]] static bool commit_mortar_state(entt::registry& registry,
                                    MortarStateCollection& states,
                                    const Eigen::VectorXd& u);

    /**
     * @brief Contact diagnostics (per-surface forces appended after the
     *        general-contact surfaces).
     * @param surface_offset number of general-contact surfaces already in diag
     */
    static bool evaluate_mortar_diagnostics(entt::registry& registry,
                                            const MortarStateCollection& states,
                                            const Eigen::VectorXd& u,
                                            int surface_offset,
                                            ContactDiagnostics& diag);
};
