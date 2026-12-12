// system/state/StateManager.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>

#include <Eigen/Dense>
#include <entt/entt.hpp>

#include "components/element_state_components.h"
#include "contact/ContactState.h"

/**
 * @brief Solver state layer: the authoritative accepted state and its trial
 * @details Contract: docs/state.md. Model and discrete problem answer "what is
 *          being solved"; this layer answers "how far, and with which history".
 *
 *          - accepted() is the only source for output, restart and the next
 *            increment's starting point. Nothing else may mutate it.
 *          - trial() is a full copy of the accepted state taken by
 *            begin_trial(). Element histories, contact histories and ALM
 *            staged multipliers are written there. Discarding the trial is
 *            the complete rollback: no module needs a restore hook, and a
 *            cutback cannot leave a staged multiplier behind.
 *          - accept_trial() is the single commit boundary: displacement,
 *            time, increment and every history become visible together.
 */
namespace state {

/// Stable model identity of a state entry (Component::ElementUid / NodeUid).
using ElementKey = int;
using NodeKey = int;

/// Element history payload. One element holds exactly one alternative, chosen
/// by its formulation: C3D8R/EAS/Tet4 reduced history, C3D8 full-integration
/// per-IP history, or C3D8I per-IP history with the accumulated enhanced
/// deformation gradient. A different alternative means "no usable history".
using ElementHistory =
    std::variant<Component::C3D8LGState, Component::C3D8FullLGState,
                 Component::C3D8ILGState>;

struct AcceptedState {
    /// Analysis progress. Output and restart read these, never runner locals.
    double time = 0.0;
    int increment = 0;
    /// Total displacement at the accepted (or candidate) configuration.
    Eigen::VectorXd u;
    /// Nodal velocity and acceleration of the explicit path (same dof layout as
    /// u). Implicit paths leave them empty; the explicit integrator advances
    /// them inside the trial and commits them with u.
    Eigen::VectorXd v;
    Eigen::VectorXd a;

    /// Element history keyed by stable element id.
    std::unordered_map<ElementKey, ElementHistory> elements;
    /// General-contact friction/ALM history and mortar ALM history. The outer
    /// index follows the contact definition order of the discrete problem.
    ContactStateCollection contact;
    MortarStateCollection mortar;

    const ElementHistory* element(ElementKey key) const;
    ElementHistory* element(ElementKey key);
    void set_element(ElementKey key, ElementHistory history);

    const Component::C3D8LGState* reduced_history(ElementKey key) const;
    Component::C3D8LGState* reduced_history(ElementKey key);
    const Component::C3D8FullLGState* full_history(ElementKey key) const;
    Component::C3D8FullLGState* full_history(ElementKey key);
    const Component::C3D8ILGState* incompatible_history(ElementKey key) const;
    Component::C3D8ILGState* incompatible_history(ElementKey key);
};

struct CommitResult {
    bool ok = true;
    std::string error;
};

class StateManager {
public:
    /// Return the manager owned by this registry context, creating it when
    /// absent. Reusing keeps the epoch monotonic; a caller that starts a new
    /// analysis calls reset() explicitly.
    static StateManager& register_in(entt::registry& registry);
    static StateManager* find(entt::registry& registry);
    static const StateManager* find(const entt::registry& registry);
    /// Stored manager, or nullptr when the path does not use the state layer.
    static const StateManager* peek(const entt::registry& registry);

    /// Stable identity of a node/element entity; -1 when the model id is absent.
    static NodeKey node_key(const entt::registry& registry, entt::entity node);
    static ElementKey element_key(const entt::registry& registry,
                                  entt::entity element);

    /// Size the accepted state once the discrete problem is known. The two
    /// contact counts are the number of general-contact definitions and the
    /// number of mortar-contact definitions of the discrete problem.
    void bind(int ndof, std::size_t general_contacts,
              std::size_t mortar_contacts);

    /// Read-only view of the accepted state. Nothing may mutate it: the only
    /// way an analysis advances it is accept_trial(); seed() exists for
    /// initialization and restart, not for committing progress.
    const AcceptedState& accepted() const { return accepted_; }

    /// Initialization / restart entry: replace the accepted state as a whole.
    /// This is not a commit path. Any candidate built from the previous
    /// accepted state is dropped.
    void seed(AcceptedState state);

    /// Copy the accepted state into a fresh candidate. Idempotent while a
    /// trial is active (the candidate is kept, e.g. for ALM re-augmentation).
    AcceptedState& begin_trial();
    bool trial_active() const { return trial_active_; }
    AcceptedState& trial() { return trial_; }
    const AcceptedState& trial() const { return trial_; }
    /// Drop the candidate entirely; the next attempt starts from accepted().
    void discard_trial();

    /// Promote the candidate to the accepted state. Fails (leaving the
    /// accepted state untouched) when no trial is active.
    CommitResult accept_trial();

    /// New model or new preparation: forget everything and advance the epoch.
    void reset();
    std::uint64_t epoch() const { return epoch_; }

private:
    AcceptedState accepted_;
    AcceptedState trial_;
    bool trial_active_ = false;
    std::uint64_t epoch_ = 0;
};

}  // namespace state
