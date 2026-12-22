// system/state/StateManager.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "StateManager.h"

#include <utility>

#include "components/mesh_components.h"

namespace state {

const ElementHistory* AcceptedState::element(ElementKey key) const {
    const auto it = elements.find(key);
    return it == elements.end() ? nullptr : &it->second;
}

ElementHistory* AcceptedState::element(ElementKey key) {
    const auto it = elements.find(key);
    return it == elements.end() ? nullptr : &it->second;
}

void AcceptedState::set_element(ElementKey key, ElementHistory history) {
    elements[key] = std::move(history);
}

const Component::C3D8LGState* AcceptedState::reduced_history(ElementKey key) const {
    const ElementHistory* history = element(key);
    return history == nullptr ? nullptr : std::get_if<Component::C3D8LGState>(history);
}

Component::C3D8LGState* AcceptedState::reduced_history(ElementKey key) {
    ElementHistory* history = element(key);
    return history == nullptr ? nullptr : std::get_if<Component::C3D8LGState>(history);
}

const Component::C3D8FullLGState* AcceptedState::full_history(ElementKey key) const {
    const ElementHistory* history = element(key);
    return history == nullptr ? nullptr
                              : std::get_if<Component::C3D8FullLGState>(history);
}

Component::C3D8FullLGState* AcceptedState::full_history(ElementKey key) {
    ElementHistory* history = element(key);
    return history == nullptr ? nullptr
                              : std::get_if<Component::C3D8FullLGState>(history);
}

const Component::C3D8ILGState* AcceptedState::incompatible_history(ElementKey key) const {
    const ElementHistory* history = element(key);
    return history == nullptr ? nullptr
                              : std::get_if<Component::C3D8ILGState>(history);
}

Component::C3D8ILGState* AcceptedState::incompatible_history(ElementKey key) {
    ElementHistory* history = element(key);
    return history == nullptr ? nullptr
                              : std::get_if<Component::C3D8ILGState>(history);
}

const Component::C3D10LGState* AcceptedState::tet10_history(ElementKey key) const {
    const ElementHistory* history = element(key);
    return history == nullptr ? nullptr
                              : std::get_if<Component::C3D10LGState>(history);
}

Component::C3D10LGState* AcceptedState::tet10_history(ElementKey key) {
    ElementHistory* history = element(key);
    return history == nullptr ? nullptr
                              : std::get_if<Component::C3D10LGState>(history);
}

const Component::C3D20LGState* AcceptedState::hex20_history(ElementKey key) const {
    const ElementHistory* history = element(key);
    return history == nullptr ? nullptr
                              : std::get_if<Component::C3D20LGState>(history);
}

Component::C3D20LGState* AcceptedState::hex20_history(ElementKey key) {
    ElementHistory* history = element(key);
    return history == nullptr ? nullptr
                              : std::get_if<Component::C3D20LGState>(history);
}

StateManager& StateManager::register_in(entt::registry& registry) {
    if (StateManager* existing = registry.ctx().find<StateManager>()) {
        return *existing;  // 复用: epoch 连续, 由调用方决定是否 reset()
    }
    return registry.ctx().emplace<StateManager>();
}

StateManager* StateManager::find(entt::registry& registry) {
    return registry.ctx().find<StateManager>();
}

const StateManager* StateManager::find(const entt::registry& registry) {
    return registry.ctx().find<StateManager>();
}

const StateManager* StateManager::peek(const entt::registry& registry) {
    return find(registry);
}

NodeKey StateManager::node_key(const entt::registry& registry, entt::entity node) {
    if (node != entt::null && registry.valid(node) &&
        registry.all_of<Component::NodeUid>(node)) {
        return registry.get<Component::NodeUid>(node).value;
    }
    return -1;
}

ElementKey StateManager::element_key(const entt::registry& registry,
                                     entt::entity element) {
    if (element != entt::null && registry.valid(element) &&
        registry.all_of<Component::ElementUid>(element)) {
        return registry.get<Component::ElementUid>(element).value;
    }
    return -1;
}

void StateManager::bind(int ndof, std::size_t general_contacts,
                        std::size_t mortar_contacts) {
    // Equal sizes do not imply the same elements, contact order or anchor faces.
    accepted_ = AcceptedState{};
    accepted_.u = Eigen::VectorXd::Zero(ndof > 0 ? ndof : 0);
    accepted_.v = Eigen::VectorXd::Zero(ndof > 0 ? ndof : 0);
    accepted_.a = Eigen::VectorXd::Zero(ndof > 0 ? ndof : 0);
    accepted_.contact.resize_for(general_contacts);
    accepted_.mortar.resize_for(mortar_contacts);
    trial_ = AcceptedState{};
    trial_active_ = false;
}

void StateManager::seed(AcceptedState state) {
    accepted_ = std::move(state);
    // A candidate copied from the previous accepted state no longer matches.
    trial_ = AcceptedState{};
    trial_active_ = false;
}

AcceptedState& StateManager::begin_trial() {    if (!trial_active_) {
        trial_ = accepted_;
        trial_active_ = true;
    }
    return trial_;
}

void StateManager::discard_trial() {
    trial_ = AcceptedState{};
    trial_active_ = false;
}

CommitResult StateManager::accept_trial() {
    CommitResult result;
    if (!trial_active_) {
        result.ok = false;
        result.error = "state: accept_trial without an active trial";
        return result;
    }
    if (accepted_.u.size() != trial_.u.size()) {
        result.ok = false;
        result.error = "state: trial displacement size does not match the "
                       "accepted state";
        return result;
    }
    accepted_ = std::move(trial_);
    trial_ = AcceptedState{};
    trial_active_ = false;
    return result;
}

void StateManager::reset() {
    accepted_ = AcceptedState{};
    trial_ = AcceptedState{};
    trial_active_ = false;
    ++epoch_;
}

}  // namespace state
