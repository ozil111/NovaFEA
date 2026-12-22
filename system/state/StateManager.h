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
/// per-IP history, C3D8I per-IP history with the accumulated enhanced
/// deformation gradient, C3D10 per-IP history (4 Gauss points), or C3D20
/// per-IP history (27 Gauss points).
/// A different alternative means "no usable history".
using ElementHistory =
    std::variant<Component::C3D8LGState, Component::C3D8FullLGState,
                 Component::C3D8ILGState, Component::C3D10LGState,
                 Component::C3D20LGState>;

/**
 * @brief 非线性静力增量控制器的历史 (docs/state.md)
 * @details 这些量决定后续求解路径, 既不能由模型重建, 也不能由离散问题重建:
 *          保存完整已接受状态后续算必须带上它们。它们与位移、时间、增量在
 *          同一次 accept_trial() 中生效; 被拒绝的试算不得留下任何一项。
 *
 *          控制策略 (何时涨步、缩步、放弃外推) 属于分析流程; 这里只保存策略
 *          产生的历史。
 */
struct NonlinearIncrementState {
    /// 下一增量的候选步长 (涨步/缩步控制器当前值)
    double next_dt = 0.0;
    /// 连续以不超过 I_G 次平衡迭代收敛的已接受增量数
    int consecutive_fast_increments = 0;
    /// 上一已接受增量的实际步长 (增量初值外推)
    double previous_dt = 0.0;
    /// 上一已接受增量的起点位移 (增量初值外推)
    Eigen::VectorXd previous_u;
    bool has_previous_increment = false;
    /// 时间平均力统计: 已计入的已完成增量空间平均力之和与个数
    /// (与逐条重放历史的累加顺序和零通量筛选语义一致)
    double flux_sum = 0.0;
    int flux_count = 0;
};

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
    /// 非线性静力增量控制器历史 (隐式静力路径写入; 其余路径保持默认)。
    NonlinearIncrementState nonlinear;

    const ElementHistory* element(ElementKey key) const;
    ElementHistory* element(ElementKey key);
    void set_element(ElementKey key, ElementHistory history);

    const Component::C3D8LGState* reduced_history(ElementKey key) const;
    Component::C3D8LGState* reduced_history(ElementKey key);
    const Component::C3D8FullLGState* full_history(ElementKey key) const;
    Component::C3D8FullLGState* full_history(ElementKey key);
    const Component::C3D8ILGState* incompatible_history(ElementKey key) const;
    Component::C3D8ILGState* incompatible_history(ElementKey key);
    const Component::C3D10LGState* tet10_history(ElementKey key) const;
    Component::C3D10LGState* tet10_history(ElementKey key);
    const Component::C3D20LGState* hex20_history(ElementKey key) const;
    Component::C3D20LGState* hex20_history(ElementKey key);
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
