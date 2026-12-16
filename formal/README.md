# NovaFEA 形式化模型（第一版）

用 Lean 4 表达 Solid Core 的状态层与非线性静力单个增量的控制流，作为设计评审工具。
来源讨论：`Obsidian/novafea2026121502_探索lean检查设计.md`。

本目录是独立的 lake 工程，不参与求解器构建，不依赖 Mathlib。

## 构建

```powershell
cd F:\workspace\NovaFea\formal
lake build
```

工具链固定在 `lean-toolchain`（`leanprover/lean4:v4.37.0`）。构建通过即表示全部定理已检查，
仓库内不使用 `sorry` / `axiom`。

## 目录

| 文件 | 内容 |
|---|---|
| `NovaFEA/Core/State.lean` | 状态层：`SolverState` 与 `beginTrial` / `discardTrial` / `acceptTrial` / `seed` / `reset` / `writeTrial` |
| `NovaFEA/Core/Fields.lean` | `AcceptedState` 的具体字段、尺寸检查、ALM 暂存乘子的写入与提升 |
| `NovaFEA/Semantics/Attempt.lean` | 尝试脚本 `Attempt`、策略 `Policy`、结果 `Outcome` |
| `NovaFEA/Semantics/Increment.lean` | 单增量控制流 `runIncrementAux` / `runIncrement` |
| `NovaFEA/Theorems/Isolation.lean` | 丢弃、重试、cutback、ALM 重解、reset |
| `NovaFEA/Theorems/Commit.lean` | 提交原子性、失败不部分写入、输出失败不回滚 |
| `NovaFEA/Theorems/Termination.lean` | 契约策略下的终止性质 |
| `NovaFEA/Theorems/DesignGaps.lean` | 修订前策略的反例与契约边界实例 |

## 模型与 C++ 的对应

| Lean | C++ |
|---|---|
| `SolverState.accepted` / `trial` / `epoch` | `system/state/StateManager.h:115-169` 的 `accepted_` / `trial_` + `trial_active_` / `epoch_` |
| `beginTrial` | `system/state/StateManager.cpp:119-124`（已活动时幂等返回） |
| `discardTrial` | `system/state/StateManager.cpp:126-129` |
| `acceptTrial` / `CommitError` | `system/state/StateManager.cpp:131-148`（`:138` 的尺寸检查、`:144` 的整体替换） |
| `seed` | `system/state/StateManager.cpp:112-117` |
| `reset` | `system/state/StateManager.cpp:150-155` |
| `Fields` | `system/state/StateManager.h:61-108`（`NonlinearIncrementState`、`AcceptedState`） |
| `ContactNodeState` / `MortarNodeState` | `system/contact/ContactState.h:31-56`、`:73-77` |
| `sameSize` | `StateManager.cpp:138` 的 `u.size()` 比较 |
| `stageMultiplier` | `alm_augment_if_needed` / `alm_augment_mortar` 先写 `lambda_trial` |
| `promoteStaged` | `commit_contact_state` / `commit_mortar_state` 把暂存乘子提升进候选历史 |
| `runIncrementAux` 的分支顺序 | `system/nonlinearstatic_runner.cpp:371-626` |
| `runIncrement` 的 `discardTrial; beginTrial` | `nonlinearstatic_runner.cpp:382-383` |
| `Policy.directMode` | runner 的 DIRECT 分支（`:435-469、517-521`） |
| `Policy.discardOnStepBelowMin` | `:386-392` 的 `dt_try < dt_min` 早退分支 |
| `Policy.requireAlmConverged` | `:481-526` 的 ALM 超限分支 |
| `afterCommit` | `:591-626` 的诊断与帧输出阶段 |

## 定理清单

第一阶段的八条定理

| 定理 | 位置 | 验证的设计性质 |
|---|---|---|
| `discard_preserves_accepted` | Isolation | 丢弃试算不改变已接受状态 |
| `retry_from_accepted` | Isolation | 重试从原状态开始 |
| `commit_atomic` | Commit | 历史与运动状态同时生效 |
| `alm_retry_preserves_trial` | Isolation | ALM 重试保留候选乘子 |
| `cutback_forgets_trial` | Isolation | cutback 清除候选历史 |
| `terminal_has_no_trial` | Termination | 终止时不存在活动试算（契约策略） |
| `output_failure_preserves_commit` | Commit | 输出失败不回滚已提交状态 |
| `reset_invalidates_old_state` | Isolation | reset 清空状态并递增 epoch，未建模缓存读取 |

补充定理：`accepted_is_converged`（接受以 Newton 收敛且 ALM 不适用或求值达标为前提）、`commit_atomic_fields`（逐字段同时生效）、`accept_failure_keeps_state`（提交失败不部分写入）、`acceptTrial_ok_no_trial`、`beginTrial_keeps_active_trial`、`writeTrial_preserves_accepted`、`not_converged_retries_from_accepted`、`cutback_candidate_has_no_staged`、`seed_drops_trial`、`finish_no_trial`、`commitOrFail_no_trial`、`afterCommit_preserves_state`、`finish_accepted_attempt`。

## 任意尝试序列的保证

`increment_post` 对任意策略、DIRECT 设置和有限脚本归纳。两个设计开关可以独立改变。

| 返回结果 | 已接受状态 | 活动试算 |
|---|---|---|
| 提交前失败 | 全部字段保持不变 | 仅步长低于下限且未要求清理时可能保留 |
| 输出失败 | 增量号加一 | 无 |
| 接受 | 增量号加一，Newton 报告收敛，严格策略还要求 ALM 不适用或求值达标 | 无 |
| 脚本耗尽 | 全部字段保持不变 | 可保留，表示观察中断 |

`precommit_failure_preserves_accepted` 和 `output_failure_advances_increment` 从增量入口给出前两条保证。
`terminal_has_no_trial` 与 `accepted_is_converged` 保留契约策略下的接口。

`committed_meets_requirements` 对接受和提交后输出失败统一证明候选步长达到下限、接触历史准备成功、Newton 报告收敛，严格策略还要求 ALM 不适用或求值达标。
`committed_is_numerically_eligible` 覆盖严格 ALM 策略下的每次提交，包括 DIRECT 和提交后输出失败。为此 `Failure.output` 携带已经提交的尝试。数值条件依赖脚本报告的 Newton 与 ALM 判据。
`alm_cutback_then_output_failure` 检查超限后从 4 缩步至 1，重试达标、提交、写帧失败的完整路径。

## 非线性静力接受条件

`currentPolicy` 对应修订前 runner 的两个分支，保留为反例；`contractPolicy` 落实 [状态契约](../docs/state.md#3-非线性静力的接受与失败)，C++ 已按该语义实现。两者默认关闭 DIRECT。

### ALM 超差能否接受

`nonlinearstatic_runner.cpp:481-526` 的上限是 30。脚本中前 29 次修正均超差，乘子依次为 1 到 29。
`alm_before_limit_is_still_retrying` 检查契约策略第 29 次后乘子仍在候选中。`legacy_matches_contract_through_29` 验证旧策略在此处给出相同状态。第 30 次增广写入 30 后分三种情况。

- 仍超差时，`current_accepts_without_alm_convergence` 证明修订前策略直接提交 30，没有再调用 Newton。
- 同一脚本下，`contract_rejects_unconverged_alm` 证明自动模式丢弃旧候选，从已接受状态重新开始。此处脚本耗尽，等待缩步后的输入。DIRECT 模式由 `direct_rejects_unconverged_alm` 验证终止且无活动候选。
- 若最后一次报告达标，`within_tolerance_promotes_final_multiplier` 证明严格策略提交 30，避免误用 29。

乘子和判据是独立脚本输入。这里检查调用顺序，无法据此断言新乘子的实际平衡残差超标。
严格策略允许容差内的最后一次修正。`alm_limit_restarts_or_stops` 对任意后续脚本证明自动重试与从原已接受状态重新开始等价，DIRECT 则丢弃并终止。

C++ 的 `NonlinearAcceptance.AlmLimit*` 用固定贯入构造持续超差，按 runner 日志逐轮检查同一目标的 29 次重解与第 30 次拒绝。DIRECT 只尝试 0.1，自动模式再尝试 0.025，随后 0.00625 低于下限 0.02。日志格式调整时需同步检查测试。

### ALM 求值失败

`evaluation_error_is_not_zero` 展示旧接口的风险。求值失败也满足“没有超差”，若被编码为零修正，脚本其余条件成立时就能提交。
普通接触和 Mortar 的增广接口用 `std::optional<double>` 区分有效修正量和失败。任一求值出错或判据非有限时，runner 丢弃整个候选并报告失败。缩步只处理能够判定的超差，避免反复重试缺少映射等错误。
`alm_evaluation_failure_stops` 对任意策略和后续脚本证明这个出口。`currentPolicy` 只复现原有两个控制分支，错误编码由上述反例单独模拟。
`AlmEvaluation.MissingDofMapIsNotZeroCorrection` 检查两种接口，`MortarAlmState.LaterContactFailureRejectsCandidateHistory` 检查后续接触出错。`ZeroGapPreservesStagedTrialMultiplier` 保留合法零修正。

### 步长低于下限时如何退出

`nonlinearstatic_runner.cpp:386-392` 检查候选步长。脚本先从 20 缩步至 5，下限为 10。
`current_leaves_active_trial_on_step_below_min` 和 `contract_discards_on_step_below_min` 比较完整返回值。
修订前策略保留从已接受状态复制的试算，严格策略清空试算，两者均保留原已接受状态。`below_min_stops` 对任意后续脚本和两种增量模式证明清理后立即终止。

精确输出时刻可能在下限检查后截短实际步长（`:394-414`）。`output_clip_below_min_is_allowed`
验证候选为 10、实际推进 1 时可以提交，历史步长记录 1，未涨步时下一候选仍为 10。
脚本负责给出正步长、同一目标重解时一致的步长与 ALM 适用性、缩步后的重试序列，模型不推导缩步和涨步。
C++ 侧由 `tests/state/nonlinear_acceptance_test.cpp` 的
`OutputTimeClipAcceptsStepBelowMinimum` 覆盖：候选 0.5、下限 0.4、输出时刻 0.25，
截断后的短步长提交成功，随后候选步长被剩余时间压到下限以下而终止。
`OutputFailureAfterCommitKeepsAcceptedIncrement` 覆盖提交后写帧失败：runner 报告失败，
已提交增量保留且无活动试算。

## 未建模

- `StateManager::bind()`、`register_in()` / `find()` 的 registry 语义。
- `seed()` 的重启动用途与 checkpoint 序列化（`docs/state.md` 规定检查点不在状态层内实现）。
- 准备阶段与能力组合（P6）：`Capability` / `DiscreteProblem` / `prepare_sound` 留待后续。
- 浮点语义：物理量用整数占位，Newton 与 ALM 判据由脚本给出，未证明脚本在数值上可达。
- 接触历史按从属节点平铺，未按接触定义分组；单元历史用整数代表各类载荷。
- 显式动力学路径、控制策略（涨步/缩步、外推、收敛判据）的具体数值规则。

## 限制

Lean 证明的是上述抽象模型的性质，不等于证明了 C++ 实现的正确性。模型与实现的对应关系目前靠本文件的对照表维护。
更改对应的 C++ 分支时同步复核模型和反例。可选的实现对拍只能检查所选脚本。
