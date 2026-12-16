# NovaFEA 形式化模型（第一版）

用 Lean 4 表达 Solid Core 的准备阶段、状态层与非线性静力单个增量的控制流，作为设计评审工具。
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
| `NovaFEA/Core/Capability.lean` | 分析能力、公式注册表、遗留推导、积分规则相容、材料相容、内核绑定 |
| `NovaFEA/Core/Model.lean` | 模型声明（单元、接触、指定位移、载荷、分析与输出声明）与准备环境 |
| `NovaFEA/Core/DiscreteProblem.lean` | 离散问题（`SolvePlan`）、绑定构造、`WellFormed` / `BindsModel` 规格 |
| `NovaFEA/Core/Support.lean` | 受支持范围 `Supported` 与独立分析需求表 `Needs` |
| `NovaFEA/Semantics/Attempt.lean` | 尝试脚本 `Attempt`、策略 `Policy`、结果 `Outcome` |
| `NovaFEA/Semantics/Increment.lean` | 单增量控制流 `runIncrementAux` / `runIncrement` |
| `NovaFEA/Semantics/Prepare.lean` | 准备入口 `prepare`：拒绝项、逐项静态检查、物化离散问题 |
| `NovaFEA/Theorems/Isolation.lean` | 丢弃、重试、cutback、ALM 重解、reset |
| `NovaFEA/Theorems/Commit.lean` | 提交原子性、失败不部分写入、输出失败不回滚 |
| `NovaFEA/Theorems/Termination.lean` | 契约策略下的终止性质 |
| `NovaFEA/Theorems/DesignGaps.lean` | 修订前策略的反例与契约边界实例 |
| `NovaFEA/Theorems/Prepare.lean` | 准备正确性、完备性、绑定可解析、注册表扩展 |
| `NovaFEA/Theorems/PrepareGaps.lean` | 准备阶段的边界算例、反例与设计缺口 |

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

## 准备阶段（01 阶段）

模型（用户声明）、离散问题（`SolvePlan`）与准备入口 `prepare` 的形式化模型。
对应 `system/prepare/PrepareAnalysis.cpp`、`system/element/FormulationRegistry.cpp`、
`system/load/LoadSystem.cpp` 与 `system/parser_abaqus/AbaqusParser.cpp`。

### 模型与 C++ 的对应

| Lean | C++ |
|---|---|
| `Analysis` / `Capability` / `CapabilitySet` | `formulation::AnalysisKind`、`Capability` 位掩码 |
| `Definition` / `Registry` / `lookup` | `formulation::Definition`、`kDefinitions`、`find`（返回第一个匹配项） |
| `deriveLegacy` | `formulation::derive_legacy` |
| `integrationRuleCompatible` | `formulation::integration_rule_compatible` |
| `requires` / `capabilitiesOk` | `required_capabilities` 与 `check` 的能力判断 |
| `materialOk` / `MaterialSupported` | `check` 的材料判断 |
| `nonlinearKernelFor` / `supportsGeometryStressSource` | `nonlinear_kernel_for`、`supports_geometry_stress_source` |
| `ElementDecl.identity` | `Component::ElementFormulation`（显式）与 `ElementType` + 属性链（遗留） |
| `ElementDecl.points` | `element_integration_points`（无可用属性时回退为 1） |
| `ElementDecl.material` | 拓扑数据解析出的材料实体上两套参数组件是否存在 |
| `ContactDecl.family` | `ContactGeneral` / `ContactTie` / `ContactMortar`（输入侧只附加一个） |
| `SpcDecl` | `Component::BoundarySPC`（值与是否约束平动自由度） |
| `NodalLoadDecl.targetCount / translational` | `LoadSystem::bind_nodal_loads` 的目标数与平动分量 |
| `PressureDecl.binds` | `LoadSystem::bind_surface_pressures` 是否报错 |
| `AnalysisDecl` / `OutputDecl` | `Component::EndTime` / `FixedTimeStep` / `MinTimeStep` / `MaxTimeStep` / `ConvergenceControl` / `ExtrapolationControl` / `ExactOutputTimes` / `NumEigenvalues` / `OutputIntervalTime` |
| `Env` | 拓扑提取是否成功、自由度总数、接触/Tie 预处理是否成功 |
| `resolveElement` / `bindElement` | `formulation::resolve_element` 与 `ElementBinding` 的构造 |
| `controlOf` / `normalizedInitialDt` | `bind_nonlinear_static_control` 及其初始增量归一化 |
| `analysisSupport` / `ContactFamilySupported` | `SolvePlan::support` |
| `SpcSupportedExplicit` | 显式分析的齐次 SPC 检查 |
| `validate` / `prepare` / `buildPlan` | `prepare()` 的静态检查、拒绝累积与物化 |
| `findBinding` | `SolvePlan::binding(entt::entity)` |

### 定理清单

| 定理 | 位置 | 验证的设计性质 |
|---|---|---|
| `validate_nil_iff` | Prepare | 静态检查全部通过，当且仅当模型属于 `Supported` |
| `prepare_ok_iff` | Prepare | 准备成功 ⇔ 环境就绪、模型受支持、结果就是 `buildPlan` |
| `prepare_sound` | Prepare | 成功产生的离散问题满足 `WellFormed`，并如实绑定模型声明 |
| `prepare_complete` | Prepare | 受支持范围内的模型不会被错误拒绝 |
| `capabilitiesOk_iff` / `materialOk_iff` / `elementAccepted_iff` | Prepare | 逐项检查与独立规格等价 |
| `elementRejection_first_failure` / `elementRejection_subject` | Prepare | 拒绝项定位输入对象并报告第一个失败的检查 |
| `controlWellFormed_of_nonlinearParamsValid` | Prepare | 绑定的非线性静力控制满足合法性（含初始增量归一化） |
| `prepared_bindings_resolvable` | Prepare | 准备后每个单元的绑定都在离散问题里 |
| `prepared_lookup_resolves` | Prepare | 消费者按实体身份查找绑定一定成功 |
| `prepared_lookup_finds_binding` | Prepare | 元素身份两两不同时，查到的正是该单元的绑定 |
| `prepare_ignores_unrelated_formulation` | Prepare | 新增无关公式不改变已有模型的选择、拒绝与离散问题 |
| `baseRegistry_wellFormed` | Capability | 当前公式表名字唯一，声明提供的能力都绑定了内核 |

`prepare_sound` 的前提是注册表良构（声明提供的能力必须绑定内核）；
当前公式表满足它（`baseRegistry_wellFormed`，无公理依赖）。
精确查回原绑定还要求元素实体身份唯一。准备阶段只对非线性内核做显式复查，其余能力依赖这条表级不变量。

### 边界算例与反例

`Theorems/PrepareGaps.lean` 给出合法实例与反例：

- **正常入口算例**：`twoBlock_prepared`、`twoBlock_binds_c3d8r_from_legacy`、
  `twoBlock_plan_bindings`、`twoBlock_initial_increment_kept`
  （双块拉伸算例，1 个载荷定义对应 4 个节点绑定，两个单元绑定到 C3D8R，罚函数 Tie，齐次 SPC，非线性静力控制已绑定）。
- **同一拓扑的不同公式**：`hex8_topology_backs_two_formulations`、
  `hex8_legacy_points_select_formulation`、`hex8_c3d8_with_one_point_rejected`、
  `hex8_c3d8r_with_eight_points_rejected`。
- **缺能力却被请求**：`modal_rejects_formulation_without_mass`、
  `nonlinear_rejects_formulation_without_tangent`、`nonlinear_rejects_c3d6`、
  `explicit_rejects_formulation_without_internal_force`，以及对应的可接受实例。
- **约束家族与指定位移**：`modal_rejects_mortar_contact`、`contact_without_family_rejected`、
  `explicit_rejects_nonzero_spc`、`explicit_rejects_spc_without_translational_dof`。
- **拒绝的其它入口**：`empty_model_rejected`、`parse_error_rejected`、
  `topology_unavailable_rejected`、`materialization_failure_rejected`、
  `unbound_material_rejected`、`unknown_formulation_rejected`。
- **输入兼容与消费边界**：`legacy_without_property_falls_back_to_reduced_integration`
  （遗留单元没有可用属性时积分点数回退为 1，公式被推导为 C3D8R）、
  `legacy_unrepresentable_rule_rejected`。已有计划缺失单元时，`missing_binding_must_not_rederive` 对照了错误回退和消费者拒绝。
- **注册表扩展**：`unrelated_formula_keeps_existing_choice`、
  `new_formula_enables_previously_rejected_model`、
  `duplicate_name_depends_on_registration_order`。

### 审查后的准备契约

`Semantics/Prepare.lean` 不导入 `Core/Support.lean`。实现通过布尔检查构造拒绝项，规格通过 `Needs`、`FamilyAllowed`、`MeshCompatible`、`MaterialSupported` 和 `ParamsSupported` 等规则描述合法组合。`resolve_according_to_declaration` 对照声明名字在注册表中的查找结果。两侧共享元数据、遗留名字推导、默认值及环境输入。切线和残差分开检查，`tangent_alone_is_required` 只去掉切线。

- **公式和拓扑。** 准备按每个单元核对拓扑、节点数与积分规则。C3D8 与 C3D8I 接受 2（每方向）和 8（总点数）。以前 27 也能进入 8 点内核。C++ 用编译期断言保证注册名唯一，Lean 保留重名表的次序反例。`prepare_ignores_unrelated_formulation` 证明在表尾加入模型没有引用的名字不改变准备结果。
- **本构。** Abaqus 输入解析完成后再把密度写入已声明的本构，允许密度卡前置或后置。没有本构或同时声明两个本构时拒绝。旧的 `oldMaterialCheck` 与直接调用 `bindElement` 的反例展示歧义材料如何在 C3D8 与 C3D8R 上选到不同内核。`prepared_hyperelastic_kernel` 证明当前表中成功准备的超弹单元使用 C3D8R 超弹内核。
- **载荷。** `prepared_nodal_coverage` 证明每个定义都有平动分量和正目标数，计划绑定总数为目标数之和。C++ 按载荷实体核对，避免一个多节点定义掩盖另一个空定义。旧掩码解析会将 `rx` 中的 x 当成平动，准备阶段现拒绝这种载荷。基础加速度没有求解消费者，若 registry 中存在该组件则拒绝。JSON 未知载荷及 Abaqus 不支持的 GRAV 另有解析诊断。
- **输出和未知量。** 当前实体单元使用节点平动自由度。自由度编号由环境提供，SPC 标记与编号同尺寸。`prepared_consumer_shape` 与 `consumer_no_fallback` 约束装配和单元结果提取使用计划中的实体绑定。时间和输出间隔若给出须为有限正数。检查间隔及绑定不保证写帧成功。

### 证明范围与验证

- `prepare_complete` 假设拓扑可用、物化成功。节点目标解析、面压力绑定、自由度编号、接触与 Tie 预处理是环境输入。模型不证明几何质量、具体约束行、逐节点映射或输出量的数值正确性。输入缺 Connectivity 在 C++ 提前拒绝，Lean 以解析错误或拓扑不可用表示。材料参数的数值稳定性、接触激活、当前构形退化、收敛和 I/O 故障留给相应运行阶段。
- `prepare_sound` 的内核非空假设为 `kernelsBoundB reg = true`。注册表的能力声明本身仍需与 C++ 对照。新增公式需复核实际内核及材料适配。Lean 不证明 C++ 与模型等价。
- 在 `formal/` 运行 `lake build`。临时移除拓扑检查、载荷平动条件、输出间隔有限性时，分别由 `meshOk_iff`、`loads_ok`、`paramsOk_iff` 阻止通过。
- 在项目根目录用 .venv 运行 `python run_build_and_test.py --build --utest --itest --mode release`。针对性 GoogleTest 过滤器为 `PrepareAnalysis.*:AbaqusMaterial.*:FormulationRegistry.*:PlanRequired.*`。正常入口用 `bin/Release/NovaFEA_app.exe -i test_case/implicit/contact/tie_tension_two_block_nlgeom.jsonc --explain` 检查。
