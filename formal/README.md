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

## Tet4 的构形变换与内力

[定义](NovaFEA/Core/Tet4.lean)和[证明](NovaFEA/Theorems/Tet4.lean)使用 Lean 标准库的精确域算术，
覆盖四个节点的全部 12 个内力分量。可单独运行 `lake build NovaFEA.Theorems.Tet4`。
此处不依赖材料选择定理。Prepare 绑定合法算子与两个算子在相同应力下等价是两个独立命题。

- 采用 `Tet4ElementOperators.cpp` 的行边矩阵 T，前三个节点分别减第四个节点。
  用 B、b 表示参考和当前边矩阵的逆，H 表示 F 的逆转置。
  调用方需提供 T(X) B = I、b T(X+u) = I、Fᵀ H = I 及 P = det(F) σ H。
- `edges_current` 从四个梯度和试位移推出 T(X+u) = T(X) Fᵀ。
  `gradients_current` 推出 g = H G（逐节点列向量），`volume_current` 推出 v = det(F) V₀。
  `tl_eq_ul` 用 `contraction_eq` 得到 V₀ P G = v σ g。没有把梯度或体积变换预设为前提。
- `Shear.valid` 用有理数检查拉伸叠加剪切，`Shear.wrong_transpose` 展示漏掉转置时第一节点 y 内力的错误。

**适用边界**　对应 C++ 时要求两构形均通过几何检查且 det(T) < 0，此时有向体积 −det(T)/6 与当前体积绝对值公式相符。
证明不校验几何准入、数值求逆、本构适配器、切线、状态更新或浮点实现。
它比较同一应力的两种表示，不能据此互换 Hughes–Winget 和 Hyperfoam。
C++ 层由 `Tet4OperatorRegression.UlAndTlInternalForcesAgreeForSameStress` 做独立数值对照。

## 目录

| 文件 | 内容 |
|---|---|
| `NovaFEA/Core/State.lean` | 状态层：`SolverState` 与 `beginTrial` / `discardTrial` / `acceptTrial` / `seed` / `reset` / `writeTrial` |
| `NovaFEA/Core/Fields.lean` | `AcceptedState` 的具体字段、尺寸检查、ALM 暂存乘子的写入与提升 |
| `NovaFEA/Core/Capability.lean` | 分析能力、公式注册表、遗留推导、积分规则相容、材料相容、内核绑定 |
| `NovaFEA/Core/Model.lean` | 模型声明（单元、接触、指定位移、载荷、分析与输出声明）与准备环境 |
| `NovaFEA/Core/DiscreteProblem.lean` | 离散问题（`SolvePlan`）、绑定构造、`WellFormed` / `BindsModel` 规格 |
| `NovaFEA/Core/Support.lean` | 受支持范围 `Supported` 与独立分析需求表 `Needs` |
| `NovaFEA/Core/Quantity.lean` | 物理量与构形：输入坐标、参考构形、位移、节点力、当前与候选构形 |
| `NovaFEA/Core/Identity.lean` | 标识与作用域：输入标签、实体句柄、方程号、局部索引、模型世代；重编号与按稳定标识读取 |
| `NovaFEA/Core/Geometry.lean` | 参考几何与 Tie ADJUST：约束行、调整、还原与重复准备 |
| `NovaFEA/Core/Derived.lean` | 派生数据、模型世代与读取条件 |
| `NovaFEA/Core/Operator.lean` | 算子契约：层与槽位、读写范围、局部贡献归约、失败传播、写入序列的读数刻画 |
| `NovaFEA/Semantics/Attempt.lean` | 尝试脚本 `Attempt`、策略 `Policy`、结果 `Outcome` |
| `NovaFEA/Semantics/Increment.lean` | 单增量控制流 `runIncrementAux` / `runIncrement` |
| `NovaFEA/Semantics/Prepare.lean` | 准备入口 `prepare`：拒绝项、逐项静态检查、物化离散问题 |
| `NovaFEA/Semantics/Scope.lean` | 会话：作废上一份离散问题、准备、重新导入、切换分析、提交镜像 |
| `NovaFEA/Semantics/Evaluate.lean` | 求值链：单元（路径相关材料）、接触、ALM 增广、接触历史提交、载荷与约束算子 |
| `NovaFEA/Theorems/Isolation.lean` | 丢弃、重试、cutback、ALM 重解、reset |
| `NovaFEA/Theorems/Commit.lean` | 提交原子性、失败不部分写入、输出失败不回滚 |
| `NovaFEA/Theorems/Termination.lean` | 契约策略下的终止性质 |
| `NovaFEA/Theorems/DesignGaps.lean` | 修订前策略的反例与契约边界实例 |
| `NovaFEA/Theorems/Prepare.lean` | 准备正确性、完备性、绑定可解析、注册表扩展 |
| `NovaFEA/Theorems/PrepareGaps.lean` | 准备阶段的边界算例、反例与设计缺口 |
| `NovaFEA/Theorems/Renumbering.lean` | 置换不变性：绑定与可观察结果按同一映射变换 |
| `NovaFEA/Theorems/Reprepare.lean` | 重复准备等价与旧数据隔离 |
| `NovaFEA/Theorems/ScopeGaps.lean` | 02 阶段的合法实例与反例 |
| `NovaFEA/Theorems/Composition.lean` | 算子组合安全：已接受只读、失败不部分提交、写入不越界、独立算子可交换、cutback 后重求值 |
| `NovaFEA/Theorems/CompositionGaps.lean` | 03 阶段的合法实例与反例 |
| `NovaFEA/Core/Control.lean` | 分析流程控制：候选步长、精确输出时刻截断、缩步与涨步、增量初值外推、完成判定 |
| `NovaFEA/Core/Output.lean` | 结果帧、索引、采样网格与“失败帧不入索引” |
| `NovaFEA/Semantics/Step.lean` | 单个增量的控制流（步长由控制器决定）、重试预算度量 |
| `NovaFEA/Semantics/Analysis.lean` | 完整分析流程：多增量循环、帧输出、收尾交付、分析入口 |
| `NovaFEA/Semantics/Explicit.lean` | 显式动力学：u/v/a 与时间、增量一次提交，镜像在提交后写入 |
| `NovaFEA/Semantics/OneShot.lean` | 一步完成型分析（线性静力、模态）的完成条件 |
| `NovaFEA/Theorems/Progression.lean` | 增量单调、拒绝不推进控制器历史、终止无候选、失败帧不入索引、终止性 |
| `NovaFEA/Theorems/ProgressionGaps.lean` | 04 阶段的合法实例与反例 |
| `NovaFEA/Core/Checkpoint.lean` | 检查点：稳定键、按稳定标识保存与恢复、废弃暂存数值的规范化、形状前提 |
| `NovaFEA/Core/Linear.lean` | 有限维精确算术线性代数：有限求和、点积、矩阵向量乘、对称、二次型、正定、恒等矩阵 |
| `NovaFEA/Core/Assembly.lean` | 局部贡献与整体装配：条目（三元组）累加、顺序无关、装配保持虚功、单元散射 |
| `NovaFEA/Core/Transform.lean` | 固定仿射变换 `u = T q + c`：`Tᵀ K T`、`Tᵀ (f − K c)`、伴随、对称、正定与满列秩、选择矩阵 |
| `NovaFEA/Core/TieElim.lean` | Tie 约束行到 `T` 的构造：保留未知量、`u0` 偏置、满列秩、恢复位移满足约束行 |
| `NovaFEA/Core/Penalty.lean` | 罚函数 Tie `K + k GᵀG`：保持对称与正定、能量分解 |
| `NovaFEA/Theorems/Mechanics.lean` | 06 阶段定理：装配与约束变换的组合、重复装配、罚函数性质、模态同一变换 |
| `NovaFEA/Theorems/MechanicsGaps.lean` | 06 阶段的合法实例与反例 |
| `NovaFEA/Core/Dependency.lean` | 字段引用 `FieldRef`、`Fields.observe`、消费者读取声明、必须保存与不保存的分类 |
| `NovaFEA/Semantics/Restart.lean` | 续算入口：相容性检查、恢复状态、隐式静力与显式续算 |
| `NovaFEA/Theorems/Restart.lean` | 保存-恢复往返、恢复状态无暂存、可观察等价、续算一致、跨进程重编号、不兼容拒绝 |
| `NovaFEA/Theorems/RestartGaps.lean` | 05 阶段的合法实例与反例 |
| `NovaFEA/Theorems/Extension.lean` | 07 阶段扩展 A：同拓扑新公式 C3D8I 的逐层演练（回放 `547a075`、`a105300`） |
| `NovaFEA/Theorems/ExtensionContact.lean` | 07 阶段一般接触 ALM 乘子的增广、失败与续算（回放 `8d743cb`） |
| `NovaFEA/Theorems/ExtensionHistory.lean` | 07 阶段扩展 B：单元历史（累计 F̄）的逐层演练（回放 `b496cb7`） |
| `NovaFEA/Theorems/FailureSemantics.lean` | 单元求值失败契约：几何/运动学/凝聚/材料分类、构形到 fatal/retryable 的映射、fatal 优先与失败不提交候选 |
| `CONTRACT_INDEX.md` | 契约索引：从「我要改什么」到「查哪个定义、证明什么、跑哪些测试」 |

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
  `nonlinear_rejects_c3d6`、`explicit_rejects_formulation_without_internal_force`，
  以及对应的可接受实例（`nonlinear_accepts_c3d10`、`nonlinear_accepts_c3d20`）。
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
- **本构。** Abaqus 输入解析完成后再把密度写入已声明的本构，允许密度卡前置或后置。没有本构或同时声明两个本构时拒绝。旧的 `oldMaterialCheck` 与直接调用 `bindElement` 的反例展示歧义材料如何在 C3D8 与 C3D8R 上选到不同内核。`prepared_hyperelastic_kernel` 证明当前表中成功准备的超弹单元使用 C3D8R 或 C3D8 超弹内核。
- **载荷。** `prepared_nodal_coverage` 证明每个定义都有平动分量和正目标数，计划绑定总数为目标数之和。C++ 按载荷实体核对，避免一个多节点定义掩盖另一个空定义。旧掩码解析会将 `rx` 中的 x 当成平动，准备阶段现拒绝这种载荷。基础加速度没有求解消费者，若 registry 中存在该组件则拒绝。JSON 未知载荷及 Abaqus 不支持的 GRAV 另有解析诊断。
- **输出和未知量。** 当前实体单元使用节点平动自由度。自由度编号由环境提供，SPC 标记与编号同尺寸。`prepared_consumer_shape` 与 `consumer_no_fallback` 约束装配和单元结果提取使用计划中的实体绑定。时间和输出间隔若给出须为有限正数。检查间隔及绑定不保证写帧成功。

### 证明范围与验证

- `prepare_complete` 假设拓扑可用、物化成功。节点目标解析、面压力绑定、自由度编号、接触与 Tie 预处理是环境输入。模型不证明几何质量、具体约束行、逐节点映射或输出量的数值正确性。输入缺 Connectivity 在 C++ 提前拒绝，Lean 以解析错误或拓扑不可用表示。材料参数的数值稳定性、接触激活、当前构形退化、收敛和 I/O 故障留给相应运行阶段。
- `prepare_sound` 的内核非空假设为 `kernelsBoundB reg = true`。注册表的能力声明本身仍需与 C++ 对照。新增公式需复核实际内核及材料适配。Lean 不证明 C++ 与模型等价。
- 在 `formal/` 运行 `lake build`。临时移除拓扑检查、载荷平动条件、输出间隔有限性时，分别由 `meshOk_iff`、`loads_ok`、`paramsOk_iff` 阻止通过。
- 在项目根目录用 .venv 运行 `python run_build_and_test.py --build --utest --itest --mode release`。针对性 GoogleTest 过滤器为 `PrepareAnalysis.*:AbaqusMaterial.*:FormulationRegistry.*:PlanRequired.*`。正常入口用 `bin/Release/NovaFEA_app.exe -i test_case/implicit/contact/tie_tension_two_block_nlgeom.jsonc --explain` 检查。

## 物理语义、身份与重新准备（02 阶段）

物理量与构形、对象身份与作用域、参考几何的调整与还原、派生数据的读取条件。
对应 `data_center/components/mesh_components.h`、`data_center/DofMap.h`、
`system/contact/ContactState.h`、`system/contact/TieMortarPreprocessor.cpp`、
`system/prepare/PrepareAnalysis.cpp` 的 `discard_preparation` 与
`system/state/StateManager.*`。

### 模型与 C++ 的对应

| Lean | C++ |
|---|---|
| `InputCoord` / `RefCoord` / `Displacement` / `NodalForce` | `Component::InputPosition` / `Position` / `Displacement`、`AcceptedState::u`、节点力组件 |
| `currentOf` / `trialOf` / `displacementOf` | `Position + Displacement`、`Position + u_trial`（当前构形不单独存储） |
| `NodeUid` / `ElementUid` | `Component::NodeUid` / `ElementUid`（输入标签） |
| `EntityId` | `entt::entity`（进程内句柄） |
| `Equation` | `DofMap::node_to_dof_index` 的起始方程号 |
| `NodeScope` / `readNode` | 标签 → 句柄 → 方程号 → 存储位置；`StateManager::node_key`  提供转换接口 |
| `Renumbering` / `renumberScope` / `renumberEntities` / `renumberBoth` | C++ 目前没有方程重编号或实体重排能力 |
| `HistoryEntry` / `readByUid` | `AcceptedState::elements`（键为 `ElementUid`） |
| `readByIndex` / `readIpByIndex` | `ContactStateCollection::per_contact` 的外层下标、`ContactNodeState::anchor_face` |
| `IpHistory` / `readIp` | `C3D8FullLGState` / `C3D8ILGState` 的按积分点载荷 |
| `TieRow` / `applyRow` / `applyRows` | `TieMortarData::Row`、`tiemortar::relocate_slave_nodes`（Eq.26，alpha = 1） |
| `Geometry` / `adjust` / `restore` | `Position` / `PreAdjustPosition` 的写入与还原 |
| `prepareGeometry` | `prepare()` 开头的还原加上 `apply_tie_adjust` |
| `Derived` / `readDerived` / `Cache.read` | `registry.ctx()` 的派生数据与节点镜像；C++ 用所有权和生命周期隔离，DOF 表另校验实体版本 |
| `Session.invalidate` | `discard_preparation`（丢弃派生数据、还原几何、`StateManager::reset`、移除镜像） |
| `Session.reimport` | `DataContext::clear` 与 `data::reset_derived` |
| `Session.bumpOnly` | 修订前策略：只递增 `epoch_`，不清空也不校验 |
| `Session.commit` | `accept_trial()` 之后写入节点镜像 |

### 定理清单

| 定理 | 位置 | 验证的设计性质 |
|---|---|---|
| `displacementOf_currentOf` | Quantity | 当前构形可由参考构形与位移重建 |
| `currentOf_add` | Quantity | 位移是相对参考构形的总位移，不是增量 |
| `readNode_renumber` | Identity | 方程号重编号不改变按稳定标识读到的值 |
| `readNode_renumber_entities` | Identity | 句柄重编号不改变按稳定标识读到的值 |
| `readNode_renumber_both` | Identity | 句柄与方程号同时重编号，读数仍不变 |
| `renumberScope_legal` / `renumberEntities_legal` | Identity | 合法置换保持作用域链单射 |
| `readByUid_of_unique` / `readByUid_perm_invariant` | Identity | 按稳定标识读历史与容器顺序无关 |
| `restore_adjust` / `prepareGeometry_idempotent` | Geometry | 还原后再调整等价于还原；重复准备得到同一参考几何 |
| `readDerived_none_of_ne` / `readDerived_some_iff` | Derived | 读取要求模型、世代与版本均匹配 |
| `stale_unreadable` / `cache_read_stale_empty` | Derived | 世代推进后旧数据不可读，即使仍留在容器里 |
| `cache_read_current` | Derived | 合法读取只返回当前世代的数据 |
| `resolveElement_renameDecl` / `bindElement_renameDecl` | Renumbering | 公式解析不依赖句柄；绑定按同一置换变换 |
| `buildPlan_renameModel` | Renumbering | 重编号后的模型准备出的绑定列表是原列表按同一置换变换 |
| `findBindingIn_map_rename` / `findBinding_rename` | Renumbering | 消费者按句柄查找绑定，重编号前后一一对应 |
| `renumbering_preserves_legal` | Renumbering | 置换保持作用域链合法 |
| `prepare_geometry_idempotent` | Reprepare | 会话层面重复准备得到同一参考几何 |
| `invalidate_clears_state` / `reimport_starts_from_declarations` / `switchAnalysis_drops_state` | Reprepare | 重新准备、重新导入、切换分析都不继承旧状态与旧派生数据 |
| `stale_scope_unreadable_after_invalidate` / `stale_mirror_unreadable_after_invalidate` | Reprepare | 旧映射与旧镜像无法通过读取条件 |
| `bumpOnly_reads_nothing_stale` | Reprepare | 保留旧数据但校验标记时，世代变化足以阻止读取 |
| `session_reads_are_current` | Reprepare | 会话读到的映射与镜像都产生于当前世代 |
| `commit_mirror_matches_accepted` / `invalidate_hides_previous_commit` | Reprepare | 镜像与权威状态同世代一致；重新准备后先前的提交不可见 |
| `trial_matches_current_on_accept` / `residual_balance` | Quantity | 同一位移对应的试算和接受坐标一致，残差加内力等于外力 |
| `prepare_renameModel` / `residual_renumber` | Renumbering | 完整计划随实体映射变换，拒绝列表不变，力向量同步置换后残差读数不变 |
| `readIp_perm` | Identity | 单元标签唯一时任意重排保持积分点读数，包括查询失败 |
| `foreign_unreadable` / `old_caches_rejected` | Reprepare | 拒绝其他模型的同代数据，以及重新导入或切换分析前的缓存 |
| `prepare_commit_fresh` / `commit_replaces_mirror` | Reprepare | 准备并提交后缓存无未来条目，再次提交仅更新镜像版本 |
| `reprepare_from_input` / `failed_prepare_cleanup` | Reprepare | 换行和映射后仍从输入构形准备，部分物化失败后还原为失效状态 |
| `observe_after_commit` / `observe_wrong_field` | Reprepare | 已接受场与当前映射同时有效时可查询，拒绝其他版本的向量 |

### 合法实例与反例

`Theorems/ScopeGaps.lean`：

- **合法实例**：`twoBlock_reads`（双块拉伸算例按稳定标识读节点 5、11 的位移）、
  `twoBlock_unmapped_node`、`shiftScope_legal`（前提可满足）、
  `swapRenumbering_legal`、`twoBlock_reads_after_renumbering`（重编号后读数不变）、
  `uid_read_is_order_independent`、`ip_read_is_order_independent`、
  `reprepare_keeps_geometry`、`adjust_moves_reference_not_input`、
  `guarded_read_depends_on_generation`。
- **反例**：`collapsing_is_illegal` / `collapsing_breaks_invariance` / `collapsing_scope_is_illegal`
  （把方程号压到同一处的“重编号”破坏读数不变性与单射）、
  `double_adjust_moves_again`（不还原就再次 ADJUST，从节点被二次移动）、
  `index_read_mismatches`（按容器下标读历史，重排后错配）、
  `ip_index_read_mismatches`（只按积分点序、丢掉单元身份）、
  `same_generation_collision`（仅检查世代会放行其他模型的映射）、
  `cross_model_mirror_leak` / `cross_model_scope_leak`（不校验世代时跨模型复用相同编号）、
  `stale_data_rejected_after_reimport`（契约读取下旧镜像与旧映射都被拒绝）。

### 证明范围与验证

- Lean 证明的是读数在合法置换下的不变性、重复准备的几何幂等性，以及读取条件对旧数据的拒绝。
  节点目标解析、实际编号、接触集合顺序、几何合法性校验与数值结果都是环境输入；模型不证明 C++ 与 Lean 等价。
- 合法置换的前提是显式的（`Renumbering.Legal`）。去掉这条前提后不变性无法证明：
  临时把 `Renumbering.Legal` 改成 `True`，`Renumbering.injective`、`readNode_renumber`、
  `readNode_renumber_entities`、`readNode_renumber_both`、`Renumbering.bwd_injective` 全部失败。
- 通过 `lake env lean --stdin` 临时只比较世代、冻结提交版本、漏改实体句柄、颠倒内外力，分别破坏 `readDerived_none_of_ne`、`commit_replaces_mirror`、`bindElement_renameDecl`、`residual_balance`。在 `formal/` 运行 `lake build` 并从根模块检查定理公理依赖。
- C++ 验证沿用 01 的 Release 命令。定向过滤器为 `PrepareAnalysis.*:StateManager.*:RepeatSolve.*:TiePreprocessor.*:PlanRequired.*`。双块拉伸的 penalty tie 提供实际位移，mortar ADJUST 由 `TiePreprocessor` 单独覆盖。

### 作用域与实现边界

- `Index` 区分节点标签、单元标签、局部节点序和积分点序。实体、方程与世代用自然数表示，分别经映射和标记传递。01 的单元声明仍使用数字标签。置换证明假定公式、输入标签及物化环境不随句柄变化。求解器没有任意方程置换接口。
- `Stamp` 假定独立 registry 的 owner 唯一，世代单调，计划用版本 0，镜像按提交递增。行、映射和向量由当前生产者生成，模型不识别伪造标记或把旧值重新标成新值。几何模型使用整数、单分量和给定约束行，不验证投影算法。
- C++ 用 registry 内当前对象实现这个边界。完整导入销毁管理器，epoch 仅在管理器内部连续。DOF 表按槽位存储并核对完整句柄。裸句柄没有 registry 身份，不能跨模型传递。直接构造的独立拓扑由提供方维护，从声明提取的拓扑随准备重建。
- 片段解析前作废旧计划，失败不撤销输入修改。准备失败清除部分产物并还原 ADJUST。幂等保证覆盖 `prepare()`，底层 mortar 构造器要求调用方提供未调整的几何。penalty tie 不执行该调整。线性静力直接写位移组件，重新准备同样清除它。
- 接触序和面序仅在同一冻结计划内有效。重新绑定清空历史，跨重排续算需要另行定义稳定键与迁移规则。本阶段不证明跨进程恢复，也不证明 C++ 与 Lean 等价。

## 算子契约与组合安全（03 阶段）

求值链上的算子：物理输入、作用域、读写范围、历史依赖、局部贡献与失败传播。
对应 `NonlinearAssembly.cpp`（单元算子与试算写回）、`ImplicitContact.cpp`（接触装配、
ALM 增广与历史提交）、`NonlinearStaticConstraints.cpp` 的 `build_force_vector_at`（载荷）、
`ImplicitContact::assemble_tie`（罚 tie 约束）与 `StateManager`（唯一提交边界）。

### 模型与 C++ 的对应

| Lean | C++ |
|---|---|
| `Layer.accepted` / `.candidate` | `StateManager::accepted()` / `trial()` |
| `SolverState.read` | `assemble_nonlinear` 的 `trial != nullptr ? trial->contact : accepted.contact` |
| `Slot.element` | `AcceptedState::elements`（键为 `ElementUid`）与 `trial->set_element` |
| `Slot.contact` / `.staged` | `ContactNodeState::normal_lambda` / `lambda_trial` + `lambda_trial_valid` |
| `Slot.mortar` | `MortarNodeState::lambda` |
| `Assembled` / `addContrib` | `F_int` 的逐自由度累加与 `setFromTriplets` 的重复项求和 |
| `applyWrites` / `lastWrite` | 覆盖写入序列；同一槽位后写覆盖先写 |
| `Operator.reads` / `.writes` | 算子声明的读写范围 |
| `Operator.Contract` | 写范围约束实际写入；读范围约束输出（框架条件） |
| `applyOp` / `runOps` | `evaluate` 中的逐算子调用；失败即返回 `kFatal` / `kCutback` |
| `elementOp` | 阶段1 纯计算 + 阶段2 `write_trial`；`geom_ok = false` 触发 cutback |
| `contactOp` | `assemble_contact`：读状态与试位移的纯函数，不写历史 |
| `almAugmentOp` | `alm_augment_if_needed`：只写候选的暂存乘子 |
| `prepareContactHistory` | `commit_contact_state` 的乘子提升（仍在候选内） |
| `loadOp` / `tiePenaltyOp` | `build_force_vector_at` / `assemble_tie`：纯贡献，行非法时失败 |
| `evaluateAttempt` | `discard_trial(); begin_trial();` 与 `F_int.setZero`、`reset_external_forces` |
| `Independent` / `ObsEq` | 交换次序所需的独立性前提；可观察结果（已接受状态、候选读数、装配值） |

### 定理清单

| 定理 | 位置 | 验证的设计性质 |
|---|---|---|
| `applyOp_preserves_accepted` / `runOps_preserves_accepted` | Composition | 任意算子序列（含中途失败）都不改已接受状态 |
| `runOps_ok_accepted` / `evaluateAttempt_preserves_accepted` | Composition | 成功的求值链与一次试算求值都不推进已接受状态 |
| `applyOp_failed_atomic` | Composition | 算子失败时不写候选、不累加贡献、不产生状态 |
| `runOps_failure_yields_nothing` | Composition | 链中途失败时不返回任何可提交的部分结果 |
| `failure_then_cutback_starts_from_accepted` | Composition | 失败后丢弃再试算，候选恰为已接受状态（复用 00 的 `retry_from_accepted`） |
| `chain_commit_is_atomic` | Composition | 求值链之后的提交仍是整体提升（复用 00 的 `commit_atomic`） |
| `read_writeTrial_applyWrites_of_ne` | Composition | 不落在读取槽位上的写入不改变该读取 |
| `body_after_disjoint_writes` | Composition | 别的算子写下的槽位不在本算子读范围内时，本算子输出不变 |
| `applyOp_no_hidden_write` | Composition | 满足契约的算子不会改动声明范围之外的候选历史 |
| `Fields.readSlot_applyWrites` | Operator | 写入序列后的读数：写过则取最后一次（槽位须存在），否则不变 |
| `readSlot_applyWrites_comm` | Operator | 槽位两两不同的两组写入可交换 |
| `contribOf_append` / `addContrib_comm` / `addContrib_assoc` | Operator | 共享归约可交换、可结合 |
| `independent_ops_commute` | Composition | 独立算子交换次序后结果可观察等价 |
| `runOps_congr` | Composition | 已接受状态与候选相同时，同一条链给出相同结果 |
| `reevaluation_after_cutback_depends_only_on_accepted` | Composition | cutback 后重新求值只取决于已接受状态，与被丢弃的旧候选无关 |
| `cutback_candidate_reads_accepted` | Composition | cutback 后的候选层读到的就是已接受历史 |
| `elementOp_contract` 等五条 | Evaluate | 单元、接触、ALM 增广、载荷与约束算子满足契约 |

### 合法实例与反例

`Theorems/CompositionGaps.lean`：

- **合法实例**：`twoBlock_chain_runs`、`twoBlock_chain_preserves_accepted`、
  `twoBlock_shared_reduction`（两个单元与接触对方程 1 的贡献相加）、
  `twoBlock_element_writes_candidate`（单元历史只写候选）、
  `element_reads_accepted_not_candidate`（单元读已接受层）、
  `contact_reads_candidate_staged`（ALM 增广后接触读到暂存乘子）、
  `twoBlock_elements_independent` / `twoBlock_elements_commute`、
  `pure_contributions_commute`。
- **隐式写入历史**：`contract_write_stays_in_candidate` 对照
  `implicit_history_survives_cutback`（写入同时落到已接受状态时，cutback 擦不掉它）；
  `sneakyOp_violates_contract`（未声明的写入被契约识别）。
- **重复装配**：`duplicate_assembly_doubles`（同一算子两次应用贡献翻倍）、
  `unreset_buffer_double_counts`（缓冲不清零会重复计入）、
  `fresh_evaluation_starts_empty`（一次试算求值从空缓冲开始）。
- **冲突写入**：`conflicting_writes_not_independent`、
  `conflicting_writes_order_matters`（后写覆盖先写，结果依赖次序）。
- **cutback 不丢弃候选**：`retry_without_discard_reads_staged` 对照
  `cutback_forgets_staged`（不丢弃会读到被拒绝候选里的暂存乘子）。
- **失败传播**：`contact_failure_stops_chain`、`failed_chain_keeps_accepted`。

### 证明范围与验证

- 算子契约只约束读写范围、失败传播与归约方式；数值内容由调用方以“内核”参数给出，
  模型不证明任何数值结果。装配值用 `Int` 占位，共享归约的可交换性依赖整数加法，
  不代表浮点累加顺序无关（逐位可复现是 P7 的单独契约）。
- 写入只覆盖已有槽位，不新增条目（槽位存在是模型前提）；
  C++ 的 `set_element` 与接触状态表会按需新增条目，模型把这条留给 05 阶段的重启动键讨论。
- 试位移作为算子输入传入，不作为槽位；规定位移与 mortar 消元行作用在试位移上，
  属于推进阶段（04 阶段）。显式路径的力在已接受构形上求值，模型里对应读已接受层。
- 在 `formal/` 运行 `lake build`（59 项），根导入覆盖全部新模块；关键定理的
  `#print axioms` 只有 `propext`、`Classical.choice`、`Quot.sound` 或无依赖，
  没有 `sorry` 与自设公理。
- 破坏性验证（`lake env lean` 临时副本，不改仓库文件）：
  把写入同时落到已接受状态，则“应用算子不改变已接受状态”不成立；
  去掉契约中“实际写入在声明范围内”一条，`sneakyOp` 通过弱契约并确实隐藏写入；
  把候选层改成读已接受状态，则 ALM 增广后的暂存乘子读不到。
- C++ 未改动。定向回归
  `bin/Release/novafea_tests.exe --gtest_filter="NonlinearAcceptance.*:AlmEvaluation.*:MortarAlmState.*:StateManager.*:TiePreprocessor.*"`
  42/42 通过；正常入口
  `NovaFEA_app.exe -i test_case/implicit/contact/tie_tension_two_block_nlgeom.jsonc --explain`
  给出 2 个 C3D8R、48 自由度、12 个约束自由度与罚函数 Tie。

### 03 审查补充约定

`evaluateAttempt` 接受带证明的 `AssemblyPlan`。`runOps` 保留为底层语义，允许构造反例。一次装配按算子种类和绑定标识区分贡献来源。同一来源只能出现一次，候选槽位只能有一个写者。不同来源允许向同一方程归约。ALM 重解另起一轮装配，保留本次试算候选。单元从已接受历史积分，接触读取候选内的暂存乘子。成功准备提交时统一用 00 的 promoteStaged 提升并清除暂存标志。局部失败必须使整轮结果不可提交，内部工作区允许残留，runner 负责丢弃。

- `twoBlockPlan` 和 `checked_chain_runs` 验证合法计划可执行。`duplicate_rejected`、`conflict_rejected`、`hiddenRead_rejected` 分别排除重复来源、多个写者和通过失败分支偷读历史。单个算子返回的写列表也须无重复。绑定身份和内核内部贡献的正确性仍由调用方保证。
- `local_failure_propagates` 覆盖任意成功前缀和任意后缀。`prepared_commit_no_staged` 要求经 `prepareContactHistory` 后成功接受，普通和 mortar 暂存标志均已清除。旧的只复制乘子策略保留在 `legacy_leaks_staged`。接触分离、摩擦与接受判据不由该定理保证。
- 双块 Lean 示例额外加入一般接触以检查共享归约。JSONC 算例只有罚 tie。C++ 可在装配失败时保留局部结果，Newton 和 runner 在试算边界拒绝并丢弃。

## 完整分析流程与跨步推进（04 阶段）

从单个增量扩展到完整分析步、跨步衔接与多种分析流程：把候选步长、输出时刻截断、
缩步与涨步、初值外推和完成判定从脚本移回控制流，环境只提供本轮数值结果。

对应 `system/nonlinearstatic_runner.cpp`（增量循环、涨步/缩步、输出时刻截断、帧输出与收尾）、
`system/nonlinearstatic/NonlinearStaticOutput.cpp`（帧索引）、`system/nonlinearstatic/NonlinearNewton.cpp`
（增量初值外推）、`system/explicit_runner.cpp` 与 `system/explicit/ExplicitSolver.cpp`（显式 u/v/a 与镜像）、
`system/linearstatic_runner.cpp` 与 `system/modal_runner.cpp`（一步完成型分析）。

### 模型与 C++ 的对应

| Lean | C++ |
| --- | --- |
| `Control` | `prepare::NonlinearStaticControl` 及其输出设置（准备阶段绑定） |
| `Control.finished` | `while (accepted.time < endtime - time_done_tol)` |
| `Control.candidateDt` | `dt_try = min(dt_candidate, endtime - t)` |
| `Control.nextOutput` / `clipStep` | `next_output_time` 与输出时刻截断（只缩短本次尝试） |
| `cutbackDt` / `growDt` / `Control.grows` | `kCutbackFactor`、`kIncreaseFactor`、`kIncreaseIterations` 与涨步判断 |
| `Control.nextControl` / `commitFields` | 提交边界对 `trial.nonlinear` / `trial.time` / `trial.increment` 的赋值 |
| `Control.extrapolates` / `extrapolate` / `initialGuess` | `NonlinearNewton.cpp` 的 `extrapolated` 与线性外推初值 |
| `StepEnv.report` | `run_newton_attempt`、ALM 增广、`commit_contact_state` 的可观察结果 |
| `StepEnv.frameOk` / `collectionOk` | `output_frame_if_due`、`write_final_frame_if_needed` / `write_pvd` / `write_contact_csv` |
| `Ledger` / `appendFrame` / `frameDue` | `frame_records_`、`output_index_`、`next_output_time_`、`is_requested_output_time` |
| `runStepAux` / `runStep` | 增量循环与 `discard_trial(); begin_trial();` |
| `runAnalysisAux` / `deliver` / `startRun` | 增量外层循环、收尾输出、`reset()` + `bind()` + `seed()` + `begin_frame_series` |
| `explicitStep` / `integrateFields` / `explicitStepRun` | 显式一步：候选上积分 u/v/a、`accept_trial()`、提交后 `write_mirrors` |
| `runOneShot` | 线性静力与模态的完成条件（不使用状态层） |

### 定理清单

| 定理 | 位置 | 验证的设计性质 |
| --- | --- | --- |
| `step_post` | Progression | 步长下限为正、容差非负时，对任意环境和重试预算，接受时试算结束、时间与增量号一起推进、实际步长为正且不超过候选步长、控制器历史记录本增量起点；终止失败保留已接受状态且不留活动试算 |
| `rejection_keeps_controller_history` | Progression | 被拒绝的试算（终止失败、预算耗尽）不推进控制器历史 |
| `step_accepted_advances` | Progression | 接受一次增量后时间严格前进、增量号加一 |
| `step_terminates` | Progression | 步长下限为正时，重试预算有可计算的充分界（`retryMeasure`），控制流不会耗尽预算 |
| `analysis_terminates` | Progression | 步长下限为正、容差非负、候选步长有界、预算足够时，完整分析必定交付结果或明确失败 |
| `analysis_time_monotone` | Progression | 已接受时间与增量号在整个分析过程中单调不减 |
| `analysis_terminal_no_trial` | Progression | 终止时不存在活动试算（预算耗尽除外） |
| `analysis_frameFailed_not_indexed` | Progression | 写帧失败时失败帧不进入结果索引 |
| `delivered_requires_finished` | Progression | 报告交付结果时已接受时间满足终点容差 |
| `startState_fresh` / `startRun_fresh` | Progression | 分析入口从空状态开始、世代递增，不继承上一次分析的运动状态与历史 |
| `explicitStep_committed` / `explicit_mirror_after_commit` | Progression | 显式 u/v/a 与时间、增量一次提交；镜像只在提交后由已接受状态写入；加速度来自已接受构形 |
| `explicit_terminates` | Progression | 步长为正时显式时间循环在可计算的步数内终止 |
| `runOneShot_completed_iff_linear` / `runOneShot_completed_iff_modal` | Progression | 一步完成型分析按自身完成条件判定 |

### 合法实例与反例

`Theorems/ProgressionGaps.lean`：

- **合法实例**：`twoBlock_analysis_delivered`（四个增量推进到终点并交付）、
  `twoBlock_delivered_state`（时间 4、增量号 4、索引 5 帧）、
  `twoBlock_output_clip_shortens_step`（候选 2 被输出时刻截到 1 仍被接受）、
  `twoBlock_growth_after_two_fast_increments`（连续两个快速增量后候选步长 2 → 3）、
  `twoBlock_auto_cutback_stops_below_min`（自动缩步到下限以下明确失败、已接受状态不变）、
  `twoBlock_direct_stops_without_cutback`（DIRECT 立即终止）、
  `twoBlock_frame_failure_keeps_increment`（提交后写帧失败保留增量、索引不变）。
- **正步长前提**：`stalled_step_accepts_zero_dt`、`stalled_analysis_exhausts_budget`
  （步长下限与初始步长为零时零步长被接受，时间不前进，分析永远到不了终点）。
- **输出时刻截断**：`legacy_clip_can_go_backwards`（不跳过已到达时刻会截出反向步长）、
  `contract_clip_skips_reached_time`。
- **失败帧不入索引**：`legacy_index_keeps_failed_frame`（先记索引再写文件会把失败帧留在索引里）。
- **不同分析不误用旧状态**：`keep_state_inherits_previous_analysis`（不 reset/seed 的入口沿用上一次的时间）。
- **错误成功**：`legacy_finish_reports_success_early`（把“时间推进过”当完成会误报成功）。
- **显式未绑定**：`explicit_unbound_commits_time_without_motion`（旧策略积分静默返回但时间与增量照常提交）。
- **模态未收敛**：`modal_unconverged_reported_as_completed`（旧策略报告完成，当前规格拒绝）。
- **一步完成型分析读状态**：`legacy_oneShot_depends_on_state`。
- **预算耗尽**：`no_budget_no_attempt`（没有预算时不做任何尝试）。

### 证明范围与验证

- 环境（Newton、ALM、接触提交、写帧）由 `StepEnv` 给出，本阶段不对它做任何假设，
  因此“Newton 必然收敛”不是任何定理的前提；终止结论都以显式前提给出。
- 时间与步长用 `Int` 占位：0.25 缩步写作 `dt / 4`，1.5 涨步写作 `dt * 3 / 2`，
  只保留单调性与严格性，不追求与浮点逐位一致。精确输出时刻由准备阶段推导后以升序列表给出。
- 未覆盖：数值内核与浮点次序、线性求解、Newton/ALM 的实际收敛、接触与摩擦语义、
  显式接触力、模态振型与质量变换、检查点与重启动（05 阶段）、帧号在写失败时的消耗、
  采样网格与精确时刻的容差差异、时间平均力的零通量筛选规则。模型不证明 C++ 与 Lean 等价。
- 在 `formal/` 运行 `lake build`（75 项），根导入覆盖全部新模块；关键定理的 `#print axioms`
  只有 `propext`、`Classical.choice`、`Quot.sound` 或无依赖，没有 `sorry` 与自设公理。
- 破坏性验证（`lake env lean --stdin` 临时副本，不改仓库文件）：
  把缩步改成恒等使 `retryMeasure_cutback` 的结论失败；把下一个输出时刻改成“取列表首个时刻”
  使 `clipStep_pos` 失败；把收尾的写帧失败分支改成先记索引使 `deliver_frameFailed_frame` 失败。

### 04 审查补充

- `startRun_unfinished` 要求新分析步长下限为正，容差非负且小于终点。入口重新绑定准备阶段提供的初始位移与接触表，拒绝未清除的暂存值。准备数据来源正确是环境前提。`normal_entry_delivers` 从含旧候选的状态走完整入口。`runStep_within_end` 证明非线性静力接受的增量严格前进且不越过终点。
- `StepEnv.report` 同时接收已接受状态和本轮候选接触表。`alm_retry_consumes_candidate` 要求第二轮读到第一轮暂存的 9 才能提交 10。`extrapolation_uses_actual_step` 用输出截断后的步长外推。`collection_failure_after_completion` 检查到达终点后仍可交付失败。
- `startExplicit_fresh` 检查显式重新绑定。`explicitStep_commitFailed` 保证尺寸或提交错误时丢弃候选。`explicit_terminal` 从无候选、索引良构的起点证明退出无候选、完成时已达到或越过终点、失败帧不入索引。`explicit_delivery_iff` 另检查汇总输出。显式固定步长不截尾，模型保留实际积分时间。
- C++ 两条推进路径均检查时间停滞和增量号溢出。线性静力无自由度、模态迭代未收敛时返回失败。一步型的 Lean 输入不含状态层，C++ 的跨分析隔离另由 RepeatSolve 测试覆盖。

## 状态完整性与重启动等价（05 阶段）

检查点按稳定标识保存已接受状态。
无效暂存乘子的废弃数值不保存，试算候选、世代 `epoch_`、派生缓存与帧索引都不进检查点。
对外使用 `saveAccepted` 与 `checkedRestore`。底层 `save` 和 `restoreCheckpoint` 只负责键翻译，允许构造非法输入。

### 模型与 C++ 的对应

| Lean | C++ |
| --- | --- |
| `ContactKey`（接触定义 + 从属节点稳定标识） | `Component::ContactID` 与 `Component::NodeUid`；内存里是接触定义序号 + `entt::entity` |
| `SavedContact.anchorFace : Option Nat` | `ContactNodeState::anchor_face`（`ContactSurfaceData::faces` 的容器下标） |
| `SavedContact.anchorWeights / anchorOffset / traction / slipping` | `ContactNodeState` 的同名已接受字段 |
| `SavedMortar` | `MortarNodeState::lambda` |
| `SavedControl.previousU` | `NonlinearIncrementState::previous_u`（按方程号索引的 `VectorXd`） |
| `SaveKeys.uidOfEquation` | `DofMap` 的反向映射（C++ 目前没有） |
| `SaveKeys.faceOf` / `RestoreKeys.faceIndexOf` | 面集合的稳定标识与新问题里的下标 |
| `restartState` | 验证成功后执行 `StateManager::reset()` + `seed()` |
| `resumeRun` / `resumeExplicit` | 恢复后直接进入 `runAnalysisAux` / `runExplicitAux`，不经过 `startRun` |
| `clearScratch` | 提交后遗留的 `lambda_trial` 数值（`lambda_trial_valid = false`） |

### 定理清单

| 定理 | 位置 | 验证的设计性质 |
| --- | --- | --- |
| `restore_save` / `restart_restores` | Restart | 相容的离散问题下，恢复出的状态恰是原已接受状态的规范化形式 |
| `restore_noStaged` | Restart | 恢复出的状态里没有任何暂存乘子（检查点不保存它们） |
| `restart_observe_eq` | Restart | 恢复前后任何字段（`FieldRef`）的观察值都相同 |
| `restart_readSlot_eq` | Restart | 恢复前后所有槽位读数相同（算子读到的历史不变） |
| `resume_continues_normalized` | Restart | 恢复后的完整分析流程与从规范化状态继续求解逐步相同（任意环境与预算） |
| `resume_equivalent_of_normalized` | Restart | 已接受状态本身已规范化时，续算与连续求解完全相同 |
| `restart_renumber_reads_stable` | Restart | 方程号按置换重新分配时，每个新方程读到的仍是同一稳定标识保存的值 |
| `restore_rejects_unknown_contact_key` 等 | Restart | 新问题里出现检查点没有的接触槽位、mortar 槽位、单元或方程时，恢复被拒绝 |
| `resumeRun_rejects_control` | Restart | 控制参数非法时续算入口拒绝 |
| `observe_clearScratch` / `readSlot_clearScratch` | Dependency / Checkpoint | 规范化不改变任何声明的读取（字段观察值与槽位读数） |
| `candidateDt_clearScratch` 等 | Restart | 候选步长、完成判定、外推初值、尺寸检查与输出截断在规范化下不变 |

### 合法实例与反例

`Theorems/RestartGaps.lean`：

- **合法实例**：`twoBlock_roundtrip`（双块算例的已接受状态经保存-恢复后等于 `clearScratch`）、
  `twoBlock_differs_only_in_dead_scratch`（逐字段不同但位移、单元历史、接触乘子、
  暂存乘子与控制器历史的观察值都相同）、`twoBlock_no_staged`、`twoBlock_resume_accepted`、
  `stable_key_remaps_contacts`（槽位顺序反转后每个槽位仍拿到自己的历史）。
- **位移相同、历史不同**：`same_displacement_different_history`、
  `element_history_changes_next_response`（单元算子写入的候选历史不同）、
  `contact_multiplier_changes_force`（接触力不同）、`nextDt_changes_candidate_step`、
  `previousU_changes_initial_guess`、`velocity_changes_explicit_step`。
- **把试算当已接受状态保存**：`staging_is_not_checkpointable`（直接调用底层编码器可以保存候选，
  但恢复出的状态读不到暂存乘子）。
- **按下标恢复**：`index_keyed_restore_mismatches` 对照 `stable_key_remaps_contacts`。
- **重复键、孤儿键与不兼容问题**：`duplicate_keys_rejected`、
  `duplicate_key_restore_is_order_dependent`、`orphan_keys_rejected`、
  `incompatible_problem_rejected`。

### 证明范围与验证

- `accepted_only` 保证活动试算与世代不影响保存。`checkedRestore_spec` 证明恢复成功必定通过问题身份、源键和目标槽位唯一性检查。模型版本、分析种类、公式版本、历史布局由准备阶段提供，版本须覆盖材料、边界、接触规则和其他影响续算的配置。映射的真实性和面下标有效范围仍由准备阶段保证。单元历史类型还会按绑定逐项核对。
- `Shape` 要求运动向量等长、无有效暂存和单元键唯一。`ContactShape` 要求未锚定时面号为 -1。`saveAccepted` 检查这一前提。C++ 分离路径可能留下旧面号，未来生产保存器须先处理该差异。`twoBlock_compatible` 给出 `Compatible` 的实例。
- `futureTrace` 记录任意有限后续请求中的状态读取、分析结果、帧索引和显式镜像。连续求解和恢复求解都从已接受边界使用 `continueRun` 或 `continueExplicit`，先清理失效暂存值。`raw_scratch_changes_delivery` 证明直接把未清理的状态交给任意环境会破坏等价。`restart_future_eq` 证明成功保存、校验恢复后与原始状态的轨迹相同，包括失败和预算耗尽。两条路径使用同一后续输入和输出策略。初始帧索引由调用者提供。
- `restart_reindexed_future` 将恢复结果同直接置换原 u/v/a 及 previousU 的参考状态比较，后续请求按目标编号解释。适用前提是方程映射满足范围与单射约束，previousU 为空或完整，单元和接触保持逻辑顺序，锚点面映射互逆。接触槽位和面下标同时换序由 `remap_contact_and_face` 实例检查，未证明任意接触置换下数值内核的等变性。
- `mustSave` 从声明读集合中剔除试算专用暂存乘子并去重。保存格式是覆盖两种分析的超集。`omission_impossible` 与 `element_omission_impossible` 证明可区分的历史对无法由相同编码同时正确恢复。速度影响下一步运动，加速度影响当前镜像，滑移标志影响状态观察。后两项未主张为计算下一步力所必需。
- 审查复验临时去掉目标键唯一性检查使 `alias_rejected` 失败，绕开连续入口清理使 `future_clearScratch` 失败。定向 GoogleTest 加入 ExplicitIntegration 和 RepeatSolve 后共 68 项通过。
- 在 `formal/` 运行 `lake build`（85 项），根导入覆盖全部新模块；关键定理的
  `#print axioms` 只有 `propext`、`Classical.choice`、`Quot.sound` 或无依赖，
  仓库内没有 `sorry` 与自设公理。
- 破坏性验证（临时改动后还原，未留在仓库文件里）：
  把恢复出的接触条目标成暂存有效，`restoreContact_saveContact` 与
  `rebuildContactsAux_noStaged` 失败；把 `findBy` 改成忽略稳定键、只取首项，
  `findBy_of_mem` 失败；把 `clearContact` 改成恒等，`observe_clearScratch` 失败。
- C++ 未改动。定向回归
  `bin/Release/novafea_tests.exe --gtest_filter="NonlinearAcceptance.*:AlmEvaluation.*:MortarAlmState.*:StateManager.*:TiePreprocessor.*:PrepareAnalysis.*"`
  56/56 通过；正常入口 `--explain` 给出 2 个 C3D8R、48 个自由度、12 个约束自由度与罚函数 Tie。

### 发现的设计问题（未在 C++ 中修正）

- **没有检查点实现。** `docs/state.md §5` 只给出前提：已接受量都在 `AcceptedState` 内、
  持久化键是稳定标识、每个状态量标注“可重建”或“必须保存”。
- **接触历史没有稳定键。** `ContactStateCollection` 按接触定义序号与 `entt::entity` 索引，
  `anchor_face` 是 `ContactSurfaceData::faces` 的容器下标；一般接触的
  `ContactSurfaceData` 不保存 `ctid`。跨进程恢复需要接触定义稳定标识、从属节点稳定标识
  与面的稳定标识，`DofMap` 也需要反向映射（方程号 → 节点与自由度分量）。
- **`node_key()` / `element_key()` 没有生产调用者**，实现检查点前必须先补稳定键接口。
- **提交后保留废弃暂存数值。** `commit_contact_state` 只提升乘子并清除有效标志，
  `lambda_trial` 的旧数值留在已接受状态里。它不影响任何读取，但会让
  “保存整个 `AcceptedState` 再写回”得到与原状态不逐字段相等的结果。
- **C++ 尚未强制 `ContactShape`。** 没有锚点时 `anchor_face` 是否为 `-1` 由写入方保证，
  恢复等价把它列为前提。
- **`bind()` 只按数量 resize**，接触数量相同不代表历史对应；重新 bind 清空历史，
  续算必须显式 `seed`。
- **`epoch_` 没有生产消费者**，跨进程判断不能依赖它。
- **03 的接触内核模型只读乘子**，C++ 接触求值还读锚点与牵引，粘滑由当前返回映射重新判断。
  `Core/Dependency.lean` 的 `contactDecls` 把它们补进必须保存的字段。

## 有限元数学与离散等价性（06 阶段）

装配、约束变换与罚函数三条路径的数学关系，全部在精确算术（`Int`）下证明。
依赖 01～03：`Core/Assembly.lean` 直接复用 03 的 `contribOf` 归约。

### 模型与 C++ 的对应

| Lean | C++ |
| --- | --- |
| `Vec` / `Mat` / `dot` / `mulVec` | `Eigen::VectorXd` / `Eigen::SparseMatrix<double>` 上的量 |
| `Entry` / `matOf` | `Eigen::Triplet<double>` 与 `setFromTriplets`（重复项相加） |
| `Element` / `entriesOf` / `assemble` | `AssemblySystem::assemble_stiffness` 的 `dof_map.get_dof_index` 散射 |
| `contribOf` | 03 阶段的逐方程归约（`F_int[gi] += r.f_int[i]`） |
| `colT` / `applyT` / `applyTT` | `TieEliminationTransform::t_columns` / `recover_update` / `apply_residual` |
| `sandwich` | `TieEliminationTransform::apply_tangent`（`K' = Tᵀ K T`） |
| `affine` / `reducedRhs` / `residual` | `solve_with_tie_elimination` 的 `u = u0 + T q`、`rhs = Tᵀ (F − K u0)` |
| `selectT` | 普通 SPC 缩减的 `old_to_free` / `free_to_old`（`K_ff`、`rhs −= K_fc u_c`） |
| `tieT` / `u0Of` / `rowT` / `rowU0` | `init` 的保留未知量与 SPC 优先、`u0` 的规定值与规定主自由度贡献 |
| `penaltyMat` / `ConstraintRow` | `ImplicitContact::assemble_tie` 的 `K += k GᵀG`（`g = u_s − Σ w u_m`） |

### 定理清单

| 定理 | 位置 | 验证的数学性质 |
| --- | --- | --- |
| `assembly_virtual_work` | Assembly | 装配保持虚功：`δuᵀ K u` 等于各条目贡献之和（行、列须在求和范围内） |
| `element_virtual_work` / `assemble_virtual_work` | Assembly | 单元散射后的全局虚功等于单元局部虚功；整体装配的虚功等于各单元局部虚功之和 |
| `matOf_perm` / `assemble_perm` | Assembly | 装配与条目、单元的遍历顺序无关（精确算术） |
| `contribOf_virtual_work` | Assembly | 向量贡献的虚功等于各条目贡献之和（连接 03 的归约） |
| `duplicate_assembly_doubles` | Mechanics | 同一单元装配两次虚功翻倍 |
| `applyTT_adjoint` | Transform | 伴随：`δqᵀ (Tᵀ r) = (T δq)ᵀ r` |
| `sandwich_apply` / `sandwich_bilinear` | Transform / Mechanics | `Tᵀ (K (T q)) = (Tᵀ K T) q`；`δqᵀ (Tᵀ K T) q = (T δq)ᵀ K (T q)` |
| `sandwich_symmetric` | Transform | K 对称时 `Tᵀ K T` 对称 |
| `quad_sandwich` | Transform | 约束流形上的二次型等于全自由度二次型在 `T q` 上的取值 |
| `sandwich_posDef` | Transform | K 正定且 T 满列秩时 `Tᵀ K T` 正定（满列秩是显式前提 `FullColumnRank`） |
| `reduced_residual` | Transform | `Tᵀ (f − K (T q + c)) = Tᵀ (f − K c) − (Tᵀ K T) q` |
| `reduced_virtual_work` / `reduced_equilibrium_of_virtual_work` | Transform | 变换后方程 ⇔ 全自由度残差在所有容许虚位移 `T δq` 上为零 |
| `modal_reduced_residual` / `modal_mass_energy` / `modal_mass_posDef` | Transform / Mechanics | 模态用同一齐次变换：变换后特征残差等于 `Tᵀ` 作用在全自由度特征残差上；质量二次型不变；原质量正定且变换满列秩时保持正定 |
| `sandwich_selectT` / `selectT_fullColumnRank` | Transform | 普通 SPC 缩减是同一变换的特例：`Tᵀ K T` 就是 `K_ff`，选择矩阵满列秩 |
| `tieT_fullColumnRank` | TieElim | 由 Tie 约束行构造的 T 满列秩（每个保留自由度带单位列），前提为 `WellFormed` |
| `recover_satisfies_rows` | TieElim | 精确消元恢复的位移 `u0 + T q` 严格满足约束行 |
| `penaltyMat_symmetric` / `penaltyMat_posDef` / `quad_penaltyMat` | Penalty | 罚函数保持对称与正定；能量等于原二次型加 `k` 倍约束违反量平方和 |

### 合法实例与反例

`Theorems/MechanicsGaps.lean`：

- **合法实例（双块形状）**：三自由度链式刚度、一个规定自由度、一条 Tie 约束行。
  `twoBlock_reduced_stiffness`（`K̂ = 2`）、`twoBlock_reduced_rhs`（`Tᵀ(f − K u0) = 4`）、
  `twoBlock_solution`（`q = 2`）、`twoBlock_recovered_*`（三个自由度都是 2）、
  `twoBlock_satisfies_row`（约束行严格满足）、`twoBlock_virtual_work`（虚功为零）、
  `barElement_virtual_work`（单元局部虚功等于散射后的全局虚功）。
- **遗漏偏置**：`twoBlock_rhs_without_offset`（`Tᵀ f = 2` ≠ `Tᵀ (f − K c) = 4`）、
  `omitted_offset_solves_wrong_system`、`omitted_offset_breaks_virtual_work`（虚功为 2 而非 0）、
  `omitted_offset_differs_from_solution`。
- **秩亏**：`rank_defT_not_full_column_rank`；`rank_deficient_sandwich_not_posDef`
  （`K = I` 正定，而 `Tᵀ K T` 在核向量上二次型为零）。对照 `identMat_is_posDef`。
- **错误质量变换**：`modal_reduced_stiffness` / `modal_reduced_mass`（同一变换下 `K̂ = 2`、`M̂ = 2`）、
  `modal_correct_mode` 与 `modal_reduced_residual_matches_full`；质量只做指标缩减时
  `modal_wrong_mass_transform`（`M̂' = 1`）、`modal_wrong_mass_breaks_mode`。
- **罚函数近似**：`penalty_solution_solves_penalized_system`（`u = (6, 4)` 满足 `(K + GᵀG) u = f`）、
  `penalty_solution_violates_constraint`（违反量 −2）、
  `elimination_solution_solves_reduced_system` 与 `elimination_solution_satisfies_constraint`（`q = 5`，违反量 0）、
  `penalty_and_elimination_differ`。

### 约束空间与审查反例

- `TieElim.Admissible` 直接按规定值和已展开的从属行定义容许位移。`WellFormed` 只约束已经保留的列。`missing_column_false_equilibrium` 漏掉第二个自由度后仍满列秩，任意约化虚位移的残差功都为零，但沿第二个自由度做功为 1。
- `TieElim.Complete` 补足规定优先、独立自由度覆盖和终端主自由度范围。`affine_admissible` 与 `admissible_represented` 证明变换的像恰好覆盖容许位移。`twoBlock_complete` 验证前提可以满足。`homogeneous_tie`、`tie_equilibrium_iff`、`tie_modal_iff` 把静力与模态约化方程同所有物理容许虚位移上的零残差功联系起来。全空间残差允许包含约束反力。
- 对称性保持无需满列秩。`posDef_requires_rank` 证明约化矩阵正定必然要求满列秩。结合 `sandwich_posDef`，当原矩阵正定时，满列秩是约化矩阵正定的充要条件。原矩阵可含刚体模态，此时须另查它在容许子空间的正定性。
- `rowCoef_action` 证明有符号的行作用等于从属值减主值加权和。反例直接从行构造 G。`penalty_signed_gap` 检查违反量为 −2，避免翻转整行符号仍通过平方能量检查。

### 工具链与证据边界

本阶段用 Lean 4.37.0 核心库完成整数有限求和与矩阵恒等式，无新增依赖。未下载 Mathlib，未实测其安装和缓存成本。以后若要研究实数正定性、谱理论或罚函数极限再评估引入。整数矩阵可以用非零子式判定跨域秩，单靠有理数稠密性不能排除实数零方向。这里的整数定理不保证线性方程存在整数解，也不直接覆盖分数权重。

- `lake build` 99 项通过，根导入检查 160 条定理，仅标准公理或无依赖。通过 stdin 临时漏掉保留列、清零从属偏置、翻转罚函数行符号，分别破坏 `twoBlock_complete`、`recover_satisfies_rows`、`penalty_signed_gap`。
- `TieElimination.AffineStaticAndHomogeneousModalProjection` 取规定值 2，从属位移为规定值的一半加两个自由位移之和的四分之一。手算得到刚度 [[3,1],[1,4]]、右端 [12,26]、全位移 [2,2,6,3]、质量 [[4,1],[1,6]]。直接检查投影和齐次恢复。系数可用二进制精确表示，求解位移采用绝对二范数误差小于 1e−12。另有独立鞍点解与合并模型对照。
- 双块 JSONC 正常入口为罚函数 Tie（48 自由度、12 约束），模态 s05 为 mortar Tie（456 自由度、27 约束、75 条从属行）。Lean 的小型弹簧模型只用于检验代数关系。Release 定向 32/32，单测 221/221，冻结回归 403/403。
- `NonlinearNewton.cpp` 已澄清原切线可能非对称，保留 SparseLU。模态的普通 SPC 分支只取质量对角，适用于当前集中质量。引入一致质量时须保留自由主子块的非对角项。固定约束齐次约定见 `docs/design.md`。

### 未覆盖范围

- 浮点容差、条件数、逐位可复现、实数意义上的正定性与满列秩等价。
- 特征值与特征向量理论（`subspace_iteration`、Rayleigh-Ritz、Cholesky M-正交化），
  已证明固定约束下特征残差的投影关系与虚功等价。
- 罚函数 `k → ∞` 的极限、罚刚度引起的病态。
- 非线性构形相关约束：保留间隙 Tie 的 `W ⊕ dh/du` 重建、约束曲率项 `G`（`K' = Tᵀ (K − G) T`）。
- 链式 Tie 的展开权重与环检测、`init` 的分支顺序。
- C++ 与 Lean 的等价性；本阶段没有做 Abaqus 独立验证。

## 用真实扩展检验整套设计（07 阶段）

从[契约索引](CONTRACT_INDEX.md)按改动类型查定义、可复用的证明、反例与测试。根模块导入三组回放。

- `Extension` 用同拓扑 C3D8I 区分显式声明、能力缺失与内核漏绑。`registered_prepare_sound` 从注册检查和准备成功推出注册表良构、模型受支持、计划良构且绑定原模型。
- `ExtensionHistory` 用 C3D8I 单元历史替换检验投影前的类型检查。`mismatch_rejected` 依赖调用方给出正确的预期类型。`stress_only_loses_gradient` 用两个独立整数说明只保存应力的损失。
- `ExtensionContact` 回放一般接触 ALM。首轮暂存 10，下一轮达标提交 11，求值失败则保留 9。`restart_reads_promoted` 检查恢复后的下一次接触贡献。`multiplier_omission_impossible` 说明单独擦除生效乘子就会丢失后续可观察的差异。

原始 `prepare` 和 `elementOp` 保留作绕过校验的对照。C++ 的注册表静态检查和装配入口分别实现对应保护。Lean 未验证 C++ 调用关系、输入到 ALM 的映射、浮点收敛或文件级重启。
