# NovaFea 扩展契约索引

路径相对 `formal/NovaFEA/`。每项改动同时保留一个应成功的实例和一个必须失败的反例。

## 按改动查入口

| 我要改什么 | 复核哪些定义 | 证明或复用哪些性质 | C++ 检查 |
| --- | --- | --- | --- |
| Tet4 的 UL/TL 内力（P1、P7） | `Core/Tet4.lean` 的边矩阵、梯度、F、体积、内力 | `Theorems/Tet4.lean` 的 `tl_eq_ul`，正例 `Shear.valid`，反例 `Shear.wrong_transpose` | `Tet4ElementOperators.cpp`、`Tet4TL.cpp`、`Tet4UL.cpp` 与 `Tet4OperatorRegression.UlAndTlInternalForcesAgreeForSameStress` |
| 同拓扑新公式（P1、P6） | `Core/Capability.lean` 的 `Name`、`Definition`、`baseRegistry`、`deriveLegacy` | 名称唯一、显式选择。未引用新名称的模型用 `prepare_ignores_unrelated_formulation` | `FormulationRegistry.*`、新旧公式同拓扑算例 |
| 能力或内核（P6） | `requires`、`kernelBound`、`kernelsBoundB` 与 C++ `kDefinitions` | `registration_checks_kernels` 检查实例，`registered_prepare_sound` 复用 `prepare_sound` | 编译静态断言、`FormulationRegistry.CapabilitiesDecideAnalysisSupport` |
| 准备条件（P1、P6） | 分别维护 `Core/Support.lean` 的规格和 `Semantics/Prepare.lean` 的判定及拒绝原因 | `prepare_sound`、`prepare_complete`，覆盖支持与拒绝两侧 | `PrepareAnalysis.*`、实际输入加 `--explain` |
| 材料、单元或接触历史（P2、P3） | `Core/Fields.lean`、`Core/Dependency.lean`、`Core/Checkpoint.lean`，确定权威层、稳定键和可重建性 | 用 `omission_impossible` 找编码碰撞，恢复用 `checkedRestore_spec`、`restart_future_eq` | `StateManager.*`、`PrepareAnalysis.C3D8IRejectsFullIntegrationHistoryBeforeWriteback`、数值回归 |
| 试算、接受、失败（P4、P5） | `Core/Operator.lean`、`Semantics/Evaluate.lean`、`Semantics/Step.lean`、`Theorems/FailureSemantics.lean` | `local_failure_propagates`、`reevaluation_after_cutback_depends_only_on_accepted`、`prepared_commit_no_staged`、`fatal_element_failure_never_retried`、`selectFailureList_fatal_of_exists` | `NonlinearAcceptance.*`、`AlmEvaluation.*`、`MortarAlmState.*`、`NonlinearGeometryGuard.*` |
| 编号、缓存、重启（P2、P3） | `Core/Derived.lean` 的 `Stamp`、`Semantics/Scope.lean`、`SaveKeys`、`RestoreKeys` | `stale_scope_unreadable_after_invalidate`、`restart_reindexed_future`，验证换代和方程重排 | `RepeatSolve.*`、`TiePreprocessor.*`，文件重启另需实测 |
| 约束、装配、刚度变换（P4、P7） | `Theorems/Mechanics.lean` 的消元映射、矩阵与质量变换 | 复核 `tie_equilibrium_iff`、`tie_modal_iff`、`penalty_energy`，换序须满足 `independent_ops_commute` 的独立性 | `TiePreprocessor.*` 及静力、模态回归 |

## 两条扩展路径与单元历史补充

[同拓扑公式](NovaFEA/Theorems/Extension.lean)回放 `547a075`、`a105300`，再用[单元历史](NovaFEA/Theorems/ExtensionHistory.lean)补充 `b496cb7`。[一般接触 ALM](NovaFEA/Theorems/ExtensionContact.lean)回放 `8d743cb`，沿用 `33dedf4` 的状态层与 `238b66f` 的失败语义。各层分别验证，尚无从 JSON 到恢复的整体证明。

| 层 | C3D8I 要改或验证的内容 | 一般接触乘子要改或验证的内容 | 复用依据或新增检查 |
| --- | --- | --- | --- |
| 声明 | 显式指定 C3D8I。8 节点、8 积分点也可对应 C3D8 | `JsonParser.cpp` 将 general 的 `normal_behavior=augmented_lagrange` 绑定到 ALM。Lean 只识别接触家族 | `deriveLegacy_never_yields_c3d8i`、`ContactSupported` |
| 准备 | 先提供刚度与质量，后补残差、切线和非线性内核。保持原双块模型计划 | general 被接受、家族缺失被拒。换代后拒读旧从属槽 | `c3d8i_extension_keeps_twoBlock`、`general_contact_prepared`、`reject_old_slave` |
| 算子 | `NonlinearAssembly.cpp` 按绑定分派，在读取载荷前校验历史类型 | `ImplicitContact.cpp` 优先读有效暂存乘子，下一轮看见首轮增广结果 | `elementOp_contract`、`contactOp_contract`、`mismatch_rejected` |
| 状态 | full 换为 incompatible，保存逐点应力和累计 F̄。缺条目允许初始化 | 生效值 9，暂存 10，达标后提交 11，增量只增加一次 | `stress_only_loses_gradient`、`promoted_once` |
| 失败 | 错型终止且不写回，几何/运动学/凝聚失败按构形处置（试算可缩步，参考/已接受终止） | 二轮求值失败丢弃候选，生效值仍为 9 | `geometry_failure_still_atomic`、`failed_retry_is_atomic`、`fatal_element_failure_never_retried`、`selectFailureList_fatal_of_exists` |
| 输出 | 核对已接受载体及实际应变结果。整数载荷没有应变公式 | 观察已接受乘子，排除暂存值。该观察是 Lean 探针，未断言结果文件含此列 | `output_reads_accepted_carrier`、`observe_clearScratch` |
| 续算 | 更新 `expectedHistory`。同载体内部布局改变时更新 `historyLayout` | 保存稳定接触键、锚点、牵引与生效乘子，恢复后再调用接触算子 | `incompatible_checkpoint_rejected_by_old_keys`、`restoreContact_saveContact`、`restart_reads_promoted` |

## 故意漏一步会怎样

- 省去非线性能力触发 `.missingCapability`。声明能力却遗漏非线性内核触发 `.noNonlinearKernel`。漏绑质量或刚度可通过原始 `prepare`，见 `c3d8i_without_mass_kernel_passes_prepare` 等。注册检查和 C++ 静态断言覆盖这条遗漏。
- 只检查 revision 会错读旧缓存。将换代读取改为 `unguardedRead`，`reject_old_slave` 失败。历史错型另有独立路径，`readSlot` 压成整数后无法区分相同载荷的两种载体。去掉前置校验会破坏 `mismatch_rejected` 和 `check_before_projection`。
- 单独抹去保存的 `normalLambda` 会合并两个可区分状态，见 `multiplier_omission_impossible`。临时副本把 `saveContact` 中的该字段写为 0，`restoreContact_saveContact` 证明失败。
- 绕过提交直接改 accepted 时，discard 仍留下 10。`failed_retry_is_atomic` 同时检验错误策略和失败出口。成功分支用 `promoted_once` 防止一律拒绝。

## 实现一致性与成本（P7、P8）

静态断言只检查内核非空。在抽取的原表和断言上用 g++ C++17 检查，C3D8I 质量核换成 None 无法编译，换成 Tet4 仍可编译。已有 `CapabilitiesDecideAnalysisSupport` 显式要求 Hex8。新增公式仍需独立核对内核身份、分派与数值结果。

Lean 的注册和类型保护是回放入口。调用方仍可能绕开它们，预期历史类型也由调用方给出。Lean 不会随 C++ 自动变化。ALM 的输入绑定、真实缓存访问、同一载体内部字段完整性、文件级续算仍需实现证据。两整数反例只说明信息丢失，未证明实际 F̄ 演化或 ALM 收敛。

2026-12-17 本机 `lake build` 临时副本冷构建约 10.7 秒，缓存命中约 0.19 秒，共 105 项。三个回放模块共 52 条定理。改注册表需重跑具体表的判定，改历史布局还要维护保存、恢复、观察和重排证明。此次复用已有求解与重启语义，没有新增生产求解功能。

从 NovaFea 根目录运行以下命令。弯曲算例的 JSONC 由集成测试从输入文件生成。

```powershell
Push-Location formal
lake build
Pop-Location
.\.venv\Scripts\python.exe run_build_and_test.py --build --utest --itest --mode release
.\bin\Release\novafea_tests.exe '--gtest_filter=FormulationRegistry.*:PrepareAnalysis.*:StateManager.*:NonlinearAcceptance.*:AlmEvaluation.*:MortarAlmState.*:RepeatSolve.*'
.\bin\Release\NovaFEA_app.exe -i test_case/implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect.jsonc --explain
.\bin\Release\NovaFEA_app.exe -i test_case/implicit/contact/alm_friction_slide.jsonc --explain
```