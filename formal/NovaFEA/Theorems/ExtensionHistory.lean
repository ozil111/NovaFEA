/-
  07 阶段扩展 B：新增历史量（回放 `b496cb7`）。

  `b496cb7` 把 C3D8I 的历史载体从 `C3D8FullLGState` 换成 `C3D8ILGState`：
  除逐积分点 Cauchy 应力外，新增累计总变形梯度 F̄。F̄ 不能由已接受位移重建
  （增量定义在各自构形上），是继续计算所必需的历史量。

  本文件沿声明、准备、算子、状态、失败、输出、续算逐层检验这次替换，
  给出合法实例与反例，并记录模型与 C++ 的差异。

  契约索引见 `formal/CONTRACT_INDEX.md`。
-/
import NovaFEA.Theorems.RestartGaps
import NovaFEA.Theorems.CompositionGaps

namespace NovaFEA.Theorems.ExtensionHistory

open NovaFEA.Core NovaFEA.Semantics NovaFEA.Theorems

/-! ## 扩展前后的两种历史载体 -/

/-- 扩展前的已接受状态：单元 5 用全积分载体（`b496cb7` 之前 C3D8I 复用它）。 -/
def stateWithFull : Fields :=
  { RestartGaps.twoBlockState with elements := [(5, .full 7), (11, .full 9)] }

/-- 扩展后的已接受状态：单元 5 换成带累计 F̄ 的不相容模式载体。 -/
def stateWithIncompatible : Fields :=
  { RestartGaps.twoBlockState with elements := [(5, .incompatible 7), (11, .full 9)] }

/-- 两个状态的位移、时间、增量与控制器历史完全相同，只有单元 5 的历史载体不同。 -/
theorem only_history_carrier_differs :
    stateWithFull.u = stateWithIncompatible.u ∧
    stateWithFull.time = stateWithIncompatible.time ∧
    stateWithFull.increment = stateWithIncompatible.increment ∧
    stateWithFull.nonlinear = stateWithIncompatible.nonlinear ∧
    stateWithFull.contact = stateWithIncompatible.contact := by
  decide

/-! ## 声明层与准备层：新增历史量不改声明，改历史布局版本 -/

/-- 位移和时间观察无法区分载体。
    新增历史量不需要新的输入声明，但需要新的历史布局版本。 -/
theorem displacement_and_time_do_not_identify_carrier :
    stateWithFull.observe .displacement = stateWithIncompatible.observe .displacement ∧
    stateWithFull.observe .time = stateWithIncompatible.observe .time := by
  decide

/-- 检查点带历史布局版本。若同一载体的字段含义改变，需更新布局版本，
    否则仅凭载体标签无法发现差异。 -/
theorem history_layout_version_is_part_of_stamp :
    (ProblemStamp.mk 1 2 1 .nonlinear).historyLayout = 1 ∧
    (ProblemStamp.mk 1 2 2 .nonlinear).historyLayout = 2 := by
  decide

/-- 布局版本不同的检查点被恢复入口拒绝。
    载体标签变化时 expectedHistory 也能独立拒绝旧值。 -/
theorem stale_history_layout_rejected :
    (checkedRestore { RestartGaps.twoBlockRestoreKeys with
        stamp := ⟨1, 2, 2, .nonlinear⟩ } 2 RestartGaps.twoBlockCheckpoint).toOption = none := by
  decide

/-! ## 状态层：历史载体可被观察，槽位读数不可区分 -/

/-- 观察路径能区分两种载体：输出、诊断与续算校验看得到 variant。 -/
theorem observe_distinguishes_carriers :
    stateWithFull.observe (.elementHistory 5) ≠
      stateWithIncompatible.observe (.elementHistory 5) := by
  decide

/-- **设计缺口**：算子读取历史的槽位读数只返回载荷，丢弃 variant 身份。
    `Fields.readSlot` 与 `ElementHistory.payload` 把三个 variant 压成同一个 `Int`，
    因此单元算子无法发现自己读到的是另一种载体的历史。
    修订前 C++ 侧对应 `AcceptedState::incompatible_history` 的 `std::get_if`：
    类型不匹配时返回 `nullptr`，`NonlinearAssembly` 随即用零初始化的
    `C3D8ILGState` 继续计算——历史被静默清零，而不是报错。 -/
theorem readSlot_cannot_distinguish_carriers :
    stateWithFull.readSlot (.element 5) = stateWithIncompatible.readSlot (.element 5) := by
  decide

/-- 两种载体的槽位读数确实相同（都是 7），差异只在 variant 标签上。 -/
theorem readSlot_values_coincide :
    stateWithFull.readSlot (.element 5) = some 7 ∧
    stateWithIncompatible.readSlot (.element 5) = some 7 := by
  decide

/-! ## 算子层：读错载体不失败，只是算错 -/

/-- 只读历史的单元内核：内力与候选历史都等于读到的历史载荷。 -/
def carrierKernel : ElementKernel :=
  { geomOk := fun _ _ => true
    force := fun _ hist _ => hist
    history := fun _ hist => hist }

def oneElement : List Operator := [elementOp 5 [0] carrierKernel]

def stateOf (f : Fields) : SolverState Fields := { accepted := f, trial := some f, epoch := 0 }

/-- 从两种载体出发，单元算子给出完全相同的贡献与候选历史：
    未加校验的算子无法发现载体被换过。 -/
theorem operator_cannot_detect_wrong_carrier :
    chainAcc oneElement [1, 2] (stateOf stateWithFull) zeroContrib 0 =
      chainAcc oneElement [1, 2] (stateOf stateWithIncompatible) zeroContrib 0 := by
  decide

/-- 两条链都成功，没有失败出口被触发。 -/
theorem wrong_carrier_does_not_fail :
    (runOps oneElement [1, 2] (stateOf stateWithFull) zeroContrib).ok?.isSome = true ∧
    (runOps oneElement [1, 2] (stateOf stateWithIncompatible) zeroContrib).ok?.isSome = true := by
  decide

/-- 写回候选时保持读到的 variant：算子不会把读到的载体改写成自己公式的载体。
    载体由 `withPayload` 保持，读到 `full` 就写回 `full`。 -/
theorem writeback_preserves_read_carrier :
    findBy Prod.fst
        (chainState oneElement [1, 2] (stateOf stateWithFull) zeroContrib).accepted.elements 5 =
      some (5, ElementHistory.full 7) ∧
    findBy Prod.fst
        (chainState oneElement [1, 2] (stateOf stateWithIncompatible) zeroContrib).accepted.elements
        5 = some (5, ElementHistory.incompatible 7) := by
  decide

/-! ## 失败层：新增历史量不引入新的失败出口 -/

/-- 单元求值失败仍是统一的单元失败出口，且不写任何历史。
    新增 F̄ 不改变这条语义：cutback 后重新求值从同一已接受状态开始。 -/
theorem geometry_failure_still_atomic :
    (runOps [elementOp 5 [0] { carrierKernel with geomOk := fun _ _ => false }]
      [1, 2] (stateOf stateWithIncompatible) zeroContrib).ok?.isSome = false := by
  decide

/-- cutback 后重新求值只取决于已接受状态，与被丢弃的候选无关（复用 03）。 -/
theorem cutback_restarts_from_accepted (s : SolverState Fields) :
    (beginTrial (discardTrial s)).trial = some s.accepted :=
  retry_from_accepted s

/-! ## 输出层：观察路径按 variant 分派 -/

/-- 输出按稳定标识读已接受历史，观察值带 variant：
    消费者能分辨自己读到的是哪一种载体。 -/
theorem output_reads_accepted_carrier :
    (chainState oneElement [1, 2] (stateOf stateWithIncompatible) zeroContrib).accepted.observe
        (.elementHistory 5) = some (Observed.history (ElementHistory.incompatible 7)) := by
  decide

/-! ## 续算层：新增历史量必须保存 -/

/-- 新载体的检查点。 -/
def incompatibleCheckpoint : Checkpoint :=
  (save RestartGaps.twoBlockSaveKeys stateWithIncompatible).getD RestartGaps.emptyCheckpoint

/-- 新载体的状态可以保存，稳定键两两不同。 -/
theorem incompatible_state_saves :
    (save RestartGaps.twoBlockSaveKeys stateWithIncompatible).isSome = true ∧
    checkpointKeysUnique incompatibleCheckpoint = true := by
  decide

/-- 恢复键按公式给出期望的历史类型：单元 5 换成 `incompatible`。 -/
def keysExpectingIncompatible : RestoreKeys :=
  { RestartGaps.twoBlockRestoreKeys with
    expectedHistory := fun uid => match uid with
      | 5 => some .incompatible
      | 11 => some .full
      | _ => none }

/-- 新公式的恢复键接受新载体的检查点。 -/
theorem incompatible_checkpoint_accepted :
    (checkedRestore keysExpectingIncompatible 2 incompatibleCheckpoint).toOption.isSome = true := by
  decide

/-- 沿用旧公式的恢复键会被拒绝：续算端能发现载体不匹配。
    与下方 checkedElement 的运行时检查对应。 -/
theorem incompatible_checkpoint_rejected_by_old_keys :
    (checkedRestore RestartGaps.twoBlockRestoreKeys 2 incompatibleCheckpoint).toOption = none := by
  decide

/-- 单元历史在必须保存的字段里（复用 05 的依赖声明）。 -/
theorem element_history_must_be_saved :
    .elementHistory 5 ∈ mustSave (implicitRestartDecls [5, 11] [0] [0]) := by
  decide

/-! ## 反例：遗漏新增的历史量 -/

/-- 把新载体的历史整体抹掉后再保存：编码与抹掉全积分载体的结果相同，
    但两条路径的观察不同。 -/
def dropElementHistory (f : Fields) : Option Checkpoint :=
  save RestartGaps.twoBlockSaveKeys { f with elements := [] }

/-- 抹掉历史后两种载体编码相同。 -/
theorem dropping_history_merges_carriers :
    dropElementHistory stateWithFull = dropElementHistory stateWithIncompatible := by
  decide

/-- 观察仍能区分两条路径，因此任何解码器都无法同时正确恢复它们
    （复用 05 的 `omission_impossible`）。 -/
theorem omitting_history_is_impossible :
    ¬ ∃ decode : Option Checkpoint → Fields,
      FutureEq (decode (dropElementHistory stateWithFull)) stateWithFull ∧
      FutureEq (decode (dropElementHistory stateWithIncompatible)) stateWithIncompatible :=
  omission_impossible dropElementHistory stateWithFull stateWithIncompatible
    dropping_history_merges_carriers [.read (.elementHistory 5)] (by decide)

/-! ## 反例：只保存应力、丢掉累计 F̄ -/

/-- 局部细化。每个量各取一个整数分量，核心 ElementHistory 仍只有一个载荷。 -/
structure EnhancedHistory where
  stress : Int
  gradient : Int

/-- 固定应力，任何只读应力的解码器都不能同时恢复两种累计梯度。 -/
theorem stress_only_loses_gradient (a b : EnhancedHistory)
    (same : a.stress = b.stress) (diff : a.gradient ≠ b.gradient) :
    ¬ ∃ decode : Int → Int, decode a.stress = a.gradient ∧ decode b.stress = b.gradient := by
  rintro ⟨decode, ha, hb⟩
  exact diff (ha.symm.trans ((congrArg decode same).trans hb))

theorem gradient_collision :
    ¬ ∃ decode : Int → Int, decode 7 = 1 ∧ decode 7 = 2 :=
  stress_only_loses_gradient ⟨7, 1⟩ ⟨7, 2⟩ rfl (by decide)

/-- 在投影为 Int 前校验已有历史。空槽的分配与初始化由调用方负责。 -/
def checkedElement (uid : Nat) (expected : HistoryKind) (dofs : List Nat)
    (k : ElementKernel) (u : List Int) (s : SolverState Fields) (acc : Assembled) : StepResult :=
  match findBy Prod.fst s.accepted.elements uid with
  | some (_, h) => if historyKind h = expected then applyOp (elementOp uid dofs k) u s acc
                   else .failed .missingBinding
  | none => applyOp (elementOp uid dofs k) u s acc

theorem mismatch_rejected (uid : Nat) (expected : HistoryKind) (dofs : List Nat)
    (k : ElementKernel) (u : List Int) (s : SolverState Fields) (acc : Assembled)
    (h : ElementHistory) (found : findBy Prod.fst s.accepted.elements uid = some (uid, h))
    (bad : historyKind h ≠ expected) :
    checkedElement uid expected dofs k u s acc = .failed .missingBinding := by
  simp [checkedElement, found, bad]

theorem check_before_projection :
    (checkedElement 5 .incompatible [0] carrierKernel [1, 2]
      (stateOf stateWithFull) zeroContrib).ok?.isSome = false ∧
    (checkedElement 5 .incompatible [0] carrierKernel [1, 2]
      (stateOf stateWithIncompatible) zeroContrib).ok?.isSome = true := by decide

end NovaFEA.Theorems.ExtensionHistory
