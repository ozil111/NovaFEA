/-
  05 阶段的合法实例与反例。

  合法实例：双块拉伸算例的已接受状态经保存-恢复往返后只差无人读取的废弃暂存数值。
  反例：
  - 位移相同、历史不同，下一步响应不同（单元历史、接触乘子、控制器历史、显式速度）；
  - 检查点里带着暂存乘子（把试算当已接受状态保存）；
  - 按容器下标而不是稳定键恢复接触历史；
  - 重复稳定键、孤儿键与不兼容问题。
-/
import NovaFEA.Theorems.Restart

namespace NovaFEA.Theorems.RestartGaps

open NovaFEA.Core NovaFEA.Semantics

/-! ## 双块算例的已接受状态 -/

/-- 槽位 0 的接触条目：锚定在面 3，牵引 5，生效乘子 9，提交后遗留废弃暂存值 30。 -/
def twoBlockContact : ContactNodeState :=
  { anchored := true
    anchorFace := 3
    anchorWeights := [1]
    anchorOffset := [2]
    traction := [5]
    slipping := false
    normalLambda := 9
    lambdaTrial := 30
    lambdaTrialValid := false }

def twoBlockMortar : MortarNodeState := { lambda := 4, lambdaTrial := 30, trialValid := false }

/-- 检查点的空值（只用于把 `Option` 写成具体值）。 -/
def emptyControl : SavedControl :=
  { nextDt := 0
    consecutiveFastIncrements := 0
    previousDt := 0
    previousU := []
    hasPreviousIncrement := false
    fluxSum := 0
    fluxCount := 0 }

def stamp : ProblemStamp := ⟨1, 2, 1, .nonlinear⟩

def emptyCheckpoint : Checkpoint :=
  { stamp := stamp, time := 0
    increment := 0
    u := []
    v := []
    a := []
    elements := []
    contact := []
    mortar := []
    control := emptyControl }

/-- 双块拉伸算例的已接受状态（整数占位）：时间 4、增量 4，两个单元历史，
    一个一般接触从属节点与一个 mortar 从属节点。接触条目保留了提交后遗留的
    废弃暂存数值（30），`lambdaTrialValid = false`。 -/
def twoBlockState : Fields :=
  { time := 4
    increment := 4
    u := [200, 246]
    v := [0, 0]
    a := [0, 0]
    elements := [(5, .reduced 7), (11, .full 9)]
    contact := [twoBlockContact]
    mortar := [twoBlockMortar]
    nonlinear :=
      { nextDt := 2
        consecutiveFastIncrements := 2
        previousDt := 2
        previousU := [100, 123]
        hasPreviousIncrement := true
        fluxSum := 12
        fluxCount := 4 } }

/-- 当前离散问题的稳定键：方程 0、1 分别是节点 5、11；接触槽位 0 的键是
    （接触定义 1，从属节点 5）；面下标 3 的稳定面标识是 40。 -/
def twoBlockSaveKeys : SaveKeys :=
  { stamp := stamp
    uidOfEquation := fun d => match d with
      | 0 => some ⟨5, 0⟩
      | 1 => some ⟨11, 0⟩
      | _ => none
    contactOf := fun i => match i with
      | 0 => some ⟨1, 5⟩
      | _ => none
    faceOf := fun _ f => match f with
      | 3 => some 40
      | _ => none
    mortarOf := fun i => match i with
      | 0 => some ⟨2, 5⟩
      | _ => none }

/-- 同一离散问题的恢复键映射。 -/
def twoBlockRestoreKeys : RestoreKeys :=
  { stamp := stamp
    expectedHistory := fun uid => match uid with
      | 5 => some .reduced
      | 11 => some .full
      | _ => none
    uidOfEquation := twoBlockSaveKeys.uidOfEquation
    elementSlots := [5, 11]
    contactSlots := [⟨1, 5⟩]
    faceIndexOf := fun _ f => match f with
      | 40 => some 3
      | _ => none
    mortarSlots := [⟨2, 5⟩] }

def twoBlockCheckpoint : Checkpoint :=
  (save twoBlockSaveKeys twoBlockState).getD emptyCheckpoint

def twoBlockRestored : Fields :=
  (restoreCheckpoint twoBlockRestoreKeys 2 twoBlockCheckpoint).getD default

theorem twoBlock_shape : Shape twoBlockState :=
  ⟨⟨by decide, by decide⟩, by decide, by decide⟩

theorem twoBlock_contactShape : ContactShape twoBlockState.contact := by
  intro c hc hfalse
  simp only [twoBlockState, List.mem_singleton] at hc
  subst hc
  simp [twoBlockContact] at hfalse

theorem twoBlock_save_ok : save twoBlockSaveKeys twoBlockState = some twoBlockCheckpoint := by
  decide

theorem twoBlock_restore_ok : restoreCheckpoint twoBlockRestoreKeys 2 twoBlockCheckpoint =
    some twoBlockRestored := by
  decide

theorem twoBlock_keysUnique : checkpointKeysUnique twoBlockCheckpoint = true := by decide

theorem twoBlock_covers : restoreCovers twoBlockRestoreKeys 2 twoBlockCheckpoint = true := by
  decide

/-- 合法实例：恢复出的状态就是原状态的规范化形式。 -/
theorem twoBlock_roundtrip : twoBlockRestored = clearScratch twoBlockState := by
  decide

/-- 恢复出的状态与原状态只差废弃暂存数值：逐字段比较不同，但所有观察值相同。 -/
theorem twoBlock_differs_only_in_dead_scratch :
    twoBlockRestored ≠ twoBlockState ∧
    twoBlockRestored.observe .displacement = twoBlockState.observe .displacement ∧
    twoBlockRestored.observe (.elementHistory 5) = twoBlockState.observe (.elementHistory 5) ∧
    twoBlockRestored.observe (.contactMultiplier 0) = twoBlockState.observe (.contactMultiplier 0) ∧
    twoBlockRestored.observe (.stagedMultiplier 0) = twoBlockState.observe (.stagedMultiplier 0) ∧
    twoBlockRestored.observe .nextDt = twoBlockState.observe .nextDt := by
  decide

/-- 恢复出的状态没有暂存乘子。 -/
theorem twoBlock_no_staged : noStaged twoBlockRestored = true := by decide

def twoBlockControl : Control :=
  { endtime := 8
    dtMin := 1
    dtMax := 4
    initialDt := 2
    direct := false
    outputTimes := []
    gridInterval := 0
    doneTol := 0
    extrapolate := true
    extrapDen := 4 }

def twoBlockEnv : StepEnv :=
  { initialU := [200, 246]
    initialContact := []
    report := fun _ _ _ _ =>
      { newton := NewtonOutcome.converged [200, 246] 2
        alm := AlmOutcome.notApplicable
        contactCommitOk := true }
    frameOk := fun _ => true
    collectionOk := fun _ _ => true }

/-- 续算入口接受这个检查点。 -/
theorem twoBlock_resume_accepted :
    (resumeRun twoBlockControl twoBlockEnv twoBlockRestoreKeys 2 twoBlockCheckpoint
      (Ledger.initial twoBlockControl) 30 4 4 ⟨twoBlockState, none, 0⟩).toOption.isSome := by
  decide

/-! ## 反例：位移相同、历史不同，下一步响应不同 -/

/-- 单元内核：内力与候选历史都依赖已接受单元历史。 -/
def historyKernel : ElementKernel :=
  { geomOk := fun _ _ => true
    force := fun _ hist _ => hist
    history := fun _ hist => hist + 1 }

/-- 接触内核：接触力依赖生效乘子与暂存乘子。 -/
def multiplierKernel : ContactKernel :=
  { evalOk := fun _ _ _ => true
    force := fun _ lam eff _ => lam + eff }

/-- 路径 A 与路径 B：位移、时间、增量与控制器历史相同，只有单元 5 的历史不同。 -/
def pathA : Fields := twoBlockState

def pathB : Fields :=
  { twoBlockState with elements := [(5, .reduced 8), (11, .full 9)] }

/-- 位移相同，但单元历史不同。 -/
theorem same_displacement_different_history :
    pathA.u = pathB.u ∧ pathA.time = pathB.time ∧
    pathA.observe (.elementHistory 5) ≠ pathB.observe (.elementHistory 5) := by
  decide

/-- 单元算子的候选历史写入不同：下一步的单元响应不同。 -/
theorem element_history_changes_next_response :
    ((elementOp 5 [0] historyKernel).body pathA.u
        (fun r => (⟨pathA, none, 0⟩ : FieldsState).read r)).writes ≠
      ((elementOp 5 [0] historyKernel).body pathB.u
        (fun r => (⟨pathB, none, 0⟩ : FieldsState).read r)).writes := by
  decide

/-- 接触乘子不同：接触力不同。 -/
def pathC : Fields :=
  { twoBlockState with contact := [{ twoBlockContact with normalLambda := 10 }] }

theorem contact_multiplier_changes_force :
    ((contactOp 0 [0] multiplierKernel).body pathA.u
        (fun r => (⟨pathA, none, 0⟩ : FieldsState).read r)).contrib 0 ≠
      ((contactOp 0 [0] multiplierKernel).body pathC.u
        (fun r => (⟨pathC, none, 0⟩ : FieldsState).read r)).contrib 0 := by
  decide

/-- 控制器历史不同：候选步长不同，因而本次尝试的步长不同。 -/
def pathD : Fields :=
  { twoBlockState with nonlinear := { twoBlockState.nonlinear with nextDt := 3 } }

theorem nextDt_changes_candidate_step :
    Control.candidateDt twoBlockControl pathA ≠ Control.candidateDt twoBlockControl pathD := by
  decide

/-- 上一增量起点位移不同：外推初值不同。 -/
def pathE : Fields :=
  { twoBlockState with nonlinear := { twoBlockState.nonlinear with previousU := [100, 124] } }

theorem previousU_changes_initial_guess :
    initialGuess twoBlockControl pathA 2 ≠ initialGuess twoBlockControl pathE 2 := by
  decide

/-- 显式速度不同：下一步的位移不同。 -/
def pathF : Fields := { twoBlockState with v := [1, 1] }

theorem velocity_changes_explicit_step :
    integrateFields [1, 1] 1 pathA ≠ integrateFields [1, 1] 1 pathF := by
  decide

/-! ## 反例：把试算当已接受状态保存 -/

/-- 一个带暂存乘子的候选状态（增量进行中）。 -/
def stagedCandidate : Fields :=
  { twoBlockState with
    contact := [{ twoBlockContact with lambdaTrial := 30, lambdaTrialValid := true }] }

def stagedCheckpoint : Checkpoint :=
  (save twoBlockSaveKeys stagedCandidate).getD emptyCheckpoint

def stagedRestored : Fields :=
  (restoreCheckpoint twoBlockRestoreKeys 2 stagedCheckpoint).getD default

/-- 候选状态能保存，但恢复出的状态读不到暂存乘子：检查点必须取自已接受状态。 -/
theorem staging_is_not_checkpointable :
    stagedCandidate.observe (.stagedMultiplier 0) = some (.int 30) ∧
    stagedRestored.observe (.stagedMultiplier 0) = none ∧
    noStaged stagedRestored = true := by
  decide

/-! ## 反例：按容器下标而不是稳定键恢复 -/

/-- 两个接触槽位的状态：槽位 0 的乘子是 9（键 ⟨1,5⟩），槽位 1 的乘子是 4（键 ⟨1,11⟩）。 -/
def twoSlotState : Fields :=
  { twoBlockState with
    contact :=
      [{ twoBlockContact with normalLambda := 9 },
       { twoBlockContact with normalLambda := 4 }] }

def twoSlotSaveKeys : SaveKeys :=
  { twoBlockSaveKeys with
    contactOf := fun i => match i with
      | 0 => some ⟨1, 5⟩
      | 1 => some ⟨1, 11⟩
      | _ => none }

def twoSlotCheckpoint : Checkpoint :=
  (save twoSlotSaveKeys twoSlotState).getD emptyCheckpoint

/-- 另一个进程里接触槽位的物化顺序相反。 -/
def reversedRestoreKeys : RestoreKeys :=
  { twoBlockRestoreKeys with contactSlots := [⟨1, 11⟩, ⟨1, 5⟩] }

def reversedRestored : Fields :=
  (restoreCheckpoint reversedRestoreKeys 2 twoSlotCheckpoint).getD default

/-- 按稳定键恢复：槽位顺序反转后，每个槽位仍拿到自己的历史。 -/
theorem stable_key_remaps_contacts :
    (reversedRestored.contact[0]?).map ContactNodeState.normalLambda = some 4 ∧
    (reversedRestored.contact[1]?).map ContactNodeState.normalLambda = some 9 := by
  decide

/-- 按下标直接拷贝（错误的恢复方式）：槽位 0 拿到的是另一条历史。 -/
theorem index_keyed_restore_mismatches :
    (twoSlotCheckpoint.contact[0]?).map (fun c => c.normalLambda) = some 9 ∧
    (reversedRestored.contact[0]?).map ContactNodeState.normalLambda = some 4 := by
  decide

/-! ## 反例：重复键、孤儿键与不兼容问题 -/

/-- 重复稳定键的检查点：两条接触历史用了同一个键。 -/
def duplicateKeyCheckpoint : Checkpoint :=
  { twoBlockCheckpoint with
    contact := [{ key := ⟨1, 5⟩, anchored := true, anchorFace := some 40,
                  anchorWeights := [1], anchorOffset := [2], traction := [5],
                  slipping := false, normalLambda := 9 },
                { key := ⟨1, 5⟩, anchored := true, anchorFace := some 40,
                  anchorWeights := [1], anchorOffset := [2], traction := [5],
                  slipping := false, normalLambda := 4 }] }

/-- 重复键被拒绝。 -/
theorem duplicate_keys_rejected : checkpointKeysUnique duplicateKeyCheckpoint = false := by
  decide

/-- 恢复依赖列表顺序：重复键时取到的是第一条。 -/
theorem duplicate_key_restore_is_order_dependent :
    (restoreContact twoBlockRestoreKeys duplicateKeyCheckpoint.contact ⟨1, 5⟩).map
      ContactNodeState.normalLambda = some 9 := by
  decide

/-- 孤儿键：检查点里有新问题不存在的接触定义。 -/
def orphanCheckpoint : Checkpoint :=
  { twoBlockCheckpoint with
    contact := [{ key := ⟨2, 5⟩, anchored := true, anchorFace := some 40,
                  anchorWeights := [1], anchorOffset := [2], traction := [5],
                  slipping := false, normalLambda := 9 }] }

theorem orphan_keys_rejected : restoreCovers twoBlockRestoreKeys 2 orphanCheckpoint = false := by
  decide

/-- 不兼容问题：新问题要求一个检查点里没有的接触槽位。 -/
def incompatibleKeys : RestoreKeys :=
  { twoBlockRestoreKeys with contactSlots := [⟨1, 5⟩, ⟨3, 7⟩] }

theorem incompatible_problem_rejected :
    restoreCheckpoint incompatibleKeys 2 twoBlockCheckpoint = none := by
  decide

/-! ## 独立审查：入口、后续轨迹与可区分历史 -/

def original : RunState := ⟨twoBlockState, some stagedCandidate, 7⟩

theorem only_accepted_saved :
    saveAccepted twoBlockSaveKeys original = some twoBlockCheckpoint ∧
    saveAccepted twoBlockSaveKeys ⟨stagedCandidate, none, 7⟩ = none := by decide

/-- 旧环境直接读失效载荷，能把相同的物理历史区分开。 -/
def scratchEnv : StepEnv :=
  { twoBlockEnv with
    frameOk := fun f => f.contact.head?.map ContactNodeState.lambdaTrial == some 30 }

theorem raw_scratch_changes_delivery :
    (runAnalysisAux twoBlockControl scratchEnv 2 4 4
      ⟨⟨twoBlockState, none, 0⟩, Ledger.initial twoBlockControl⟩).2 ≠
    (runAnalysisAux twoBlockControl scratchEnv 2 4 4
      ⟨⟨twoBlockRestored, none, 0⟩, Ledger.initial twoBlockControl⟩).2 := by decide

theorem twoBlock_all_futures : FutureEq twoBlockRestored twoBlockState := by
  rw [twoBlock_roundtrip]
  exact future_clearScratch _

theorem checked_delivery :
    ((resumeRun twoBlockControl twoBlockEnv twoBlockRestoreKeys 2 twoBlockCheckpoint
      (Ledger.initial twoBlockControl) 2 4 4 original).toOption.map Prod.snd) =
      some .delivered := by decide

def swapped : RestoreKeys :=
  { twoBlockRestoreKeys with
    uidOfEquation := fun d =>
      if d = 0 then some ⟨11, 0⟩ else if d = 1 then some ⟨5, 0⟩ else none }

theorem swapped_equations :
    (checkedRestore swapped 2 twoBlockCheckpoint).toOption.map
      (fun f => (f.u, f.nonlinear.previousU)) = some ([246, 200], [123, 100]) := by decide

theorem different_components_same_node :
    saveVector (fun i => some ⟨5, i⟩) [200, 246] =
      some [(⟨5, 0⟩, 200), (⟨5, 1⟩, 246)] := by decide

theorem remap_contact_and_face :
    (checkedRestore { reversedRestoreKeys with faceIndexOf := fun _ _ => some 8 }
      2 twoSlotCheckpoint).toOption.map (fun f =>
        f.contact.map fun c => (c.normalLambda, c.anchorFace)) = some [(4, 8), (9, 8)] := by decide

def aliasTarget : RestoreKeys :=
  { twoBlockRestoreKeys with contactSlots := [⟨1, 5⟩, ⟨1, 5⟩] }

theorem alias_rejected :
    restoreCovers aliasTarget 2 twoBlockCheckpoint = true ∧
    (restoreCheckpoint aliasTarget 2 twoBlockCheckpoint).isSome = true ∧
    (restartState aliasTarget 2 twoBlockCheckpoint original).toOption = none := by decide

theorem wrong_material_rejected :
    (checkedRestore { twoBlockRestoreKeys with stamp := { stamp with formulationRevision := 3 } }
      2 twoBlockCheckpoint).toOption = none := by decide

theorem invalid_anchor_rejected :
    (checkedRestore { twoBlockRestoreKeys with faceIndexOf := fun _ _ => some (-1) }
      2 twoBlockCheckpoint).toOption = none := by decide

def motion : ExplicitEnv :=
  { bound := true, accel := fun _ _ => [1, 2], frameOk := fun _ => true }

theorem wrong_analysis_rejected :
    (resumeExplicit motion twoBlockControl twoBlockRestoreKeys 2 twoBlockCheckpoint
      (Ledger.initial twoBlockControl) 1 5 original).toOption = none := by decide

def explicitStamp : ProblemStamp := { stamp with kind := .explicit }

theorem explicit_resume_mirror :
    let cp := (saveAccepted { twoBlockSaveKeys with stamp := explicitStamp } original).getD emptyCheckpoint
    (resumeExplicit motion twoBlockControl { swapped with stamp := explicitStamp } 2 cp
      (Ledger.initial twoBlockControl) 1 5 original).toOption.map
        (fun (run, o) => (o, run.state.accepted.u, run.mirror == some run.state.accepted)) =
    some (.completed, [256, 220], true) := by decide

/-- 单个字段抹去后编码相同，观察却能区分。 -/
def dropElement (f : Fields) : Option Checkpoint :=
  save twoBlockSaveKeys { f with elements := [] }

theorem element_omission_impossible :
    ¬ ∃ decode : Option Checkpoint → Fields,
      FutureEq (decode (dropElement pathA)) pathA ∧ FutureEq (decode (dropElement pathB)) pathB :=
  omission_impossible dropElement pathA pathB (by decide) [.read (.elementHistory 5)] (by decide)

def changedContact (c : ContactNodeState) : Fields := { pathA with contact := [c] }

theorem friction_pairs :
    let b := changedContact { twoBlockContact with anchorOffset := [3] }
    let c := changedContact { twoBlockContact with traction := [6] }
    let d := changedContact { twoBlockContact with slipping := true }
    pathA.u = b.u ∧ pathA.u = c.u ∧ pathA.u = d.u ∧
    pathA.observe (.contactAnchor 0) ≠ b.observe (.contactAnchor 0) ∧
    pathA.observe (.contactTraction 0) ≠ c.observe (.contactTraction 0) ∧
    pathA.observe (.contactSlip 0) ≠ d.observe (.contactSlip 0) := by decide

theorem mortar_pair :
    let b := { pathA with mortar := [{ twoBlockMortar with lambda := 8 }] }
    pathA.u = b.u ∧ pathA.observe (.mortarMultiplier 0) ≠ b.observe (.mortarMultiplier 0) := by decide

theorem acceleration_for_mirror_only :
    let b := { pathA with a := [3, 4] }
    pathA.observe .acceleration ≠ b.observe .acceleration ∧
    integrateFields [1, 2] 1 pathA = integrateFields [1, 2] 1 b := by decide

theorem scratch_excluded :
    .stagedMultiplier 0 ∉ mustSave (implicitRestartDecls [5, 11] [0] [0]) ∧
    .contactAnchor 0 ∈ mustSave (implicitRestartDecls [5, 11] [0] [0]) ∧
    .acceleration ∈ mustSave (explicitRestartDecls [] [] []) := by decide

theorem wrong_variant_rejected :
    (checkedRestore twoBlockRestoreKeys 2
      { twoBlockCheckpoint with elements := [(5, .full 7), (11, .full 9)] }).toOption = none := by
  decide

theorem twoBlock_compatible :
    Compatible twoBlockSaveKeys twoBlockRestoreKeys 2 twoBlockState twoBlockCheckpoint := by
  refine ⟨rfl, fun _ => rfl, ?_, by decide, rfl, rfl, rfl, ?_⟩
  · intro i j hi hj
    have hi' : i = 0 ∨ i = 1 := by omega
    have hj' : j = 0 ∨ j = 1 := by omega
    rcases hi' with rfl | rfl <;> rcases hj' with rfl | rfl <;> decide
  · intro j hj c hc sc hsc _ face hf
    have hz : j = 0 := by simp [twoBlockState] at hj; omega
    subst j
    simp [twoBlockState] at hc
    subst c
    simp [saveContact, twoBlockSaveKeys, twoBlockContact] at hsc
    subst sc
    simp at hf
    subst face
    rfl

end NovaFEA.Theorems.RestartGaps
