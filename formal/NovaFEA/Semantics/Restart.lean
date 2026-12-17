/-
  续算入口：从检查点恢复已接受状态并继续分析（05 阶段）。

  设计对接点（C++ 尚未实现续算）：
  - `state::StateManager::reset()` 与 `seed()`：恢复不是提交路径，先清空并递增世代，
    再整体写入已接受状态；
  - `system/nonlinearstatic_runner.cpp`：恢复后直接进入增量循环，不经过
    `startRun` 的初始绑定；
  - `system/explicit_runner.cpp`：恢复后直接进入显式时间循环。

  设计原则：P2（续算边界：兼容的离散问题 + 完整的已接受状态）、
  P3（跨进程引用只允许使用稳定标识）、
  P5（正式结果与续算检查点引用已接受状态）。

  约定：不兼容的问题必须拒绝，而不是尽力恢复。恢复失败不返回可用状态。
-/
import NovaFEA.Core.Dependency
import NovaFEA.Semantics.Analysis
import NovaFEA.Semantics.Explicit

namespace NovaFEA.Semantics

open NovaFEA.Core

/-! ## 相容性检查 -/

/-- 新离散问题里被方程号覆盖的节点与分量的组合键。 -/
def usedUids (r : RestoreKeys) (ndof : Nat) : List DofKey :=
  (List.range ndof).filterMap r.uidOfEquation

/-- 恢复键映射是否完全覆盖检查点里的稳定键：检查点不得留下新问题里不存在的对象。
    另一方向（每个槽位都能解析到已保存的条目）由 `restoreCheckpoint` 自身保证。 -/
def restoreCovers (r : RestoreKeys) (ndof : Nat) (cp : Checkpoint) : Bool :=
  let used := usedUids r ndof
  cp.u.all (fun p => used.contains p.1) &&
  cp.v.all (fun p => used.contains p.1) &&
  cp.a.all (fun p => used.contains p.1) &&
  cp.control.previousU.all (fun p => used.contains p.1) &&
  cp.elements.all (fun p => r.elementSlots.contains p.1) &&
  cp.contact.all (fun sc => r.contactSlots.contains sc.key) &&
  cp.mortar.all (fun sm => r.mortarSlots.contains sm.slave)

/-- 检查点里的稳定键两两不同。重复键会让恢复依赖列表顺序，等于把容器下标当身份。 -/
def checkpointKeysUnique (cp : Checkpoint) : Bool :=
  decide (cp.u.map Prod.fst).Nodup &&
  decide (cp.v.map Prod.fst).Nodup &&
  decide (cp.a.map Prod.fst).Nodup &&
  decide (cp.control.previousU.map Prod.fst).Nodup &&
  decide (cp.elements.map Prod.fst).Nodup &&
  decide (cp.contact.map SavedContact.key).Nodup &&
  decide (cp.mortar.map SavedMortar.slave).Nodup

/-- 续算被拒绝的原因。 -/
inductive RestartError where
  /-- 稳定键在新离散问题里解析不到：问题不相容。 -/
  | incompatibleProblem
  /-- 检查点里有新问题不存在的对象。 -/
  | orphanKeys
  /-- 检查点里的稳定键重复。 -/
  | duplicateKeys
  /-- 恢复出的状态含暂存乘子（已接受状态不应出现）。 -/
  | stagedState
  /-- 控制参数非法。 -/
  | controlInvalid
  /-- 上一增量起点位移的尺寸与新问题不符。 -/
  | previousU
  /-- 显式积分未绑定或步长非正。 -/
  | explicitUnbound
  deriving DecidableEq, Repr

/-- 检查目标编号，避免一个保存值被复制到多个槽位。 -/
def targetUnique (r : RestoreKeys) (n : Nat) : Bool :=
  decide (usedUids r n).Nodup && decide r.elementSlots.Nodup &&
  decide r.contactSlots.Nodup && decide r.mortarSlots.Nodup

def validPrevious (h : SavedControl) (n : Nat) : Bool :=
  if h.hasPreviousIncrement then h.previousU.length == n && decide (0 < h.previousDt)
  else h.previousU.isEmpty

/-- 只能从已接受层获取检查点。底层 save 仅做键翻译。 -/
def saveAccepted (k : SaveKeys) (s : RunState) : Option Checkpoint := do
  let f := s.accepted
  guard (noStaged f && f.u.length == f.v.length && f.u.length == f.a.length)
  guard (f.contact.all fun c => if c.anchored then decide (0 ≤ c.anchorFace)
    else c.anchorFace == -1)
  let cp ← save k f
  guard (checkpointKeysUnique cp && validPrevious cp.control f.u.length)
  return cp

/-- 唯一的恢复验证路径。低层解码成功并不保证兼容。 -/
def checkedRestore (r : RestoreKeys) (n : Nat) (cp : Checkpoint) : Except RestartError Fields :=
  if cp.stamp ≠ r.stamp ∨ cp.time < 0 then .error .incompatibleProblem
  else if !(checkpointKeysUnique cp && targetUnique r n) then .error .duplicateKeys
  else if !restoreCovers r n cp then .error .orphanKeys
  else if !validPrevious cp.control n then .error .previousU
  else if !cp.elements.all (fun p => r.expectedHistory p.1 == some (historyKind p.2)) then
    .error .incompatibleProblem
  else if !cp.contact.all (fun sc => sc.anchored == sc.anchorFace.isSome) then
    .error .incompatibleProblem
  else
    match restoreCheckpoint r n cp with
    | none => .error .incompatibleProblem
    | some f =>
        if !noStaged f then .error .stagedState
        else if f.contact.any (fun c => c.anchored && decide (c.anchorFace < 0)) then
          .error .incompatibleProblem
        else .ok f

def restartState (r : RestoreKeys) (ndof : Nat) (cp : Checkpoint) (s : RunState) :
    Except RestartError RunState := do
  let f ← checkedRestore r ndof cp
  return seed (reset s) f

/-- 连续与恢复路径共用的已接受边界。环境取得状态前擦除失效载荷，保留有效暂存。 -/
def continueRun (c : Control) (env : StepEnv) (ledger : Ledger)
    (maxOuter stepFuel incFuel : Nat) (s : RunState) : Run × AnalysisOutcome :=
  runAnalysisAux c env maxOuter stepFuel incFuel
    ⟨seed s (clearScratch s.accepted), ledger⟩

def continueExplicit (env : ExplicitEnv) (c : Control) (ledger : Ledger)
    (dt : Int) (fuel : Nat) (s : RunState) : ExplicitRun × ExplicitOutcome :=
  let f := clearScratch s.accepted
  runExplicitAux env c dt fuel ⟨seed s f, some f, ledger⟩

def resumeRun (c : Control) (env : StepEnv) (r : RestoreKeys) (ndof : Nat) (cp : Checkpoint)
    (ledger : Ledger) (maxOuter stepFuel incFuel : Nat) (s : RunState) :
    Except RestartError (Run × AnalysisOutcome) :=
  if ¬ (0 < c.dtMin ∧ 0 ≤ c.doneTol ∧ c.doneTol < c.endtime) then .error .controlInvalid
  else if r.stamp.kind ≠ .nonlinear ∨ c.endtime < cp.time then .error .incompatibleProblem
  else do
    let restored ← restartState r ndof cp s
    return continueRun c env ledger maxOuter stepFuel incFuel restored

def resumeExplicit (env : ExplicitEnv) (c : Control) (r : RestoreKeys) (ndof : Nat)
    (cp : Checkpoint) (ledger : Ledger) (dt : Int) (fuel : Nat) (s : RunState) :
    Except RestartError (ExplicitRun × ExplicitOutcome) :=
  if !(env.bound && decide (0 < dt)) then .error .explicitUnbound
  else if r.stamp.kind ≠ .explicit ∨ c.endtime ≤ 0 then .error .incompatibleProblem
  else do
    let restored ← restartState r ndof cp s
    return continueExplicit env c ledger dt fuel restored

/-- 任意有限的后续请求。每段从已接受边界开始，输出策略由调用方提供。 -/
inductive FutureInput where
  | implicitRun (c : Control) (env : StepEnv) (ledger : Ledger) (outer retries increments : Nat)
  | explicitRun (c : Control) (env : ExplicitEnv) (ledger : Ledger) (dt : Int) (fuel : Nat)
  | read (field : FieldRef)

inductive FutureOutput where
  | implicitResult (outcome : AnalysisOutcome) (frames : Ledger)
  | explicitResult (outcome : ExplicitOutcome) (frames : Ledger) (mirror : Option Fields)
  | value (v : Option Observed)
  deriving DecidableEq

/-- 失败与预算耗尽均结束当前序列，已接受状态可以通过 read 在成功段后观察。 -/
def futureTrace : List FutureInput → Fields → List FutureOutput
  | [], _ => []
  | .read field :: rest, f => .value (f.observe field) :: futureTrace rest f
  | .implicitRun c env l m r n :: rest, f =>
    let (run, o) := continueRun c env l m r n ⟨f, none, 0⟩
    .implicitResult o run.ledger ::
      (if o = .delivered then futureTrace rest run.state.accepted else [])
  | .explicitRun c env l dt n :: rest, f =>
    let (run, o) := continueExplicit env c l dt n ⟨f, none, 0⟩
    .explicitResult o run.ledger run.mirror ::
      (if o = .completed then futureTrace rest run.state.accepted else [])

def FutureEq (a b : Fields) : Prop := ∀ inputs, futureTrace inputs a = futureTrace inputs b

end NovaFEA.Semantics
