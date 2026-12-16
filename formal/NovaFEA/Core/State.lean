/-
  NovaFEA 状态层的形式化模型（第一版）。

  对应 C++：`system/state/StateManager.h`、`system/state/StateManager.cpp`。
  契约文档：`docs/state.md`。

  本文件只表达状态层的结构与操作，不涉及任何求解器数值。
-/

namespace NovaFEA.Core

/-- 状态层：权威的已接受状态、可选的试算候选，以及重置世代计数。
    对应 `state::StateManager` 的 `accepted_` / `trial_` + `trial_active_` / `epoch_`。
    `trial = none` 表示没有活动试算。 -/
structure SolverState (S : Type) where
  accepted : S
  trial : Option S
  epoch : Nat
  deriving DecidableEq, Repr

/-- `begin_trial()`：没有活动试算时把已接受状态整体复制为候选；
    已有活动试算时原样返回（幂等）。
    幂等性是 ALM 外层在同一候选内重解、暂存乘子继续有效的基础。 -/
def beginTrial {S : Type} (s : SolverState S) : SolverState S :=
  match s.trial with
  | none => { s with trial := some s.accepted }
  | some _ => s

/-- `discard_trial()`：丢弃候选全部内容。幂等，已接受状态不变。 -/
def discardTrial {S : Type} (s : SolverState S) : SolverState S :=
  { s with trial := none }

/-- `accept_trial()` 的失败原因。 -/
inductive CommitError where
  | noActiveTrial
  | sizeMismatch
  deriving DecidableEq, Repr

/-- `accept_trial()`：把候选整体提升为已接受状态。
    没有活动试算或尺寸不符时返回失败，且不写入任何部分结果。
    `sameSize` 对应 `StateManager.cpp` 中 `accepted_.u.size() != trial_.u.size()` 的检查，
    作为显式参数传入以保持状态层对载荷类型的无关性。 -/
def acceptTrial {S : Type} (sameSize : S → S → Bool) (s : SolverState S) :
    Except CommitError (SolverState S) :=
  match s.trial with
  | none => .error .noActiveTrial
  | some t =>
      if sameSize s.accepted t then
        .ok { s with accepted := t, trial := none }
      else
        .error .sizeMismatch

/-- `seed()`：初始化 / 重启动入口，整体替换已接受状态并丢弃候选。
    它不是提交路径。 -/
def seed {S : Type} (s : SolverState S) (a : S) : SolverState S :=
  { s with accepted := a, trial := none }

/-- `reset()`：新模型或重新准备时清空全部状态并递增 epoch。 -/
def reset {S : Type} [Inhabited S] (s : SolverState S) : SolverState S :=
  { accepted := default, trial := none, epoch := s.epoch + 1 }

/-- 试算期间的写入：只在候选活动时改写候选，已接受状态永远不被触及。
    Newton 试算、ALM 增广、接触历史提交都通过它写候选。 -/
def writeTrial {S : Type} (f : S → S) (s : SolverState S) : SolverState S :=
  match s.trial with
  | none => s
  | some t => { s with trial := some (f t) }

end NovaFEA.Core
