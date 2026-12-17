/-
  单个增量的尝试脚本、策略与结果（第一版）。

  环境（Newton 结果、ALM 修正量、接触提交、输出、步长）作为输入脚本，
  控制流由 `Increment.lean` 中的模型给出。`Policy` 保留修订前的两处分支。
  求值错误误报为零修正的旧接口由 DesignGaps 单独构造。
-/
import NovaFEA.Core.Fields

namespace NovaFEA.Semantics

/-- 一次 Newton 尝试的结果。对应 `nonlinearstatic::NewtonStatus`。 -/
inductive NewtonOutcome where
  | converged (u : List Int) (iters : Nat)
  | notConverged
  | cutback
  | fatal
  deriving DecidableEq, Repr

/-- 收敛试算上的 ALM 乘子修正量与容差的比较结果。
    达标与超差两条路径都携带增广写入候选的暂存乘子。 -/
inductive AlmOutcome where
  | notApplicable
  | withinTolerance (lambda : Int)
  | exceedsTolerance (lambda : Int)
  /-- 任一接触求值失败，或修正量、容差非有限。 -/
  | evaluationFailed
  deriving DecidableEq, Repr

/-- 一次尝试：环境返回给控制流的全部可观察结果。 -/
structure Attempt where
  /-- 输出时刻截断前的候选步长。 -/
  dt : Int
  /-- 若命中精确输出时刻，实际推进步长可小于 dtMin。 -/
  outputStep : Option Int := none
  dtMin : Int
  newton : NewtonOutcome
  alm : AlmOutcome
  contactCommitOk : Bool
  outputOk : Bool
  deriving DecidableEq, Repr

/-- 输出时刻只能缩短候选步长。正步长由脚本提供。 -/
def Attempt.actualDt (a : Attempt) : Int :=
  min a.dt (a.outputStep.getD a.dt)

/-- 数值接受条件独立于提交和输出。Newton 与 ALM 判据来自本轮脚本。 -/
def AlmOutcome.eligible (outcome : AlmOutcome) : Prop :=
  outcome = .notApplicable ∨ ∃ l, outcome = .withinTolerance l

def Attempt.numericallyEligible (a : Attempt) : Prop :=
  (∃ u iters, a.newton = .converged u iters) ∧
    a.alm.eligible

/-- 控制流策略。两个开关区分状态契约与旧实现。 -/
structure Policy where
  /-- DIRECT 模式：cutback / 不收敛直接终止，不缩步重试。 -/
  directMode : Bool
  /-- 步长低于下限时终止失败之前是否先丢弃试算
      （`nonlinearstatic_runner.cpp` 的 `dt_try < dt_min` 早退分支）。 -/
  discardOnStepBelowMin : Bool
  /-- ALM 外层达到上限仍未收敛时是否拒绝接受
      （修订前的 runner 在此处仍会提交）。 -/
  requireAlmConverged : Bool
  deriving DecidableEq, Repr

/-- 契约策略：终止失败不留活动试算；接受必须以 ALM 收敛为前提。 -/
def contractPolicy : Policy :=
  { directMode := false, discardOnStepBelowMin := true, requireAlmConverged := true }

/-- 修订前的实现策略：反映 `nonlinearstatic_runner.cpp` 在本次修订之前的控制流，
    保留为反例。C++ 已按 `contractPolicy` 的语义实现。 -/
def currentPolicy : Policy :=
  { directMode := false, discardOnStepBelowMin := false, requireAlmConverged := false }

/-- 终止失败的原因。 -/
inductive Failure where
  | stepBelowMinimum
  | newtonFatal
  | newtonNotConverged
  | contactCommit
  | stateCommit
  | almNotConverged
  | almEvaluation
  | output (committed : Attempt)
  deriving DecidableEq, Repr

/-- 一次增量控制流的结果。`accepted` 携带产生接受的那次尝试。 -/
inductive Outcome where
  | accepted (a : Attempt)
  | failed (f : Failure)
  | exhausted
  deriving DecidableEq, Repr

/-- 无论后续输出是否成功，都保留产生提交的那次尝试。 -/
def Outcome.committedAttempt : Outcome → Option Attempt
  | .accepted a | .failed (.output a) => some a
  | _ => none

end NovaFEA.Semantics
