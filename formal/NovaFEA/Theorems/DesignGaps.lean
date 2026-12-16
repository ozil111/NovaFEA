/-
  修订前实现策略下的两个反例：形式化规格确实能够排除错误行为。

  对应修订前的 `system/nonlinearstatic_runner.cpp`：
  - `dt_try < dt_min` 的早退分支没有调用 `discard_trial()`；
  - ALM 外层达到 `kMaxAlmOuter` 后仍继续提交，而增广函数在返回修正量之前
    已经把新乘子写入候选的暂存字段。

  C++ 已按契约策略修订，这些定理保留为修订前行为的反例。
-/
import NovaFEA.Semantics.Increment

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-- 一个从属节点的接触历史：无锚点、无滑移、乘子为零。 -/
def gapContact : ContactNodeState :=
  { anchored := false
    anchorFace := -1
    anchorWeights := []
    anchorOffset := []
    traction := []
    slipping := false
    normalLambda := 0
    lambdaTrial := 0
    lambdaTrialValid := false }

/-- 两个自由度、一个接触节点、控制器历史为默认值的初始状态。 -/
def gapFields : Fields :=
  { time := 0
    increment := 0
    u := [0, 0]
    v := [0, 0]
    a := [0, 0]
    elements := []
    contact := [gapContact]
    mortar := []
    nonlinear := default }

def gapState : RunState :=
  { accepted := gapFields, trial := none, epoch := 0 }

/-- 步长已低于下限的一次尝试。 -/
def belowMinAttempt : Attempt :=
  { dt := 1
    dtMin := 10
    newton := .converged [0, 0] 1
    alm := .notApplicable
    contactCommitOk := true
    outputOk := true }

/-- Newton 收敛、但 ALM 修正量仍超容差的一次尝试。 -/
def almExceededAttempt : Attempt :=
  { dt := 4
    dtMin := 1
    newton := .converged [1, 2] 3
    alm := .exceedsTolerance 7
    contactCommitOk := true
    outputOk := true }

/-! ## 步长下限。先触发一次 cutback，再检查新候选。 -/

def belowMinScript : List Attempt :=
  [{ belowMinAttempt with dt := 20, newton := .cutback },
   { belowMinAttempt with dt := 5 }]

theorem current_leaves_active_trial_on_step_below_min :
    runIncrement currentPolicy 30 belowMinScript gapState =
      (beginTrial gapState, .failed .stepBelowMinimum) := by
  decide

theorem contract_discards_on_step_below_min :
    runIncrement contractPolicy 30 belowMinScript gapState =
      (gapState, .failed .stepBelowMinimum) := by
  decide

/-- 候选步长恰好达到下限时，允许精确输出时刻截短实际步长。 -/
theorem output_clip_below_min_is_allowed :
    let a := { belowMinAttempt with dt := 10, outputStep := some 1 }
    let r := runIncrement contractPolicy 30 [a] gapState
    r.2 = .accepted a ∧ r.1.accepted.time = 1 ∧
      r.1.accepted.nonlinear.previousDt = 1 ∧ r.1.accepted.nonlinear.nextDt = 10 := by
  decide

/-! ## ALM。前 29 次逐次写入不同乘子，最后一次的结果决定是否提交。 -/

def almPrefix : List Attempt :=
  (List.range 29).map fun i => { almExceededAttempt with alm := .exceedsTolerance (i + 1 : Nat) }

def almLimitScript : List Attempt :=
  almPrefix ++ [{ almExceededAttempt with alm := .exceedsTolerance 30 }]

theorem alm_before_limit_is_still_retrying :
    let r := runIncrement contractPolicy 30 almPrefix gapState
    r.2 = .exhausted ∧ r.1.accepted = gapFields ∧
      r.1.trial = some (stageMultiplier 29 { gapFields with u := [1, 2] }) := by
  decide

theorem legacy_matches_contract_through_29 :
    runIncrement currentPolicy 30 almPrefix gapState =
      runIncrement contractPolicy 30 almPrefix gapState := by
  decide

/-- 最后一次增广后直接提交，脚本没有用乘子 30 再做一次 Newton。 -/
theorem current_accepts_without_alm_convergence :
    let r := runIncrement currentPolicy 30 almLimitScript gapState
    r.2 = .accepted { almExceededAttempt with alm := .exceedsTolerance 30 } ∧
      r.1.trial = none ∧ r.1.accepted.contact =
        [{ gapContact with normalLambda := 30, lambdaTrial := 30 }] := by
  decide

theorem contract_rejects_unconverged_alm :
    runIncrement contractPolicy 30 almLimitScript gapState =
      (beginTrial gapState, .exhausted) := by
  decide

/-- DIRECT 无法缩步，必须清空候选并终止。 -/
theorem direct_rejects_unconverged_alm :
    runIncrement { contractPolicy with directMode := true } 30 almLimitScript gapState =
      (gapState, .failed .almNotConverged) := by
  decide

/-- 自动缩步 4 → 1 后重复增广。若计数未清零，第一次超差就会再次 cutback。 -/
theorem alm_cutback_resets_outer :
    let retry := { almExceededAttempt with dt := 1, alm := .exceedsTolerance 2 }
    runIncrement contractPolicy 30 (almLimitScript ++ [retry]) gapState =
      runIncrement contractPolicy 30 [retry] gapState := by
  decide

/-- 缩步后提交成功，即使帧写入失败也只能看到重试的增量。 -/
theorem alm_cutback_then_output_failure :
    let retry := { almExceededAttempt with dt := 1, alm := .withinTolerance 2, outputOk := false }
    let r := runIncrement contractPolicy 30 (almLimitScript ++ [retry]) gapState
    r.2 = .failed (.output retry) ∧ r.1.accepted.time = 1 ∧ r.1.accepted.increment = 1 ∧
      r.1.trial = none ∧ r.1.accepted.contact =
        [{ gapContact with normalLambda := 2, lambdaTrial := 2 }] := by
  decide

/-- 达标的增广也更新乘子，不能错误地提交上一次重解所用的值。 -/
theorem within_tolerance_promotes_final_multiplier :
    let last := { almExceededAttempt with alm := .withinTolerance 30 }
    let r := runIncrement contractPolicy 30 (almPrefix ++ [last]) gapState
    r.2 = .accepted last ∧ r.1.trial = none ∧ r.1.accepted.contact =
      [{ gapContact with normalLambda := 30, lambdaTrial := 30 }] := by
  decide

/-- 旧的“没有超差”条件无法排除求值失败。把错误编码成零修正甚至会走到提交。 -/
theorem evaluation_error_is_not_zero :
    let bad := { almExceededAttempt with alm := .evaluationFailed }
    let masked := { bad with alm := .withinTolerance 0 }
    (∀ l, bad.alm ≠ .exceedsTolerance l) ∧
      runIncrement contractPolicy 30 [bad] gapState = (gapState, .failed .almEvaluation) ∧
      (runIncrement contractPolicy 30 [masked] gapState).2 = .accepted masked := by
  refine ⟨?_, ?_⟩
  · intro l; simp
  · decide

end NovaFEA.Theorems
