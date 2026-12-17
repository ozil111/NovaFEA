/-
  非线性静力单个增量的控制流模型（第一版）。

  主要分支对应 `system/nonlinearstatic_runner.cpp` 的增量循环（371-626 行）：
  步长下限检查 → Newton 尝试 → ALM 外层增广 → 接触历史提交 → 控制器历史 → 提交 → 输出。

  环境结果由 `Attempt` 脚本给出；控制流由本文件决定。
-/
import NovaFEA.Semantics.Attempt

namespace NovaFEA.Semantics

open NovaFEA.Core

/-- 状态层在一次增量中的状态类型。 -/
abbrev RunState := SolverState Fields

/-- 提交前写入候选的增量结果与增量控制器历史。
    对应 runner 中写 `trial.time` / `trial.increment` / `trial.nonlinear` 的那一段：
    时间与增量号取自已接受状态，控制器历史与位移在同一次 `accept_trial()` 中生效。 -/
def commitCandidate (a : Attempt) (iters : Nat) (s : RunState) : RunState :=
  writeTrial (fun t =>
    promoteStaged
      { t with
        time := s.accepted.time + a.actualDt
        increment := s.accepted.increment + 1
        nonlinear :=
          { t.nonlinear with
            nextDt := a.dt
            previousDt := a.actualDt
            previousU := s.accepted.u
            hasPreviousIncrement := true
            consecutiveFastIncrements :=
              if iters ≤ 4 then t.nonlinear.consecutiveFastIncrements + 1 else 0 } }) s

/-- 提交之后的诊断与输出阶段：只读已接受状态。输出失败不回滚已提交状态。 -/
def afterCommit (a : Attempt) (s : RunState) : RunState × Outcome :=
  if a.outputOk then (s, .accepted a) else (s, .failed (.output a))

/-- 唯一的提交边界。`accept_trial()` 失败时丢弃候选并报告终止失败。 -/
def commitOrFail (a : Attempt) (s : RunState) : RunState × Outcome :=
  match acceptTrial sameSize s with
  | .error _ => (discardTrial s, .failed .stateCommit)
  | .ok s' => afterCommit a s'

/-- 收敛后的提交阶段：接触历史提交失败则整个增量被拒绝。 -/
def finishIncrement (a : Attempt) (iters : Nat) (s : RunState) : RunState × Outcome :=
  if !a.contactCommitOk then
    (discardTrial s, .failed .contactCommit)
  else
    commitOrFail a (commitCandidate a iters s)

/-- 单个增量的控制流。`outer` 是当前增量尝试内的 ALM 外层增广次数。 -/
def runIncrementAux (p : Policy) (maxOuter : Nat) (outer : Nat) :
    List Attempt → RunState → RunState × Outcome
  | [], s => (s, .exhausted)
  | a :: rest, s =>
      if a.dt < a.dtMin then
        -- 步长低于下限：终止失败。是否先丢弃试算由策略决定。
        (if p.discardOnStepBelowMin then discardTrial s else s, .failed .stepBelowMinimum)
      else
        match a.newton with
        | .fatal => (discardTrial s, .failed .newtonFatal)
        | .cutback =>
            if p.directMode then
              (discardTrial s, .failed .newtonNotConverged)
            else
              -- 丢弃整个试算，下一次尝试从同一已接受状态重建，外层计数清零。
              runIncrementAux p maxOuter 0 rest (beginTrial (discardTrial s))
        | .notConverged =>
            if p.directMode then
              (discardTrial s, .failed .newtonNotConverged)
            else
              runIncrementAux p maxOuter 0 rest (beginTrial (discardTrial s))
        | .converged u iters =>
            let s1 := writeTrial (fun t => { t with u := u }) s
            match a.alm with
            | .exceedsTolerance lambda =>
                -- 增广先把新乘子写入候选的暂存字段，再由控制流决定是否重解。
                let s2 := writeTrial (stageMultiplier lambda) s1
                if outer + 1 < maxOuter then
                  -- 同一目标内不结束试算：保留候选与暂存乘子重解。
                  runIncrementAux p maxOuter (outer + 1) rest s2
                else if p.requireAlmConverged then
                  if p.directMode then
                    (discardTrial s2, .failed .almNotConverged)
                  else
                    -- 与 Newton cutback 相同，缩步后的步长由下一条脚本提供。
                    runIncrementAux p maxOuter 0 rest (beginTrial (discardTrial s2))
                else
                  finishIncrement a iters s2
            | .evaluationFailed => (discardTrial s1, .failed .almEvaluation)
            | .notApplicable => finishIncrement a iters s1
            | .withinTolerance lambda =>
                finishIncrement a iters (writeTrial (stageMultiplier lambda) s1)

/-- 增量入口：丢弃上一候选，从已接受状态开始新的试算。
    对应 runner 增量循环开头的 `discard_trial(); begin_trial();`。 -/
def runIncrement (p : Policy) (maxOuter : Nat) (as : List Attempt) (s : RunState) :
    RunState × Outcome :=
  runIncrementAux p maxOuter 0 as (beginTrial (discardTrial s))

end NovaFEA.Semantics
