/-
  单个增量的控制流：步长与初值由控制流决定，环境只提供本轮数值结果（04 阶段）。

  对应 C++：`system/nonlinearstatic_runner.cpp` 的增量循环
  （步长下限检查 → 输出时刻截断 → Newton 尝试 → ALM 外层增广 →
    接触历史提交 → 控制器历史 → 状态提交 → 帧输出）。

  与 00 阶段 `Semantics/Increment.lean` 的关系：
  - 00 把步长、Newton 结果、ALM 结果都交给脚本 `Attempt`，用来检查接受与失败语义；
  - 本文件把候选步长、输出时刻截断、缩步与涨步、初值外推都放回控制流，
    环境 `StepEnv` 只回答“给定已接受状态、实际步长与初值，本轮数值结果是什么”。
  - 00 的 `runIncrement` 与全部定理保持不变。

  约定：
  - `fuel` 是显式的重试预算。预算耗尽只表示观察中断，不等于求解器终止；
    `Theorems/Progression.lean` 证明在步长下限为正时，预算有可计算的充分界。
  - 接触可读同一候选的暂存乘子，单元仍从已接受历史积分。
-/
import NovaFEA.Core.Control
import NovaFEA.Core.Output
import NovaFEA.Semantics.Increment

namespace NovaFEA.Semantics

open NovaFEA.Core

/-- 环境对一次尝试的可观察结果。 -/
structure Report where
  newton : NewtonOutcome
  alm : AlmOutcome
  /-- 接触历史是否能在同一候选上成功准备。 -/
  contactCommitOk : Bool
  /-- 收敛迭代上的空间平均力；`none` 表示未声明收敛判据，不计入时间平均力统计。 -/
  avgFlux : Option Int := none
  deriving DecidableEq, Repr

/-- 环境：已接受状态、候选接触表、本次实际步长与控制流给出的初值。 -/
structure StepEnv where
  initialU : List Int := []
  initialContact : List ContactNodeState := []
  report : Fields → List ContactNodeState → Int → List Int → Report
  /-- 写一帧结果是否成功。 -/
  frameOk : Fields → Bool
  /-- 收尾（最终帧之后的 PVD 与接触 CSV）是否成功。 -/
  collectionOk : Fields → List Frame → Bool

/-- 增量终止失败的原因。 -/
inductive StepFailure where
  | stepBelowMinimum
  | newtonFatal
  | newtonNotConverged
  | contactCommit
  | stateCommit
  | almNotConverged
  | almEvaluation
  deriving DecidableEq, Repr

/-- 一次增量控制流的结果。`accepted` 携带实际推进步长与平衡迭代次数。 -/
inductive StepOutcome where
  | accepted (dt : Int) (iters : Nat)
  | failed (f : StepFailure)
  | budgetExhausted
  deriving DecidableEq, Repr

/-- 重试预算的度量：候选步长相对下限的余量乘以外层余量，加上外层剩余次数。
    每次缩步严格减小第一项，每次 ALM 重解严格减小第二项。 -/
def retryMeasure (c : Control) (maxOuter : Nat) (dtTry : Int) (outer : Nat) : Nat :=
  ((dtTry - c.dtMin + 1).toNat + 1) * (maxOuter + 1) + (maxOuter - outer)

/-- 提交阶段：接触历史准备失败则整个增量被拒绝；否则把进度与控制器历史写入候选，
    由状态层一次性提交。 -/
def finishStep (c : Control) (r : Report) (dtTry dtStep : Int) (iters : Nat)
    (s : RunState) : RunState × StepOutcome :=
  if !r.contactCommitOk then
    (discardTrial s, .failed .contactCommit)
  else
    let s' := writeTrial (fun t => c.commitFields s.accepted t dtTry dtStep iters r.avgFlux) s
    match acceptTrial sameSize s' with
    | .error _ => (discardTrial s', .failed .stateCommit)
    | .ok s'' => (s'', .accepted dtStep iters)

/-- 单个增量的控制流。`fuel` 是重试预算，`outer` 是当前步长尝试内的 ALM 外层次数。 -/
def runStepAux (c : Control) (env : StepEnv) (maxOuter : Nat) :
    Nat → Nat → Int → RunState → RunState × StepOutcome
  | 0, _, _, s => (s, .budgetExhausted)
  | fuel + 1, outer, dtTry, s =>
      if dtTry < c.dtMin then
        -- 步长低于下限：终止失败，不留活动试算。
        (discardTrial s, .failed .stepBelowMinimum)
      else
        let dtStep := c.clipStep s.accepted.time dtTry
        let guess := initialGuess c s.accepted dtStep
        let r := env.report s.accepted (s.trial.getD s.accepted).contact dtStep guess
        match r.newton with
        | .fatal => (discardTrial s, .failed .newtonFatal)
        | .cutback =>
            if c.direct then
              (discardTrial s, .failed .newtonNotConverged)
            else
              -- 丢弃整个候选，从同一已接受状态重建，外层计数清零，按实际尝试步长缩步。
              runStepAux c env maxOuter fuel 0 (cutbackDt dtStep) (beginTrial (discardTrial s))
        | .notConverged =>
            if c.direct then
              (discardTrial s, .failed .newtonNotConverged)
            else
              runStepAux c env maxOuter fuel 0 (cutbackDt dtStep) (beginTrial (discardTrial s))
        | .converged u iters =>
            let s1 := writeTrial (fun t => { t with u := u }) s
            match r.alm with
            | .exceedsTolerance l =>
                -- 增广先把新乘子写入候选的暂存字段，再由控制流决定是否重解。
                let s2 := writeTrial (stageMultiplier l) s1
                if outer + 1 < maxOuter then
                  -- 同一目标内不结束试算：保留候选与暂存乘子重解。
                  runStepAux c env maxOuter fuel (outer + 1) dtTry s2
                else if c.direct then
                  (discardTrial s2, .failed .almNotConverged)
                else
                  runStepAux c env maxOuter fuel 0 (cutbackDt dtStep) (beginTrial (discardTrial s2))
            | .evaluationFailed => (discardTrial s1, .failed .almEvaluation)
            | .notApplicable => finishStep c r dtTry dtStep iters s1
            | .withinTolerance l =>
                finishStep c r dtTry dtStep iters (writeTrial (stageMultiplier l) s1)

/-- 增量入口：丢弃上一候选，从已接受状态开始新的试算，候选步长取自控制器历史。 -/
def runStep (c : Control) (env : StepEnv) (maxOuter fuel : Nat) (s : RunState) :
    RunState × StepOutcome :=
  runStepAux c env maxOuter fuel 0 (c.candidateDt s.accepted) (beginTrial (discardTrial s))

end NovaFEA.Semantics
