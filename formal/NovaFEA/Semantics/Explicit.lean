/-
  显式动力学：力在已接受构形上求值，u / v / a 与时间、增量在同一候选上推进并一次提交，
  节点组件只是提交后写入的镜像（04 阶段）。

  对应 C++：`system/explicit_runner.cpp` 与 `system/explicit/ExplicitSolver.cpp`。

  显式按固定步长推进，按采样网格写帧。
-/
import NovaFEA.Semantics.Analysis

namespace NovaFEA.Semantics

open NovaFEA.Core

/-- 显式环境：已接受构形上的合力与质量给出加速度；写帧是否成功。 -/
structure ExplicitEnv where
  /-- 已接受构形上的合力（外力 − 内力 + 接触力）除以质量得到的加速度。 -/
  accel : Fields → Int → List Int
  /-- 状态是否按当前自由度编号绑定（`ExplicitSolver::integrate` 的尺寸检查）。 -/
  bound : Bool
  /-- 写一帧结果是否成功。 -/
  frameOk : Fields → Bool

/-- 一步显式积分：加速度取自本步的力，速度与位移按中心差分推进。
    对应 `ExplicitSolver::integrate` 的 `a = M⁻¹ f`、`v += a dt`、`u += v dt`。 -/
def integrateFields (a : List Int) (dt : Int) (f : Fields) : Fields :=
  let v' := List.zipWith (fun vi ai => vi + ai * dt) f.v a
  let u' := List.zipWith (fun ui vi => ui + vi * dt) f.u v'
  { f with a := a, v := v', u := u' }

/-- 显式路径的结果。 -/
inductive ExplicitOutcome where
  /-- 到达终点时间。 -/
  | completed
  /-- 完成一步提交。 -/
  | committed
  /-- 状态提交失败。 -/
  | commitFailed
  /-- 提交后写帧失败；已提交增量保留，失败帧不进入索引。 -/
  | frameFailed (frame : Frame)
  /-- 预算耗尽：只表示观察中断。 -/
  | budgetExhausted
  deriving DecidableEq, Repr

/-- 尺寸、绑定和正步长先行检查。失败丢弃候选，成功原子提交。 -/
def explicitStep (env : ExplicitEnv) (dt : Int) (s : RunState) : RunState × ExplicitOutcome :=
  let f := s.accepted
  let a := env.accel f dt
  if env.bound ∧ 0 < dt ∧ f.u.length = f.v.length ∧ f.u.length = f.a.length ∧
      f.u.length = a.length then
    let candidate := { (integrateFields a dt f) with
      time := f.time + dt, increment := f.increment + 1 }
    match acceptTrial sameSize (writeTrial (fun _ => candidate) (beginTrial (discardTrial s))) with
    | .error _ => (discardTrial s, .commitFailed)
    | .ok s' => (s', .committed)
  else (discardTrial s, .commitFailed)

/-- 显式路径的可观察状态：状态层、节点组件镜像与结果索引。 -/
structure ExplicitRun where
  state : RunState
  /-- 节点上的 Displacement / Velocity / Acceleration 镜像。 -/
  mirror : Option Fields
  ledger : Ledger
  deriving DecidableEq, Repr

/-- 一步推进并维护镜像：镜像只在提交成功后由已接受状态写入。 -/
def explicitStepRun (env : ExplicitEnv) (dt : Int) (run : ExplicitRun) :
    ExplicitRun × ExplicitOutcome :=
  let (s', o) := explicitStep env dt run.state
  match o with
  | .committed => ({ run with state := s', mirror := some s'.accepted }, .committed)
  | _ => ({ run with state := s' }, o)

/-- 显式时间循环：没有重试与缩步，每步要么提交要么终止。
    循环条件是已接受时间 `t < total_time`，且不把最后一步截断到终点。 -/
def runExplicitAux (env : ExplicitEnv) (c : Control) (dt : Int) :
    Nat → ExplicitRun → ExplicitRun × ExplicitOutcome
  | 0, run => (run, .budgetExhausted)
  | fuel + 1, run =>
      if decide (run.state.accepted.time < c.endtime) then
        match explicitStepRun env dt run with
        | (run', .committed) =>
            let t := run'.state.accepted.time
            if c.onGrid run.ledger t then
              let frame : Frame := { time := t, index := run.ledger.nextIndex }
              if env.frameOk run'.state.accepted then
                runExplicitAux env c dt fuel
                  { run' with ledger := run.ledger.appendFrame c t }
              else
                ({ run' with ledger := run.ledger }, .frameFailed frame)
            else
              runExplicitAux env c dt fuel run'
        | (run', o) => (run', o)
      else
        (run, .completed)

/-- 入口重新绑定运动量和镜像，只有首帧写成功才建索引。 -/
def startExplicit (c : Control) (env : ExplicitEnv) (n : Nat) (old : RunState) :
    Option ExplicitRun :=
  let fresh := startState c old
  let z := List.replicate n (0 : Int)
  let f := { fresh.accepted with u := z, v := z, a := z }
  if env.frameOk f then
    some ⟨{ fresh with accepted := f }, some f, Ledger.initial c⟩
  else none

/-- 汇总文件与诊断输出均成功才算交付，保留计算结果供诊断。 -/
def explicitDelivered (result : ExplicitRun × ExplicitOutcome)
    (outputOk : Fields → List Frame → Bool) : Bool :=
  result.2 == .completed && outputOk result.1.state.accepted result.1.ledger.frames

end NovaFEA.Semantics
