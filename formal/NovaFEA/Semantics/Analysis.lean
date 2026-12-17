/-
  完整分析流程：多个增量、帧输出、收尾交付，以及“增量接受 / 分析完成 / 结果交付”的区分
  （04 阶段）。

  对应 C++：`system/nonlinearstatic_runner.cpp` 的
  `while (accepted.time < endtime - tol)` 增量循环、提交后的帧输出，
  以及循环之后的 `write_final_frame_if_needed` / `write_pvd` / `write_contact_csv`。

  结果类型刻意分开三件事：
  - 增量接受：状态层提交成功（由 `Step.lean` 的 `.accepted` 表达）；
  - 分析完成：已接受时间到达终点（`Control.finished`）；
  - 结果交付：帧序列与索引文件完整写出（`deliver`）。
  提交后输出失败保留已提交增量，但结果不完整，调用方不得当成正式结果。
-/
import NovaFEA.Semantics.Step

namespace NovaFEA.Semantics

open NovaFEA.Core

/-- 分析级状态：状态层与结果索引。 -/
structure Run where
  state : RunState
  ledger : Ledger
  deriving DecidableEq, Repr

/-- 一次分析的结果。 -/
inductive AnalysisOutcome where
  /-- 分析完成且结果完整交付。 -/
  | delivered
  /-- 分析未完成即终止失败；已接受状态停在最后一次提交。 -/
  | computationFailed (f : StepFailure)
  /-- 提交后写帧失败；已提交增量保留，失败帧不进入结果索引。 -/
  | frameFailed (frame : Frame)
  /-- 分析完成但收尾输出失败（最终帧、PVD 或接触 CSV）。 -/
  | deliveryFailed
  /-- 预算耗尽：只表示观察中断，不等于求解器终止。 -/
  | budgetExhausted
  deriving DecidableEq, Repr

/-- 收尾阶段的结果。 -/
inductive DeliveryResult where
  | ok
  | frameFailed (frame : Frame)
  | collectionFailed
  deriving DecidableEq, Repr

/-- 是否需要补最终帧：索引为空，或最后一帧早于当前时间。 -/
def needsFinalFrame (l : Ledger) (t : Int) : Bool :=
  match l.frames.getLast? with
  | none => true
  | some fr => decide (fr.time < t)

/-- 收尾：必要时补最终帧，再写 PVD 与接触 CSV。 -/
def deliver (c : Control) (env : StepEnv) (f : Fields) (l : Ledger) : Ledger × DeliveryResult :=
  if needsFinalFrame l f.time then
    if env.frameOk f then
      let l' := l.appendFrame c f.time
      if env.collectionOk f l'.frames then (l', .ok) else (l', .collectionFailed)
    else
      (l, .frameFailed { time := f.time, index := l.nextIndex })
  else
    if env.collectionOk f l.frames then (l, .ok) else (l, .collectionFailed)

/-- 完整分析流程。`incFuel` 是增量预算，`stepFuel` 是每个增量内的重试预算。 -/
def runAnalysisAux (c : Control) (env : StepEnv) (maxOuter stepFuel : Nat) :
    Nat → Run → Run × AnalysisOutcome
  | 0, run => (run, .budgetExhausted)
  | incFuel + 1, run =>
      if c.finished run.state.accepted then
        match deliver c env run.state.accepted run.ledger with
        | (l, .ok) => ({ run with ledger := l }, .delivered)
        | (l, .frameFailed fr) => ({ run with ledger := l }, .frameFailed fr)
        | (l, .collectionFailed) => ({ run with ledger := l }, .deliveryFailed)
      else
        match runStep c env maxOuter stepFuel run.state with
        | (s', .accepted _ _) =>
            let t := s'.accepted.time
            if c.frameDue run.ledger t then
              let frame : Frame := { time := t, index := run.ledger.nextIndex }
              if 0 < c.dtMin ∧ 0 ≤ c.doneTol ∧ c.doneTol < c.endtime ∧
      noStaged s'.accepted ∧ env.frameOk s'.accepted then
                runAnalysisAux c env maxOuter stepFuel incFuel
                  { state := s', ledger := run.ledger.appendFrame c t }
              else
                ({ state := s', ledger := run.ledger }, .frameFailed frame)
            else
              runAnalysisAux c env maxOuter stepFuel incFuel { run with state := s' }
        | (s', .failed f) => ({ run with state := s' }, .computationFailed f)
        | (s', .budgetExhausted) => ({ run with state := s' }, .budgetExhausted)

/-- 分析入口的状态：`reset()` 清空状态并递增世代，`seed()` 写入准备阶段绑定的
    初始控制器历史（首个候选步长）。 -/
def startState (c : Control) (s : RunState) : RunState :=
  seed (reset s)
    { time := 0
      increment := 0
      u := []
      v := []
      a := []
      elements := []
      contact := []
      mortar := []
      nonlinear :=
        { nextDt := c.initialDt
          consecutiveFastIncrements := 0
          previousDt := 0
          previousU := []
          hasPreviousIncrement := false
          fluxSum := 0
          fluxCount := 0 } }

/-- 分析入口：控制参数非法、初始历史含暂存值或初始帧写失败时不启动（`begin_frame_series`）。 -/
def startRun (c : Control) (env : StepEnv) (s : RunState) : Option Run :=
  let fresh := startState c s
  let s' := { fresh with accepted := { fresh.accepted with
    u := env.initialU, contact := env.initialContact } }
  if 0 < c.dtMin ∧ 0 ≤ c.doneTol ∧ c.doneTol < c.endtime ∧
      noStaged s'.accepted ∧ env.frameOk s'.accepted then
    some { state := s', ledger := Ledger.initial c }
  else
    none

/-- 完整分析入口。 -/
def runAnalysis (c : Control) (env : StepEnv) (maxOuter stepFuel incFuel : Nat) (s : RunState) :
    Option (Run × AnalysisOutcome) :=
  match startRun c env s with
  | none => none
  | some run => some (runAnalysisAux c env maxOuter stepFuel incFuel run)

end NovaFEA.Semantics
