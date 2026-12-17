/-
  04 阶段的合法实例与反例。

  合法实例：双块拉伸形状的四个增量、精确输出时刻、涨步、DIRECT 与自动缩步的对照。
  反例：去掉正步长前提的停滞、修订前的输出时刻截断、修订前的写帧顺序、
  修订前的分析入口、修订前的完成判定、显式未绑定时的静默提交、
  模态未收敛仍报告完成、一步完成型分析读取旧状态。
-/
import NovaFEA.Theorems.Progression
import NovaFEA.Theorems.CompositionGaps

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 具体实例 -/

/-- 双块拉伸算例形状的控制参数：终点 4、精确输出时刻 1～4、采样间隔 2、自动增量。 -/
def twoBlockControl : Control :=
  { endtime := 4
    dtMin := 1
    dtMax := 8
    initialDt := 2
    direct := false
    outputTimes := [1, 2, 3, 4]
    gridInterval := 2
    doneTol := 0
    extrapolate := true
    extrapDen := 10 }

/-- 已按两个自由度绑定的初始状态（`bind` 属于环境；控制器初值来自准备阶段）。 -/
def boundFields : Fields :=
  { time := 0
    increment := 0
    u := [0, 0]
    v := [0, 0]
    a := [0, 0]
    elements := []
    contact := []
    mortar := []
    nonlinear :=
      { nextDt := twoBlockControl.initialDt
        consecutiveFastIncrements := 0
        previousDt := 0
        previousU := []
        hasPreviousIncrement := false
        fluxSum := 0
        fluxCount := 0 } }

def boundState : RunState := { accepted := boundFields, trial := none, epoch := 0 }

/-- 双块形状分析的起点：状态层与只含初始帧的索引。 -/
def twoBlockRun : Run := { state := boundState, ledger := Ledger.initial twoBlockControl }

/-- 始终收敛的环境：Newton 一次收敛、ALM 不适用、接触历史可提交、写帧与收尾成功。 -/
def convergingEnv : StepEnv :=
  { initialU := [0, 0]
    report := fun _ _ _ _ =>
      { newton := .converged [1, 2] 3
        alm := .notApplicable
        contactCommitOk := true
        avgFlux := some 5 }
    frameOk := fun _ => true
    collectionOk := fun _ _ => true }

/-- 永不收敛的环境：Newton 达到迭代上限。 -/
def neverConvergedEnv : StepEnv :=
  { initialU := [0, 0]
    report := fun _ _ _ _ =>
      { newton := .notConverged
        alm := .notApplicable
        contactCommitOk := true
        avgFlux := none }
    frameOk := fun _ => true
    collectionOk := fun _ _ => true }

/-- 写帧始终失败的环境。 -/
def failingFrameEnv : StepEnv := { convergingEnv with frameOk := fun _ => false }

/-! ## 合法实例 -/

/-- 已绑定的循环入口：四个增量推进到终点并交付结果。 -/
theorem twoBlock_analysis_delivered :
    (runAnalysisAux twoBlockControl convergingEnv kMaxAlmOuter 1 5 twoBlockRun).2 = .delivered := by
  decide

/-- 交付时已接受时间到达终点、增量号为 4，索引含初始帧与四个增量帧。 -/
theorem twoBlock_delivered_state :
    (runAnalysisAux twoBlockControl convergingEnv kMaxAlmOuter 1 5 twoBlockRun).1.state.accepted.time = 4 ∧
      (runAnalysisAux twoBlockControl convergingEnv kMaxAlmOuter 1 5 twoBlockRun).1.state.accepted.increment = 4 ∧
      (runAnalysisAux twoBlockControl convergingEnv kMaxAlmOuter 1 5 twoBlockRun).1.ledger.frames.length = 5 := by
  decide

/-- 精确输出时刻截断：候选步长 2 被截到 1，增量仍被接受。 -/
theorem twoBlock_output_clip_shortens_step :
    (runStep twoBlockControl convergingEnv kMaxAlmOuter 1 boundState).2 = .accepted 1 3 := by
  decide

/-- 连续两个快速增量后涨步：下一候选步长从 2 涨到 3，并受步长上限约束。 -/
theorem twoBlock_growth_after_two_fast_increments :
    (runAnalysisAux twoBlockControl convergingEnv kMaxAlmOuter 1 2 twoBlockRun).1.state.accepted.nonlinear.nextDt
      = 3 := by
  decide

/-- 自动增量：永不收敛时缩步，候选步长落到下限以下后明确失败，已接受状态不变。 -/
theorem twoBlock_auto_cutback_stops_below_min :
    (runStep twoBlockControl neverConvergedEnv kMaxAlmOuter 8 boundState).2
      = .failed .stepBelowMinimum ∧
      (runStep twoBlockControl neverConvergedEnv kMaxAlmOuter 8 boundState).1.accepted
        = boundState.accepted := by
  decide

/-- DIRECT 固定增量：同样的不收敛立即终止，不缩步重试。 -/
theorem twoBlock_direct_stops_without_cutback :
    (runStep { twoBlockControl with direct := true } neverConvergedEnv kMaxAlmOuter 8 boundState).2
      = .failed .newtonNotConverged := by
  decide

/-- 提交后写帧失败：已提交增量保留，失败帧不进入索引。 -/
theorem twoBlock_frame_failure_keeps_increment :
    (runAnalysisAux twoBlockControl failingFrameEnv kMaxAlmOuter 1 5 twoBlockRun).2
        = .frameFailed { time := 1, index := 1 } ∧
      (runAnalysisAux twoBlockControl failingFrameEnv kMaxAlmOuter 1 5 twoBlockRun).1.state.accepted.increment
        = 1 ∧
      (runAnalysisAux twoBlockControl failingFrameEnv kMaxAlmOuter 1 5 twoBlockRun).1.ledger.frames.length
        = 1 := by
  decide

/-! ## 反例：去掉正步长前提 -/

/-- 去掉正步长前提：步长下限与初始步长都为零，没有输出时刻与采样网格。 -/
def stalledControl : Control :=
  { twoBlockControl with dtMin := 0, initialDt := 0, outputTimes := [], gridInterval := 0 }

def stalledFields : Fields :=
  { boundFields with nonlinear := { boundFields.nonlinear with nextDt := 0 } }

def stalledState : RunState := { accepted := stalledFields, trial := none, epoch := 0 }

def stalledRun : Run := { state := stalledState, ledger := Ledger.initial stalledControl }

/-- 零步长被接受：时间与增量号不前进（增量号仍加一），分析永远到不了终点。 -/
theorem stalled_step_accepts_zero_dt :
    (runStep stalledControl convergingEnv kMaxAlmOuter 1 stalledState).2 = .accepted 0 3 ∧
      (runStep stalledControl convergingEnv kMaxAlmOuter 1 stalledState).1.accepted.time = 0 := by
  decide

/-- 去掉正步长前提后，无论给多少增量预算，分析都停在预算耗尽。 -/
theorem stalled_analysis_exhausts_budget :
    (runAnalysisAux stalledControl convergingEnv kMaxAlmOuter 1 3 stalledRun).2 = .budgetExhausted ∧
      (runAnalysisAux stalledControl convergingEnv kMaxAlmOuter 1 3 stalledRun).1.state.accepted.time = 0 := by
  decide

/-! ## 反例：修订前的输出时刻截断 -/

/-- 修订前的截断策略：直接取第一个输出时刻，不检查它是否已经到达。 -/
def clipStepLegacy (c : Control) (t dt : Int) : Int :=
  match c.outputTimes with
  | [] => dt
  | tOut :: _ => tOut - t

/-- 已经到达的输出时刻会截出反向步长。 -/
theorem legacy_clip_can_go_backwards :
    clipStepLegacy { twoBlockControl with outputTimes := [0] } 1 2 = -1 := by
  decide

/-- 契约策略跳过已到达的时刻，候选步长保持为正。 -/
theorem contract_clip_skips_reached_time :
    ({ twoBlockControl with outputTimes := [0] } : Control).clipStep 1 2 = 2 := by
  decide

/-! ## 反例：修订前的写帧顺序 -/

/-- 修订前的写帧顺序：先记索引，再写文件。 -/
def writeFrameLegacy (c : Control) (env : StepEnv) (l : Ledger) (f : Fields) : Ledger × Bool :=
  let l' := l.appendFrame c f.time
  if env.frameOk f then (l', true) else (l', false)

/-- 写失败的帧留在结果索引里，与 `frame_not_in_ledger` 矛盾。 -/
theorem legacy_index_keeps_failed_frame (c : Control) (env : StepEnv) (l : Ledger) (f : Fields)
    (hfail : env.frameOk f = false) :
    ({ time := f.time, index := l.nextIndex } : Frame) ∈ (writeFrameLegacy c env l f).1.frames := by
  simp [writeFrameLegacy, hfail, appendFrame_frames]

/-! ## 反例：修订前的分析入口 -/

/-- 修订前的入口：不 reset 也不 seed，直接沿用上一次分析的状态。 -/
def startRunKeep (c : Control) (s : RunState) : Run :=
  { state := s, ledger := Ledger.initial c }

/-- 沿用旧状态的分析从上一次的时间、增量与历史开始；契约入口从空状态开始。 -/
theorem keep_state_inherits_previous_analysis (c : Control) (s : RunState)
    (h : s.accepted.time = 3) :
    (startRunKeep c s).state.accepted.time = 3 ∧ (startState c s).accepted.time = 0 :=
  ⟨h, by simp [startState, seed, reset]⟩

/-! ## 反例：修订前的完成判定 -/

/-- 修订前的完成判定：只要时间推进过就算完成。 -/
def finishedLegacy (f : Fields) : Bool := decide (0 < f.time)

/-- 时间推进过但没到终点时，修订前判定会误报完成。 -/
theorem legacy_finish_reports_success_early (c : Control) (f : Fields)
    (h : 0 < f.time) (hnot : f.time < c.endtime - c.doneTol) :
    finishedLegacy f = true ∧ c.finished f = false := by
  simp [finishedLegacy, Control.finished]
  omega

/-! ## 反例：显式未绑定时的静默提交 -/

def legacyExplicitStep (env : ExplicitEnv) (dt : Int) (s : RunState) : RunState × ExplicitOutcome :=
  let t := beginTrial s
  let a := if env.bound then env.accel s.accepted dt else []
  let advanced : Fields → Fields := fun f =>
    let g := if env.bound then integrateFields a dt f else f
    { g with time := s.accepted.time + dt, increment := s.accepted.increment + 1 }
  let t' := writeTrial advanced t
  match acceptTrial sameSize t' with
  | .error _ => (t', .commitFailed)
  | .ok s' => (s', .committed)

/-- 状态未按自由度编号绑定时，积分静默返回，但时间与增量照常提交。 -/
theorem explicit_unbound_commits_time_without_motion (env : ExplicitEnv) (h : env.bound = false)
    (dt : Int) (s s' : RunState) (htr : s.trial = none)
    (hc : legacyExplicitStep env dt s = (s', .committed)) :
    s'.accepted.time = s.accepted.time + dt ∧
      s'.accepted.u = s.accepted.u ∧
      s'.accepted.v = s.accepted.v ∧
      s'.accepted.a = s.accepted.a := by
  unfold legacyExplicitStep at hc
  dsimp only [] at hc
  cases hacc : acceptTrial sameSize
      (writeTrial
        (fun f =>
          { (if env.bound then integrateFields (if env.bound then env.accel s.accepted dt else []) dt f
             else f) with
            time := s.accepted.time + dt, increment := s.accepted.increment + 1 })
        (beginTrial s)) with
  | error e => simp [hacc] at hc
  | ok s'' =>
    simp only [hacc, Prod.mk.injEq] at hc
    obtain ⟨rfl, _⟩ := hc
    obtain ⟨t', ht', _, hs''⟩ := acceptTrial_ok_shape hacc
    have hbt : (beginTrial s).trial = some s.accepted := by simp [beginTrial, htr]
    have hshape : t' =
        { (if env.bound then integrateFields (if env.bound then env.accel s.accepted dt else []) dt
             s.accepted
           else s.accepted) with
          time := s.accepted.time + dt, increment := s.accepted.increment + 1 } := by
      simp [writeTrial, hbt] at ht'
      exact ht'.symm
    subst hs''
    rw [hshape]
    refine ⟨rfl, ?_, ?_, ?_⟩
    · simp [h]
    · simp [h]
    · simp [h]

/-! ## 反例：模态未收敛仍报告完成 -/

/-- 旧模态策略只告警，保留为反例。 -/
def legacyOneShot (a : OneShot) : OneShotOutcome :=
  match a.kind with
  | .linearStatic =>
      if !a.hasDofs then .rejected
      else if !a.assembleOk || !a.solveOk then .rejected
      else if !a.exportOk then .exportFailed
      else .completed
  | .modal =>
      if !a.hasDofs || !a.positiveMass || a.modes = 0 || !a.assembleOk || !a.solveOk then .rejected
      else if !a.exportOk then .exportFailed
      else .completed
  | .nonlinearStatic => .rejected
  | .explicit => .rejected

/-- 子空间迭代未收敛时，旧完成条件仍报告完成；严格规格拒绝。 -/
theorem modal_unconverged_reported_as_completed (a : OneShot)
    (hk : a.kind = .modal) (hdofs : a.hasDofs = true) (hmass : a.positiveMass = true)
    (hmodes : a.modes ≠ 0) (hasm : a.assembleOk = true) (hsolve : a.solveOk = true)
    (hexp : a.exportOk = true) (hconv : a.eigenConverged = false) :
    legacyOneShot a = .completed ∧ runOneShot a = .rejected := by
  unfold runOneShot legacyOneShot
  rw [hk]
  simp [hdofs, hmass, hmodes, hasm, hsolve, hexp, hconv]

/-! ## 反例：一步完成型分析读取旧状态 -/

/-- 修订前策略：一步完成型分析从上一次分析的已接受状态取初值。 -/
def runOneShotLegacy (a : OneShot) (s : RunState) : OneShotOutcome :=
  if !s.accepted.u.isEmpty then .rejected else runOneShot a

/-- 读取旧状态会让同一次分析的结果依赖上一次分析；契约入口与状态无关。 -/
theorem legacy_oneShot_depends_on_state (a : OneShot) (s₁ s₂ : RunState)
    (h1 : s₁.accepted.u = [1]) (h2 : s₂.accepted.u = []) :
    runOneShotLegacy a s₁ = .rejected ∧ runOneShotLegacy a s₂ = runOneShot a := by
  simp [runOneShotLegacy, h1, h2]

/-! ## 预算耗尽不等于终止 -/

/-- 去掉有限重试前提：没有预算时控制流不做任何尝试，已接受状态不变。 -/
theorem no_budget_no_attempt (c : Control) (env : StepEnv) (maxOuter outer : Nat) (dtTry : Int)
    (s : RunState) :
    runStepAux c env maxOuter 0 outer dtTry s = (s, .budgetExhausted) := rfl

theorem normal_entry_delivers :
    (runAnalysis twoBlockControl convergingEnv 2 1 5 stagedTrialState).map Prod.snd =
      some .delivered := by decide

/-- 第一次增广暂存 9，只有读到它，第二次才满足容差。 -/
def stagedEnv : StepEnv :=
  { convergingEnv with
    initialContact := [contactEntry 2 0 false]
    report := fun _ cs _ _ =>
      { newton := .converged [1, 2] 3
        alm := if cs.any (fun c => c.lambdaTrialValid && c.lambdaTrial == 9)
          then .withinTolerance 10 else .exceedsTolerance 9
        contactCommitOk := true } }

theorem alm_retry_consumes_candidate :
    (runAnalysis { twoBlockControl with endtime := 1 } stagedEnv 2 2 2 boundState).map
      (fun (r, o) => (o, r.state.accepted.readSlot (.contact 0), noStaged r.state.accepted)) =
    some (.delivered, some 10, true) := by decide

def explicitEnv : ExplicitEnv :=
  { accel := fun _ _ => [1, 2], bound := true, frameOk := fun _ => true }

theorem explicit_entry_advances :
    (startExplicit twoBlockControl explicitEnv 2 stagedTrialState).map (fun r =>
      let (res, o) := runExplicitAux explicitEnv twoBlockControl 3 3 r
      (o, res.state.accepted.time, res.state.accepted.u, res.mirror == some res.state.accepted)) =
      some (.completed, 6, [27, 54], true) := by decide

theorem explicit_unbound_rejected :
    explicitStep { explicitEnv with bound := false } 1 boundState =
      (boundState, .commitFailed) := by decide

theorem explicit_extra_accel_rejected :
    explicitStep { explicitEnv with accel := fun _ _ => [1, 2, 3] } 1 boundState =
      (boundState, .commitFailed) := by decide

theorem excessive_tolerance_rejected :
    startRun { twoBlockControl with doneTol := 4 } convergingEnv boundState = none := by decide

theorem collection_failure_after_completion :
    (runAnalysis twoBlockControl { convergingEnv with collectionOk := fun _ _ => false }
      2 1 5 boundState).map (fun (r, o) => (r.state.accepted.time, o)) =
    some (4, .deliveryFailed) := by decide

/-- 第二次试算按上次实际步长 1 外推，不能用原候选步长 2。 -/
theorem extrapolation_uses_actual_step :
    initialGuess twoBlockControl (runStep twoBlockControl convergingEnv 2 1 boundState).1.accepted 1
      = [2, 4] := by decide

end NovaFEA.Theorems
