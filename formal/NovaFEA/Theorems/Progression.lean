/-
  完整分析流程的保证（04 阶段）：增量单调、拒绝不推进控制器历史、终止无候选、
  失败帧不入索引、不同分析不误用旧状态，以及有限重试前提下的终止。

  对应 C++：`system/nonlinearstatic_runner.cpp`、`system/explicit_runner.cpp`、
  `system/linearstatic_runner.cpp`、`system/modal_runner.cpp`、
  `system/state/StateManager.cpp` 与 `system/nonlinearstatic/NonlinearStaticOutput.cpp`。

  约定：
  - 环境（Newton / ALM / 写帧）由 `StepEnv` 给出，本文件不对它做任何假设，
    因此“Newton 必然收敛”不是任何定理的前提。
  - 终止结论都以显式前提给出：步长下限为正、容差非负、重试预算与增量预算足够。
-/
import NovaFEA.Semantics.Analysis
import NovaFEA.Semantics.Explicit
import NovaFEA.Semantics.OneShot
import NovaFEA.Theorems.Isolation
import NovaFEA.Theorems.Commit

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 单个增量的可观察保证 -/

/-- 开始试算不改变已接受状态。 -/
theorem beginTrial_preserves_accepted {S : Type} (s : SolverState S) :
    (beginTrial s).accepted = s.accepted := by
  unfold beginTrial
  cases s.trial <;> rfl


/-- 一次增量控制流对已接受起点的保证。
    - 接受：试算结束、时间与增量号一起推进、实际步长为正且不超过候选步长，
      控制器历史记录本增量起点位移与实际步长，下一候选步长受上限约束；
    - 终止失败：已接受状态整体不变，且不留活动试算；
    - 预算耗尽：已接受状态不变（试算可能保留，仅表示观察中断）。 -/
def StepPost (c : Control) (before : Fields) (dtTry : Int) (r : RunState × StepOutcome) : Prop :=
  match r.2 with
  | .accepted dt _ =>
      r.1.trial = none ∧
      r.1.accepted.time = before.time + dt ∧
      r.1.accepted.increment = before.increment + 1 ∧
      0 < dt ∧ dt ≤ dtTry ∧
      r.1.accepted.nonlinear.previousU = before.u ∧
      r.1.accepted.nonlinear.previousDt = dt ∧
      r.1.accepted.nonlinear.hasPreviousIncrement = true ∧
      r.1.accepted.nonlinear.nextDt ≤ max dtTry c.dtMax
  | .failed _ => r.1.accepted = before ∧ r.1.trial = none
  | .budgetExhausted => r.1.accepted = before

/-- 候选步长的后置条件对参数单调：放宽候选步长只放宽结论。 -/
theorem StepPost.mono {c : Control} {before : Fields} {dt1 dt2 : Int}
    {r : RunState × StepOutcome} (h : StepPost c before dt1 r) (hle : dt1 ≤ dt2) :
    StepPost c before dt2 r := by
  unfold StepPost at h ⊢
  cases ho : r.2 with
  | accepted dt iters =>
    simp only [ho] at h ⊢
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := h
    exact ⟨h1, h2, h3, h4, by omega, h6, h7, h8, by omega⟩
  | failed f =>
    simp only [ho] at h ⊢
    exact h
  | budgetExhausted =>
    simp only [ho] at h ⊢
    exact h

/-- 缩步后的候选步长不超过原候选步长（步长下限为正、容差非负）。 -/
theorem cutback_clip_le (c : Control) (htol : 0 ≤ c.doneTol) (hmin : 0 < c.dtMin)
    {t dtTry : Int} (hnot : ¬ dtTry < c.dtMin) :
    cutbackDt (c.clipStep t dtTry) ≤ dtTry := by
  have hpos : 0 < dtTry := by omega
  have h1 : 0 < c.clipStep t dtTry := clipStep_pos c htol hpos
  have h2 : c.clipStep t dtTry ≤ dtTry := clipStep_le c htol t dtTry
  have h3 : cutbackDt (c.clipStep t dtTry) < c.clipStep t dtTry := cutbackDt_lt h1
  omega

/-- 提交阶段的保证：接受时进度与控制器历史在同一候选上生效。 -/
theorem finishStep_post (c : Control) (r : Report) (before : Fields) (dtTry dtStep : Int)
    (iters : Nat) (s : RunState) (hacc : s.accepted = before)
    (hpos : 0 < dtStep) (hle : dtStep ≤ dtTry) :
    StepPost c before dtTry (finishStep c r dtTry dtStep iters s) := by
  unfold finishStep
  split
  · simp [StepPost, discardTrial, hacc]
  · dsimp only []
    cases h : acceptTrial sameSize
        (writeTrial (fun t => c.commitFields s.accepted t dtTry dtStep iters r.avgFlux) s) with
    | error e =>
      simp [StepPost, discardTrial, writeTrial_preserves_accepted, hacc]
    | ok s'' =>
      obtain ⟨t', ht', _, hs''⟩ := acceptTrial_ok_shape h
      have hshape : ∃ t₀, s.trial = some t₀ ∧
          t' = c.commitFields s.accepted t₀ dtTry dtStep iters r.avgFlux := by
        cases htr : s.trial with
        | none =>
          simp [writeTrial, htr] at ht'
        | some t₀ =>
          refine ⟨t₀, rfl, ?_⟩
          simp [writeTrial, htr] at ht'
          exact ht'.symm
      obtain ⟨t₀, _, rfl⟩ := hshape
      subst hs''
      refine ⟨?_, ?_, ?_, hpos, hle, ?_, ?_, ?_, ?_⟩
      · rfl
      · simp [Control.commitFields, promoteStaged, hacc]
      · simp [Control.commitFields, promoteStaged, hacc]
      · simp [Control.commitFields, Control.nextControl, promoteStaged,
          applyGrowth_previousU, hacc]
      · simp [Control.commitFields, Control.nextControl, promoteStaged,
          applyGrowth_previousDt]
      · simp [Control.commitFields, Control.nextControl, promoteStaged,
          applyGrowth_hasPrevious]
      · simp only [Control.commitFields, promoteStaged]
        rw [hacc]
        exact nextControl_nextDt_le c before.nonlinear dtTry dtStep iters before.u r.avgFlux

/-- 提交阶段不会耗尽重试预算：它只有接受与终止失败两种出口。 -/
theorem finishStep_never_exhausts (c : Control) (r : Report) (dtTry dtStep : Int) (iters : Nat)
    (s : RunState) : (finishStep c r dtTry dtStep iters s).2 ≠ .budgetExhausted := by
  unfold finishStep
  split
  · simp
  · dsimp only []
    cases acceptTrial sameSize
      (writeTrial (fun t => c.commitFields s.accepted t dtTry dtStep iters r.avgFlux) s) with
    | error _ => simp
    | ok _ => simp

/-- 单个增量控制流的保证：对任意环境、任意重试预算与外层计数成立。 -/
theorem step_post (c : Control) (env : StepEnv) (maxOuter fuel outer : Nat) (dtTry : Int)
    (s : RunState) (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol) :
    StepPost c s.accepted dtTry (runStepAux c env maxOuter fuel outer dtTry s) := by
  fun_induction runStepAux c env maxOuter fuel outer dtTry s
  case case1 => simp [StepPost]
  case case2 | case3 | case4 | case6 => simp [StepPost, discardTrial]
  case case9 | case11 =>
    simp +zetaDelta [StepPost, discardTrial, writeTrial_preserves_accepted]
  case case5 | case7 | case10 =>
    rename_i ih
    have ih' := StepPost.mono ih (cutback_clip_le c htol hmin (by assumption))
    simpa +zetaDelta only [writeTrial_preserves_accepted, beginTrial_preserves_accepted,
      discard_preserves_accepted] using ih'
  case case8 =>
    rename_i ih
    simpa +zetaDelta only [writeTrial_preserves_accepted, beginTrial_preserves_accepted,
      discard_preserves_accepted] using ih
  case case12 | case13 =>
    apply finishStep_post
    · simp +zetaDelta [writeTrial_preserves_accepted]
    · exact clipStep_pos c htol (by omega)
    · exact clipStep_le c htol _ _

/-- 终止失败保留完整的已接受状态，且不留活动试算。 -/
theorem step_failure_preserves_accepted (c : Control) (env : StepEnv) (maxOuter fuel : Nat)
    (outer : Nat) (dtTry : Int) (s s' : RunState) (f : StepFailure)
    (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol)
    (h : runStepAux c env maxOuter fuel outer dtTry s = (s', .failed f)) :
    s'.accepted = s.accepted ∧ s'.trial = none := by
  have post := step_post c env maxOuter fuel outer dtTry s hmin htol
  rw [h] at post
  exact post

/-- 被拒绝的试算不推进控制器历史：终止失败与预算耗尽都保持已接受状态整体不变。 -/
theorem rejection_keeps_controller_history (c : Control) (env : StepEnv) (maxOuter fuel : Nat)
    (outer : Nat) (dtTry : Int) (s s' : RunState) (o : StepOutcome)
    (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol)
    (h : runStepAux c env maxOuter fuel outer dtTry s = (s', o))
    (ho : ∀ dt iters, o ≠ .accepted dt iters) :
    s'.accepted.nonlinear = s.accepted.nonlinear := by
  have post := step_post c env maxOuter fuel outer dtTry s hmin htol
  rw [h] at post
  cases o with
  | accepted dt iters => exact False.elim (ho dt iters rfl)
  | failed f =>
    have := post.1
    rw [this]
  | budgetExhausted =>
    have := post
    rw [this]

/-- 接受一次增量后时间严格前进、增量号加一。 -/
theorem step_accepted_advances (c : Control) (env : StepEnv) (maxOuter fuel : Nat)
    (outer : Nat) (dtTry : Int) (s s' : RunState) (dt : Int) (iters : Nat)
    (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol)
    (h : runStepAux c env maxOuter fuel outer dtTry s = (s', .accepted dt iters)) :
    s'.trial = none ∧ s'.accepted.time = s.accepted.time + dt ∧
      s'.accepted.increment = s.accepted.increment + 1 ∧ 0 < dt ∧ dt ≤ dtTry := by
  have post := step_post c env maxOuter fuel outer dtTry s hmin htol
  rw [h] at post
  exact ⟨post.1, post.2.1, post.2.2.1, post.2.2.2.1, post.2.2.2.2.1⟩

/-! ## 重试预算：缩步与外层增广都严格消耗预算 -/

theorem retryMeasure_pos (c : Control) (maxOuter : Nat) (dtTry : Int) (outer : Nat) :
    0 < retryMeasure c maxOuter dtTry outer := by
  unfold retryMeasure
  have h : 1 ≤ ((dtTry - c.dtMin + 1).toNat + 1) * (maxOuter + 1) :=
    Nat.mul_pos (Nat.succ_pos _) (Nat.succ_pos _)
  omega

theorem retryMeasure_mono (c : Control) (maxOuter : Nat) {d1 d2 : Int} (h : d1 ≤ d2)
    (outer : Nat) : retryMeasure c maxOuter d1 outer ≤ retryMeasure c maxOuter d2 outer := by
  unfold retryMeasure
  have h1 : (d1 - c.dtMin + 1).toNat ≤ (d2 - c.dtMin + 1).toNat := by omega
  have h2 : ((d1 - c.dtMin + 1).toNat + 1) * (maxOuter + 1) ≤
      ((d2 - c.dtMin + 1).toNat + 1) * (maxOuter + 1) :=
    Nat.mul_le_mul_right (maxOuter + 1) (by omega)
  omega

/-- 缩步严格减小重试度量：候选步长下降，第一项严格减小。 -/
theorem retryMeasure_cutback (c : Control) (maxOuter : Nat) {dtTry dtStep : Int} (outer : Nat)
    (hnot : ¬ dtTry < c.dtMin) (hpos : 0 < dtStep) (hle : dtStep ≤ dtTry) :
    retryMeasure c maxOuter (cutbackDt dtStep) 0 < retryMeasure c maxOuter dtTry outer := by
  have hcut : cutbackDt dtStep < dtTry := by
    have := cutbackDt_lt hpos
    omega
  have hA : (cutbackDt dtStep - c.dtMin + 1).toNat < (dtTry - c.dtMin + 1).toNat := by omega
  have hA1 : (cutbackDt dtStep - c.dtMin + 1).toNat + 1 ≤ (dtTry - c.dtMin + 1).toNat := by omega
  have hmul : ((cutbackDt dtStep - c.dtMin + 1).toNat + 1) * (maxOuter + 1) ≤
      (dtTry - c.dtMin + 1).toNat * (maxOuter + 1) :=
    Nat.mul_le_mul_right (maxOuter + 1) hA1
  have hadd : (dtTry - c.dtMin + 1).toNat * (maxOuter + 1) + (maxOuter + 1) =
      ((dtTry - c.dtMin + 1).toNat + 1) * (maxOuter + 1) := by
    rw [Nat.add_mul, Nat.one_mul]
  unfold retryMeasure
  omega

/-- ALM 外层重解严格减小重试度量：外层次数增加，第二项严格减小。 -/
theorem retryMeasure_alm (c : Control) (maxOuter : Nat) (dtTry : Int) {outer : Nat}
    (h : outer + 1 < maxOuter) :
    retryMeasure c maxOuter dtTry (outer + 1) < retryMeasure c maxOuter dtTry outer := by
  unfold retryMeasure
  have hsub : maxOuter - (outer + 1) < maxOuter - outer := by omega
  exact Nat.add_lt_add_left hsub _

/-- 步长下限为正时，重试预算有可计算的充分界：预算不小于度量时，控制流不会耗尽预算。 -/
theorem step_terminates (c : Control) (env : StepEnv) (maxOuter : Nat)
    (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol) :
    ∀ (fuel outer : Nat) (dtTry : Int) (s : RunState),
      retryMeasure c maxOuter dtTry outer ≤ fuel →
      (runStepAux c env maxOuter fuel outer dtTry s).2 ≠ .budgetExhausted := by
  intro fuel outer dtTry s
  fun_induction runStepAux c env maxOuter fuel outer dtTry s
  case case1 =>
    rename_i outer' dtTry' s'
    intro hfuel
    have hpos := retryMeasure_pos c maxOuter dtTry' outer'
    omega
  case case2 | case3 | case4 | case6 | case9 | case11 =>
    intro _
    simp
  case case5 | case7 =>
    rename_i fuel' outer' dtTry' s' hnot dtStep' guess' r' hn hdirect ih
    intro hfuel
    apply ih
    have hpos : 0 < dtTry' := by omega
    have hstep_pos : 0 < dtStep' := clipStep_pos c htol hpos
    have hstep_le : dtStep' ≤ dtTry' := clipStep_le c htol s'.accepted.time dtTry'
    have hdec := retryMeasure_cutback c maxOuter outer' hnot hstep_pos hstep_le
    omega
  case case8 =>
    rename_i fuel' outer' dtTry' s' hnot dtStep' guess' r' u' iters' hnewton s1' l' halm s2' houter ih
    intro hfuel
    apply ih
    have hdec := retryMeasure_alm c maxOuter dtTry' houter
    omega
  case case10 =>
    rename_i fuel' outer' dtTry' s' hnot dtStep' guess' r' u' iters' hnewton s1' l' halm s2' houter hdirect ih
    intro hfuel
    apply ih
    have hpos : 0 < dtTry' := by omega
    have hstep_pos : 0 < dtStep' := clipStep_pos c htol hpos
    have hstep_le : dtStep' ≤ dtTry' := clipStep_le c htol s'.accepted.time dtTry'
    have hdec := retryMeasure_cutback c maxOuter outer' hnot hstep_pos hstep_le
    omega
  case case12 | case13 =>
    intro _
    simp [finishStep_never_exhausts]

/-! ## 增量入口 -/

/-- 增量入口的保证：候选步长取自控制器历史，其余同 `step_post`。 -/
theorem runStep_post (c : Control) (env : StepEnv) (maxOuter fuel : Nat) (s : RunState)
    (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol) :
    StepPost c s.accepted (c.candidateDt s.accepted) (runStep c env maxOuter fuel s) := by
  unfold runStep
  have h := step_post c env maxOuter fuel 0 (c.candidateDt s.accepted)
    (beginTrial (discardTrial s)) hmin htol
  simpa only [beginTrial_preserves_accepted, discard_preserves_accepted] using h

/-! ## 完整分析流程 -/

/-- 收尾阶段写帧失败时索引不变，失败帧就是“下一帧”。 -/
theorem deliver_frameFailed_frame (c : Control) (env : StepEnv) (f : Fields) (l l' : Ledger)
    (fr : Frame) (h : deliver c env f l = (l', .frameFailed fr)) :
    l' = l ∧ fr = { time := f.time, index := l.nextIndex } := by
  unfold deliver at h
  cases hneed : needsFinalFrame l f.time with
  | true =>
    cases hok : env.frameOk f with
    | false =>
      simp only [hneed, hok, Bool.false_eq_true, ↓reduceIte] at h
      simp only [Prod.mk.injEq] at h
      obtain ⟨rfl, hfr⟩ := h
      injection hfr with hfr'
      exact ⟨rfl, hfr'.symm⟩
    | true =>
      cases hcol : env.collectionOk f (l.appendFrame c f.time).frames with
      | true => simp only [hneed, hok, hcol, ↓reduceIte] at h; simp at h
      | false => simp only [hneed, hok, hcol, Bool.false_eq_true, ↓reduceIte] at h; simp at h
  | false =>
    cases hcol : env.collectionOk f l.frames with
    | true => simp only [hneed, hcol, Bool.false_eq_true, ↓reduceIte] at h; simp at h
    | false => simp only [hneed, hcol, Bool.false_eq_true, ↓reduceIte] at h; simp at h

/-- 索引里没有“下一个帧号”的帧：写失败的帧不会出现在结果索引里。 -/
theorem frame_not_in_ledger (l : Ledger) (hwf : l.wf) (t : Int) :
    ({ time := t, index := l.nextIndex } : Frame) ∉ l.frames := by
  intro hmem
  have hlt := hwf _ hmem
  simp at hlt

/-- 分析完成并交付结果时，已接受时间已达到终点容差要求。 -/
theorem delivered_requires_finished (c : Control) (env : StepEnv) (maxOuter stepFuel : Nat) :
    ∀ (incFuel : Nat) (run res : Run),
      runAnalysisAux c env maxOuter stepFuel incFuel run = (res, .delivered) →
      c.finished res.state.accepted = true := by
  intro incFuel
  induction incFuel with
  | zero =>
    intro run res h
    simp [runAnalysisAux] at h
  | succ incFuel ih =>
    intro run res h
    unfold runAnalysisAux at h
    split at h
    · next hfin =>
      rcases hdel : deliver c env run.state.accepted run.ledger with ⟨l, dr⟩
      rw [hdel] at h
      cases dr with
      | ok => dsimp only [] at h; cases h; exact hfin
      | frameFailed fr => dsimp only [] at h; simp at h
      | collectionFailed => dsimp only [] at h; simp at h
    · next hnot =>
      rcases hstep : runStep c env maxOuter stepFuel run.state with ⟨s', so⟩
      rw [hstep] at h
      cases so with
      | failed f => dsimp only [] at h; simp at h
      | budgetExhausted => dsimp only [] at h; simp at h
      | accepted dt iters =>
        dsimp only [] at h
        split at h
        · next hdue =>
          split at h
          · next hok => exact ih _ _ h
          · simp at h
        · exact ih _ _ h

/-- 终止时不存在活动试算（预算耗尽只表示观察中断）。 -/
theorem analysis_terminal_no_trial (c : Control) (env : StepEnv) (maxOuter stepFuel : Nat)
    (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol) :
    ∀ (incFuel : Nat) (run res : Run) (o : AnalysisOutcome),
      run.state.trial = none →
      runAnalysisAux c env maxOuter stepFuel incFuel run = (res, o) →
      o ≠ .budgetExhausted →
      res.state.trial = none := by
  intro incFuel
  induction incFuel with
  | zero =>
    intro run res o htrial h hne
    simp [runAnalysisAux] at h
    exact False.elim (hne (by simp [h]))
  | succ incFuel ih =>
    intro run res o htrial h hne
    unfold runAnalysisAux at h
    split at h
    · next hfin =>
      rcases hdel : deliver c env run.state.accepted run.ledger with ⟨l, dr⟩
      rw [hdel] at h
      cases dr with
      | ok => dsimp only [] at h; cases h; exact htrial
      | frameFailed fr => dsimp only [] at h; cases h; exact htrial
      | collectionFailed => dsimp only [] at h; cases h; exact htrial
    · next hnot =>
      rcases hstep : runStep c env maxOuter stepFuel run.state with ⟨s', so⟩
      rw [hstep] at h
      have post := runStep_post c env maxOuter stepFuel run.state hmin htol
      rw [hstep] at post
      cases so with
      | failed f => dsimp only [] at h; cases h; exact post.2
      | budgetExhausted => dsimp only [] at h; cases h; exact False.elim (hne rfl)
      | accepted dt iters =>
        dsimp only [] at h
        split at h
        · next hdue =>
          split at h
          · next hok => exact ih _ _ _ post.1 h hne
          · next hfail => cases h; exact post.1
        · exact ih _ _ _ post.1 h hne

/-- 已接受时间与增量号在整个分析过程中单调不减；被拒绝的试算不推进它们。 -/
theorem analysis_time_monotone (c : Control) (env : StepEnv) (maxOuter stepFuel : Nat)
    (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol) :
    ∀ (incFuel : Nat) (run res : Run) (o : AnalysisOutcome),
      runAnalysisAux c env maxOuter stepFuel incFuel run = (res, o) →
      run.state.accepted.time ≤ res.state.accepted.time ∧
      run.state.accepted.increment ≤ res.state.accepted.increment := by
  intro incFuel
  induction incFuel with
  | zero =>
    intro run res o h
    simp [runAnalysisAux] at h
    obtain ⟨rfl, _⟩ := h
    omega
  | succ incFuel ih =>
    intro run res o h
    unfold runAnalysisAux at h
    split at h
    · next hfin =>
      rcases hdel : deliver c env run.state.accepted run.ledger with ⟨l, dr⟩
      rw [hdel] at h
      cases dr with
      | ok => dsimp only [] at h; cases h; dsimp only []; omega
      | frameFailed fr => dsimp only [] at h; cases h; dsimp only []; omega
      | collectionFailed => dsimp only [] at h; cases h; dsimp only []; omega
    · next hnot =>
      rcases hstep : runStep c env maxOuter stepFuel run.state with ⟨s', so⟩
      rw [hstep] at h
      have post := runStep_post c env maxOuter stepFuel run.state hmin htol
      rw [hstep] at post
      cases so with
      | failed f =>
        dsimp only [] at h
        cases h
        dsimp only []
        have hacc : s'.accepted = run.state.accepted := post.1
        rw [hacc]
        omega
      | budgetExhausted =>
        dsimp only [] at h
        cases h
        dsimp only []
        have hacc : s'.accepted = run.state.accepted := post
        rw [hacc]
        omega
      | accepted dt iters =>
        dsimp only [] at h
        have htime : s'.accepted.time = run.state.accepted.time + dt := post.2.1
        have hincr : s'.accepted.increment = run.state.accepted.increment + 1 := post.2.2.1
        have hpos : 0 < dt := post.2.2.2.1
        split at h
        · next hdue =>
          split at h
          · next hok =>
            obtain ⟨h1, h2⟩ := ih _ _ _ h
            dsimp only [] at h1 h2 ⊢
            omega
          · next hfail => cases h; dsimp only []; omega
        · obtain ⟨h1, h2⟩ := ih _ _ _ h
          dsimp only [] at h1 h2 ⊢
          omega

/-- 失败帧不进入结果索引：写帧失败时返回的索引就是失败前的索引。 -/
theorem analysis_frameFailed_not_indexed (c : Control) (env : StepEnv) (maxOuter stepFuel : Nat) :
    ∀ (incFuel : Nat) (run res : Run) (fr : Frame),
      run.ledger.wf →
      runAnalysisAux c env maxOuter stepFuel incFuel run = (res, .frameFailed fr) →
      fr ∉ res.ledger.frames := by
  intro incFuel
  induction incFuel with
  | zero =>
    intro run res fr hwf h
    simp [runAnalysisAux] at h
  | succ incFuel ih =>
    intro run res fr hwf h
    unfold runAnalysisAux at h
    split at h
    · next hfin =>
      rcases hdel : deliver c env run.state.accepted run.ledger with ⟨l, dr⟩
      rw [hdel] at h
      cases dr with
      | ok => dsimp only [] at h; simp at h
      | collectionFailed => dsimp only [] at h; simp at h
      | frameFailed fr' =>
        dsimp only [] at h
        obtain ⟨hl, hfr⟩ :=
          deliver_frameFailed_frame c env run.state.accepted run.ledger l fr' hdel
        simp only [Prod.mk.injEq] at h
        obtain ⟨hres, hfr2⟩ := h
        injection hfr2 with hfr3
        subst hres
        subst hl
        cases hfr3
        dsimp only []
        rw [hfr]
        exact frame_not_in_ledger run.ledger hwf run.state.accepted.time
    · next hnot =>
      rcases hstep : runStep c env maxOuter stepFuel run.state with ⟨s', so⟩
      rw [hstep] at h
      cases so with
      | failed f => dsimp only [] at h; simp at h
      | budgetExhausted => dsimp only [] at h; simp at h
      | accepted dt iters =>
        dsimp only [] at h
        split at h
        · next hdue =>
          split at h
          · next hok => exact ih _ _ fr (Ledger.wf_appendFrame c run.ledger _ hwf) h
          · next hfail =>
            simp only [Prod.mk.injEq] at h
            obtain ⟨hres, hfr⟩ := h
            injection hfr with hfr3
            subst hres
            subst hfr3
            exact frame_not_in_ledger run.ledger hwf s'.accepted.time
        · exact ih { state := s', ledger := run.ledger } _ fr hwf h

/-- 在步长下限为正、容差非负、候选步长有界、重试预算与增量预算足够时，
    完整分析流程必定终止：要么交付结果，要么明确失败，不会耗尽预算。 -/
theorem analysis_terminates (c : Control) (env : StepEnv) (maxOuter stepFuel : Nat)
    (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol) (bound : Int) (hmax : c.dtMax ≤ bound)
    (hstep : retryMeasure c maxOuter bound 0 ≤ stepFuel) :
    ∀ (incFuel : Nat) (run : Run),
      run.state.accepted.nonlinear.nextDt ≤ bound →
      (c.endtime - c.doneTol - run.state.accepted.time).toNat + 1 ≤ incFuel →
      (runAnalysisAux c env maxOuter stepFuel incFuel run).2 ≠ .budgetExhausted := by
  intro incFuel
  induction incFuel with
  | zero =>
    intro run hinit hinc
    omega
  | succ incFuel ih =>
    intro run hinit hinc
    unfold runAnalysisAux
    split
    · rcases hdel : deliver c env run.state.accepted run.ledger with ⟨l, dr⟩
      cases dr with
      | ok => simp
      | frameFailed fr => simp
      | collectionFailed => simp
    · next hnot =>
      have hcd : c.candidateDt run.state.accepted ≤ bound := by
        unfold Control.candidateDt
        omega
      have hstep_ok : (runStep c env maxOuter stepFuel run.state).2 ≠ .budgetExhausted := by
        unfold runStep
        apply step_terminates c env maxOuter hmin htol
        have hm := retryMeasure_mono c maxOuter hcd 0
        omega
      rcases hstepEq : runStep c env maxOuter stepFuel run.state with ⟨s', so⟩
      have post := runStep_post c env maxOuter stepFuel run.state hmin htol
      rw [hstepEq] at post
      cases so with
      | budgetExhausted => exact False.elim (hstep_ok (by simp [hstepEq]))
      | failed f => simp
      | accepted dt iters =>
        dsimp only []
        obtain ⟨_, htime, hincr, hpos, hle, _, _, _, hnext⟩ := post
        dsimp only [] at htime hincr hpos hle hnext
        have hinit' : s'.accepted.nonlinear.nextDt ≤ bound := by omega
        have hfin : run.state.accepted.time < c.endtime - c.doneTol := by
          unfold Control.finished at hnot
          simp at hnot
          omega
        have hinc' : (c.endtime - c.doneTol - s'.accepted.time).toNat + 1 ≤ incFuel := by omega
        split
        · next hdue =>
          split
          · next hok => exact ih _ hinit' hinc'
          · simp
        · exact ih _ hinit' hinc'

/-! ## 分析入口：不同分析不误用旧状态 -/

/-- 分析入口从空状态开始：清空已接受状态与试算、递增世代，并写入准备阶段绑定的
    初始控制器历史。 -/
theorem startState_fresh (c : Control) (s : RunState) :
    (startState c s).trial = none ∧
      (startState c s).epoch = s.epoch + 1 ∧
      (startState c s).accepted.time = 0 ∧
      (startState c s).accepted.increment = 0 ∧
      (startState c s).accepted.u = [] ∧
      (startState c s).accepted.v = [] ∧
      (startState c s).accepted.a = [] ∧
      (startState c s).accepted.elements = [] ∧
      (startState c s).accepted.contact = [] ∧
      (startState c s).accepted.mortar = [] ∧
      (startState c s).accepted.nonlinear.nextDt = c.initialDt ∧
      (startState c s).accepted.nonlinear.hasPreviousIncrement = false := by
  simp [startState, seed, reset]

/-- 分析入口成功启动时：状态从空开始、世代递增，结果索引只含初始帧。 -/
theorem startRun_fresh (c : Control) (env : StepEnv) (s : RunState) (run : Run)
    (h : startRun c env s = some run) :
    run.state.trial = none ∧ run.state.epoch = s.epoch + 1 ∧
      run.state.accepted.time = 0 ∧ run.state.accepted.increment = 0 ∧
      run.state.accepted.nonlinear.nextDt = c.initialDt ∧
      run.ledger = Ledger.initial c := by
  unfold startRun at h
  dsimp only [] at h
  split at h
  · next hok =>
    simp only [Option.some.injEq] at h
    subst h
    simp [startState, seed, reset]
  · simp at h

/-- 入口不能因容差过大立即成功，也不允许上次试算的暂存乘子。 -/
theorem startRun_unfinished (c : Control) (env : StepEnv) (s : RunState) (run : Run)
    (h : startRun c env s = some run) :
    0 < c.dtMin ∧ 0 ≤ c.doneTol ∧ c.finished run.state.accepted = false ∧
    noStaged run.state.accepted = true ∧ run.state.accepted.u = env.initialU := by
  unfold startRun at h
  dsimp only at h
  split at h
  · next hv =>
    cases h
    refine ⟨hv.1, hv.2.1, ?_, hv.2.2.2.1, rfl⟩
    simp [Control.finished, startState, reset, seed]
    exact decide_eq_false (by omega)
  · cases h

theorem runStep_within_end (c : Control) (env : StepEnv) (outer fuel : Nat)
    (s res : RunState) (dt : Int) (iters : Nat)
    (hmin : 0 < c.dtMin) (htol : 0 ≤ c.doneTol)
    (h : runStep c env outer fuel s = (res, .accepted dt iters)) :
    s.accepted.time < res.accepted.time ∧ res.accepted.time ≤ c.endtime := by
  have hp := runStep_post c env outer fuel s hmin htol
  rw [h] at hp
  simp only [StepPost, Control.candidateDt] at hp
  omega

/-! ## 显式动力学 -/

theorem explicitStep_committed (env : ExplicitEnv) (dt : Int) (s s' : RunState)
    (h : explicitStep env dt s = (s', .committed)) :
    s'.trial = none ∧ s'.accepted.time = s.accepted.time + dt ∧
    s'.accepted.increment = s.accepted.increment + 1 ∧ env.bound = true ∧ 0 < dt ∧
    s'.accepted = { (integrateFields (env.accel s.accepted dt) dt s.accepted) with
      time := s.accepted.time + dt, increment := s.accepted.increment + 1 } := by
  unfold explicitStep at h
  dsimp only at h
  split at h
  · next hvalid =>
    split at h
    · cases h
    · next hacc =>
      obtain ⟨t, ht, _, hs⟩ := acceptTrial_ok_shape hacc
      simp [writeTrial, beginTrial, discardTrial] at ht
      subst t
      cases h
      subst_vars
      exact ⟨rfl, rfl, rfl, hvalid.1, hvalid.2.1, rfl⟩
  · cases h

theorem explicitStep_commitFailed (env : ExplicitEnv) (dt : Int) (s s' : RunState)
    (h : explicitStep env dt s = (s', .commitFailed)) :
    s' = discardTrial s := by
  unfold explicitStep at h
  dsimp only at h
  split at h
  · split at h <;> cases h
    rfl
  · cases h; rfl

/-- 镜像只在提交成功后写入，且等于已接受状态。 -/
theorem explicit_mirror_after_commit (env : ExplicitEnv) (dt : Int) (run run' : ExplicitRun)
    (h : explicitStepRun env dt run = (run', .committed)) :
    run'.mirror = some run'.state.accepted := by
  unfold explicitStepRun at h
  rcases hs : explicitStep env dt run.state with ⟨s', o⟩
  rw [hs] at h
  cases o with
  | committed => cases h; rfl
  | completed => simp at h
  | commitFailed => simp at h
  | frameFailed fr => simp at h
  | budgetExhausted => simp at h

/-- 显式一步只有提交成功与提交失败两种出口。 -/
theorem explicitStep_outcome (env : ExplicitEnv) (dt : Int) (s s' : RunState)
    (o : ExplicitOutcome) (h : explicitStep env dt s = (s', o)) :
    o = .committed ∨ o = .commitFailed := by
  unfold explicitStep at h
  dsimp only at h
  split at h
  · split at h <;> cases h <;> simp
  · cases h; simp

/-- 显式一步（含镜像维护）同样只有提交成功与提交失败两种出口。 -/
theorem explicitStepRun_outcome (env : ExplicitEnv) (dt : Int) (run run' : ExplicitRun)
    (o : ExplicitOutcome) (h : explicitStepRun env dt run = (run', o)) :
    o = .committed ∨ o = .commitFailed := by
  unfold explicitStepRun at h
  rcases hs : explicitStep env dt run.state with ⟨s', o'⟩
  rw [hs] at h
  rcases explicitStep_outcome env dt run.state s' o' hs with h1 | h2
  · subst h1
    dsimp only [] at h
    simp only [Prod.mk.injEq] at h
    obtain ⟨_, rfl⟩ := h
    exact Or.inl rfl
  · subst h2
    dsimp only [] at h
    simp only [Prod.mk.injEq] at h
    obtain ⟨_, rfl⟩ := h
    exact Or.inr rfl

/-- 显式一步提交后的时间来自已接受状态加本步步长。 -/
theorem explicitStepRun_committed_time (env : ExplicitEnv) (dt : Int) (run run' : ExplicitRun)
    (h : explicitStepRun env dt run = (run', .committed)) :
    run'.state.accepted.time = run.state.accepted.time + dt := by
  unfold explicitStepRun at h
  rcases hs : explicitStep env dt run.state with ⟨s', o⟩
  rw [hs] at h
  cases o with
  | committed =>
    simp only [Prod.mk.injEq] at h
    obtain ⟨h1, _⟩ := h
    subst h1
    exact (explicitStep_committed env dt run.state s' hs).2.1
  | completed => simp at h
  | commitFailed => simp at h
  | frameFailed fr => simp at h
  | budgetExhausted => simp at h

/-- 步长为正时，显式时间循环在可计算的步数内终止。 -/
theorem explicit_terminates (env : ExplicitEnv) (c : Control) (dt : Int) (hpos : 0 < dt) :
    ∀ (fuel : Nat) (run : ExplicitRun),
      (c.endtime - run.state.accepted.time).toNat + 1 ≤ fuel →
      (runExplicitAux env c dt fuel run).2 ≠ .budgetExhausted := by
  intro fuel
  induction fuel with
  | zero =>
    intro run hfuel
    omega
  | succ fuel ih =>
    intro run hfuel
    unfold runExplicitAux
    split
    · next hlt =>
      simp at hlt
      have hfin : run.state.accepted.time < c.endtime := by omega
      rcases hstep : explicitStepRun env dt run with ⟨run', o⟩
      cases o with
      | committed =>
        dsimp only []
        have htime := explicitStepRun_committed_time env dt run run' hstep
        split
        · next hgrid =>
          split
          · next hok =>
            apply ih
            have hfuel' : (c.endtime - run'.state.accepted.time).toNat + 1 ≤ fuel := by omega
            exact hfuel'
          · simp
        · apply ih
          have hfuel' : (c.endtime - run'.state.accepted.time).toNat + 1 ≤ fuel := by omega
          exact hfuel'
      | commitFailed => simp
      | completed =>
        rcases explicitStepRun_outcome env dt run run' .completed hstep with h1 | h2
        · cases h1
        · cases h2
      | frameFailed fr =>
        rcases explicitStepRun_outcome env dt run run' (.frameFailed fr) hstep with h1 | h2
        · cases h1
        · cases h2
      | budgetExhausted =>
        rcases explicitStepRun_outcome env dt run run' .budgetExhausted hstep with h1 | h2
        · cases h1
        · cases h2
    · simp

theorem startExplicit_fresh (c : Control) (env : ExplicitEnv) (n : Nat)
    (old : RunState) (run : ExplicitRun) (h : startExplicit c env n old = some run) :
    run.state.epoch = old.epoch + 1 ∧ run.state.trial = none ∧
    run.state.accepted.time = 0 ∧ run.state.accepted.increment = 0 ∧
    run.state.accepted.u = List.replicate n 0 ∧ run.mirror = some run.state.accepted ∧
    run.ledger = Ledger.initial c := by
  unfold startExplicit at h
  dsimp only at h
  split at h
  · cases h; simp [startState, seed, reset]
  · cases h

theorem explicit_terminal (env : ExplicitEnv) (c : Control) (dt : Int) (fuel : Nat)
    (run res : ExplicitRun) (o : ExplicitOutcome)
    (ht : run.state.trial = none) (hw : run.ledger.wf)
    (h : runExplicitAux env c dt fuel run = (res, o)) :
    res.state.trial = none ∧
    (o = .completed → c.endtime ≤ res.state.accepted.time) ∧
    (∀ fr, o = .frameFailed fr → fr ∉ res.ledger.frames) := by
  induction fuel generalizing run with
  | zero =>
    simp [runExplicitAux] at h
    obtain ⟨rfl, rfl⟩ := h
    simp [ht]
  | succ fuel ih =>
    rw [runExplicitAux] at h
    split at h
    · rcases hs : explicitStep env dt run.state with ⟨s, status⟩
      unfold explicitStepRun at h
      rw [hs] at h
      rcases explicitStep_outcome env dt run.state s status hs with rfl | rfl
      · have hn := (explicitStep_committed env dt run.state s hs).1
        dsimp only at h
        split at h
        · split at h
          · exact ih _ hn (Ledger.wf_appendFrame c run.ledger _ hw) h
          · cases h
            simp [hn, frame_not_in_ledger run.ledger hw]
        · exact ih ⟨s, some s.accepted, run.ledger⟩ hn hw h
      · have hn := explicitStep_commitFailed env dt run.state s hs
        cases h
        simp [hn, discardTrial]
    · next hdone =>
      simp at hdone
      cases h
      simp [ht, hdone]

theorem explicit_delivery_iff (run : ExplicitRun) (o : ExplicitOutcome)
    (ok : Fields → List Frame → Bool) :
    explicitDelivered (run, o) ok = true ↔
    o = .completed ∧ ok run.state.accepted run.ledger.frames = true := by
  simp [explicitDelivered]

/-! ## 一步完成型分析 -/

/-- 线性静力的完成条件：存在自由度、装配与求解成功、结果导出成功。 -/
theorem runOneShot_completed_iff_linear (a : OneShot) (hk : a.kind = .linearStatic) :
    runOneShot a = .completed ↔
      a.hasDofs = true ∧ a.assembleOk = true ∧ a.solveOk = true ∧ a.exportOk = true := by
  unfold runOneShot
  rw [hk]
  cases a.hasDofs <;> cases a.assembleOk <;> cases a.solveOk <;> cases a.exportOk <;> simp

/-- 模态的完成条件：存在自由度、总质量为正、请求模态数非零、装配与求解成功、
    结果导出成功。子空间迭代必须收敛。 -/
theorem runOneShot_completed_iff_modal (a : OneShot) (hk : a.kind = .modal) :
    runOneShot a = .completed ↔
      a.hasDofs = true ∧ a.positiveMass = true ∧ a.modes ≠ 0 ∧ a.eigenConverged = true ∧
        a.assembleOk = true ∧ a.solveOk = true ∧ a.exportOk = true := by
  unfold runOneShot
  rw [hk]
  by_cases hm : a.modes = 0
  · cases a.hasDofs <;> cases a.positiveMass <;> cases a.assembleOk <;> cases a.solveOk <;>
      cases a.eigenConverged <;> cases a.exportOk <;> simp [hm]
  · cases a.hasDofs <;> cases a.positiveMass <;> cases a.assembleOk <;> cases a.solveOk <;>
      cases a.eigenConverged <;> cases a.exportOk <;> simp [hm]

end NovaFEA.Theorems
