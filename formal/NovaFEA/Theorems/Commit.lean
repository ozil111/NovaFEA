/-
  提交边界：原子提交、失败不部分写入、输出失败不回滚已提交状态。

  对应 `StateManager::accept_trial()` 与 `docs/state.md` 的提交原子性一节。
-/
import NovaFEA.Semantics.Increment

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 提交结果的形状 -/

/-- 提交成功时必定存在活动试算、尺寸检查通过，且新状态就是“候选整体提升、试算结束”。 -/
theorem acceptTrial_ok_shape {S : Type} {sameSize : S → S → Bool}
    {s s' : SolverState S} (h : acceptTrial sameSize s = .ok s') :
    ∃ t, s.trial = some t ∧ sameSize s.accepted t = true ∧
      s' = { s with accepted := t, trial := none } := by
  cases ht : s.trial with
  | none =>
    have h' : acceptTrial sameSize s = .error .noActiveTrial := by simp [acceptTrial, ht]
    rw [h'] at h
    cases h
  | some t =>
    cases hb : sameSize s.accepted t
    · have h' : acceptTrial sameSize s = .error .sizeMismatch := by
        simp [acceptTrial, ht, hb]
      rw [h'] at h
      cases h
    · refine ⟨t, rfl, hb, ?_⟩
      have h' : acceptTrial sameSize s = .ok { s with accepted := t, trial := none } := by
        simp [acceptTrial, ht, hb]
      rw [h'] at h
      cases h
      rfl

/-- 提交成功后不存在活动试算。 -/
theorem acceptTrial_ok_no_trial {S : Type} {sameSize : S → S → Bool}
    {s s' : SolverState S} (h : acceptTrial sameSize s = .ok s') : s'.trial = none := by
  obtain ⟨_, _, _, hs'⟩ := acceptTrial_ok_shape h
  subst hs'
  rfl

/-! ## 原子提交 -/

/-- 提交成功时：已接受状态整体等于候选，试算结束，epoch 不变。
    位移、时间、增量与全部历史在同一逻辑边界生效。 -/
theorem commit_atomic {s s' : RunState} {t : Fields}
    (ht : s.trial = some t) (h : acceptTrial sameSize s = .ok s') :
    s'.accepted = t ∧ s'.trial = none ∧ s'.epoch = s.epoch := by
  obtain ⟨t', ht', _, hs'⟩ := acceptTrial_ok_shape h
  rw [ht] at ht'
  injection ht' with ht''
  rw [← ht''] at hs'
  subst hs'
  exact ⟨rfl, rfl, rfl⟩

/-- 逐字段推论：时间、增量、位移、单元历史、接触历史、mortar 历史与增量控制器历史
    一起生效，不存在只生效一部分的提交。 -/
theorem commit_atomic_fields {s s' : RunState} {t : Fields}
    (ht : s.trial = some t) (h : acceptTrial sameSize s = .ok s') :
    s'.accepted.time = t.time ∧ s'.accepted.increment = t.increment ∧
      s'.accepted.u = t.u ∧ s'.accepted.v = t.v ∧ s'.accepted.a = t.a ∧
      s'.accepted.elements = t.elements ∧ s'.accepted.contact = t.contact ∧
      s'.accepted.mortar = t.mortar ∧ s'.accepted.nonlinear = t.nonlinear := by
  have hc := (commit_atomic ht h).1
  simp [hc]

/-! ## 失败不部分写入 -/

/-- 没有活动试算时提交失败，且失败原因恰为 `noActiveTrial`。 -/
theorem accept_without_trial_fails (s : RunState) (h : s.trial = none) :
    acceptTrial sameSize s = .error .noActiveTrial := by
  simp [acceptTrial, h]

/-- 提交失败时不产生新状态：调用方持有的仍是失败前的状态。
    尺寸不符时试算仍处于活动状态，调用方必须自行丢弃
    （`nonlinearstatic_runner.cpp` 在 `accept_trial()` 失败后调用 `discard_trial()`）。 -/
theorem accept_failure_keeps_state (s : RunState) (e : CommitError)
    (h : acceptTrial sameSize s = .error e) :
    (e = .noActiveTrial ∧ s.trial = none) ∨
      (e = .sizeMismatch ∧ s.trial.isSome = true) := by
  cases ht : s.trial with
  | none =>
    left
    have h' : acceptTrial sameSize s = .error .noActiveTrial := by simp [acceptTrial, ht]
    rw [h'] at h
    injection h with he
    exact ⟨he.symm, rfl⟩
  | some t =>
    right
    cases hb : sameSize s.accepted t
    · have h' : acceptTrial sameSize s = .error .sizeMismatch := by
        simp [acceptTrial, ht, hb]
      rw [h'] at h
      injection h with he
      exact ⟨he.symm, rfl⟩
    · have h' : acceptTrial sameSize s = .ok { s with accepted := t, trial := none } := by
        simp [acceptTrial, ht, hb]
      rw [h'] at h
      cases h

/-! ## 输出失败不回滚已提交状态 -/

/-- 提交之后的诊断与输出阶段不写状态。 -/
theorem afterCommit_preserves_state (a : Attempt) (s : RunState) :
    (afterCommit a s).1 = s := by
  unfold afterCommit
  split <;> rfl

/-- 输出失败只影响结果，不回滚本次已提交的增量。 -/
theorem output_failure_preserves_commit (a : Attempt) (s : RunState) (h : a.outputOk = false) :
    afterCommit a s = (s, .failed (.output a)) := by
  simp [afterCommit, h]

/-- 提交边界之后不存在活动试算，无论输出是否成功。 -/
theorem commitOrFail_no_trial (a : Attempt) (s : RunState) :
    (commitOrFail a s).1.trial = none := by
  unfold commitOrFail
  split
  · rfl
  · next s' hacc =>
    have hn : s'.trial = none := acceptTrial_ok_no_trial hacc
    unfold afterCommit
    split <;> exact hn

end NovaFEA.Theorems
