/-
  契约策略下的终止性质：终止时不存在活动试算；被接受的结果必来自收敛的尝试。

  “契约策略”指 `Policy` 的两个开关都取严格值：
  终止失败前先丢弃试算；ALM 外层达到上限仍未收敛时拒绝接受。
-/
import NovaFEA.Theorems.Isolation
import NovaFEA.Theorems.Commit

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

private theorem snd_eq {α β : Type} {a b : α} {x y : β} (h : (a, x) = (b, y)) : x = y := by
  injection h

/-! ## 提交阶段的两个辅助性质 -/

/-- 提交阶段结束后不存在活动试算。 -/
theorem finish_no_trial (a : Attempt) (iters : Nat) (s : RunState) :
    (finishIncrement a iters s).1.trial = none := by
  cases hb : a.contactCommitOk with
  | true =>
    have h1 : finishIncrement a iters s = commitOrFail a (commitCandidate a iters s) := by
      simp [finishIncrement, hb]
    rw [h1]
    exact commitOrFail_no_trial a (commitCandidate a iters s)
  | false =>
    have h1 : finishIncrement a iters s = (discardTrial s, .failed .contactCommit) := by
      simp [finishIncrement, hb]
    rw [h1]
    rfl

/-- 输出阶段不产生新的接受：被接受的尝试就是提交阶段携带的那次尝试。 -/
theorem afterCommit_accepted (a₀ a : Attempt) (s s' : RunState)
    (h : afterCommit a₀ s = (s', .accepted a)) : a = a₀ := by
  cases hout : a₀.outputOk with
  | true =>
    have h1 : afterCommit a₀ s = (s, .accepted a₀) := by simp [afterCommit, hout]
    rw [h1] at h
    injection snd_eq h with h2
    exact h2.symm
  | false =>
    have h1 : afterCommit a₀ s = (s, .failed (.output a₀)) := by simp [afterCommit, hout]
    rw [h1] at h
    cases snd_eq h

theorem commitOrFail_accepted (a₀ a : Attempt) (s s' : RunState)
    (h : commitOrFail a₀ s = (s', .accepted a)) : a = a₀ := by
  unfold commitOrFail at h
  cases hacc : acceptTrial sameSize s with
  | error e =>
    rw [hacc] at h
    cases snd_eq h
  | ok s'' =>
    rw [hacc] at h
    exact afterCommit_accepted a₀ a s'' s' h

/-- 提交阶段只可能接受提交阶段携带的那次尝试。 -/
theorem finish_accepted_attempt (a₀ a : Attempt) (iters : Nat) (s s' : RunState)
    (h : finishIncrement a₀ iters s = (s', .accepted a)) : a = a₀ := by
  cases hb : a₀.contactCommitOk with
  | true =>
    have h1 : finishIncrement a₀ iters s = commitOrFail a₀ (commitCandidate a₀ iters s) := by
      simp [finishIncrement, hb]
    rw [h1] at h
    exact commitOrFail_accepted a₀ a (commitCandidate a₀ iters s) s' h
  | false =>
    have h1 : finishIncrement a₀ iters s = (discardTrial s, .failed .contactCommit) := by
      simp [finishIncrement, hb]
    rw [h1] at h
    cases snd_eq h

/-- 两种提交结果使用同一组前提。下限约束候选步长，允许精确输出截短实际步长。 -/
def CommitRequirements (p : Policy) (a : Attempt) : Prop :=
  a.dtMin ≤ a.dt ∧ a.contactCommitOk = true ∧
    (∃ u iters, a.newton = .converged u iters) ∧
    (p.requireAlmConverged = true → a.alm.eligible)

/-- 对任意策略分开检查两个开关。脚本耗尽只表示观察中断。
    输出失败发生在提交之后，不能归入提交前的失败。 -/
def IncrementPost (p : Policy) (before : Fields) (r : RunState × Outcome) : Prop :=
  match r.2 with
  | .exhausted => r.1.accepted = before
  | .accepted a | .failed (.output a) =>
      r.1.trial = none ∧ r.1.accepted.increment = before.increment + 1 ∧ CommitRequirements p a
  | .failed f => r.1.accepted = before ∧
      (p.discardOnStepBelowMin = true ∨ f ≠ .stepBelowMinimum → r.1.trial = none)

private theorem finish_post (p : Policy) (a : Attempt) (s : RunState) (u : List Int)
    (iters : Nat) (hn : a.newton = .converged u iters)
    (valid : ¬ a.dt < a.dtMin)
    (ha : p.requireAlmConverged = true → a.alm.eligible) :
    ∀ before, s.accepted = before → IncrementPost p before (finishIncrement a iters s) := by
  intro before he
  subst before
  unfold finishIncrement
  split
  · simp [IncrementPost, discardTrial]
  have ready : a.contactCommitOk = true := by grind
  unfold commitOrFail
  cases h : acceptTrial sameSize (commitCandidate a iters s) with
  | error => simp [IncrementPost, discardTrial, commitCandidate, writeTrial_preserves_accepted]
  | ok s' =>
    obtain ⟨t, ht, _, rfl⟩ := acceptTrial_ok_shape h
    have hi : t.increment = s.accepted.increment + 1 := by
      cases h : s.trial <;> simp [commitCandidate, writeTrial, h] at ht
      subst t
      rfl
    cases ho : a.outputOk <;> simp [afterCommit, ho, IncrementPost, hi]
    all_goals exact ⟨Int.not_lt.mp valid, ready, ⟨u, iters, hn⟩, ha⟩

/-- 沿增量循环的递归分支归纳。cutback 从已接受状态重建，ALM 重解只写候选。 -/
theorem increment_post (p : Policy) (limit outer : Nat) (as : List Attempt) (s : RunState) :
    IncrementPost p s.accepted (runIncrementAux p limit outer as s) := by
  fun_induction runIncrementAux p limit outer as s
  case case2 =>
    cases hd : p.discardOnStepBelowMin <;> simp [IncrementPost, discardTrial, hd]
  -- 两种 Newton 重试都重新开始试算。
  case case5 | case7 => assumption
  -- ALM 重解保留暂存值。
  case case8 =>
    rename_i ih
    simpa +zetaDelta only [writeTrial_preserves_accepted] using ih
  case case10 =>
    rename_i ih
    simpa +zetaDelta only [beginTrial, discardTrial, writeTrial_preserves_accepted] using ih
  -- 只有这三条路径能进入提交阶段。
  case case11 | case13 | case14 =>
    apply finish_post
    · assumption
    · assumption
    · unfold AlmOutcome.eligible
      grind
    · simp +zetaDelta only [writeTrial_preserves_accepted]
  all_goals simp +zetaDelta [IncrementPost, discardTrial, writeTrial_preserves_accepted]

/-- 任意重试前缀后，所有提交前失败都保留完整的已接受状态，包括 DIRECT。 -/
theorem precommit_failure_preserves_accepted (p : Policy) (limit : Nat)
    (as : List Attempt) (s s' : RunState) (f : Failure)
    (h : runIncrement p limit as s = (s', .failed f)) (hf : ∀ a, f ≠ .output a) :
    s'.accepted = s.accepted := by
  have post := increment_post p limit 0 as (beginTrial (discardTrial s))
  unfold runIncrement at h
  rw [h] at post
  cases f <;> first | exact post.1 | exact False.elim (hf _ rfl)

/-- 输出失败仍然完成了一次提交。 -/
theorem output_failure_advances_increment (p : Policy) (limit : Nat)
    (as : List Attempt) (s s' : RunState)
    (a : Attempt) (h : runIncrement p limit as s = (s', .failed (.output a))) :
    s'.trial = none ∧ s'.accepted.increment = s.accepted.increment + 1 := by
  have post := increment_post p limit 0 as (beginTrial (discardTrial s))
  unfold runIncrement at h
  rw [h] at post
  exact ⟨post.1, post.2.1⟩

/-- 脚本耗尽不等于求解器终止。 -/
theorem terminal_has_no_trial (maxOuter : Nat) :
    ∀ (as : List Attempt) (outer : Nat) (s s' : RunState) (o : Outcome),
      runIncrementAux contractPolicy maxOuter outer as s = (s', o) →
      o ≠ .exhausted → s'.trial = none := by
  intro as outer s s' o h ht
  have post := increment_post contractPolicy maxOuter outer as s
  rw [h] at post
  cases o with
  | exhausted => contradiction
  | accepted => exact post.1
  | failed f =>
    cases f <;> first | exact post.1 | exact post.2 (.inl rfl)

/-- 收敛指脚本报告 Newton 收敛且 ALM 不适用或求值达标。 -/
theorem accepted_is_converged (maxOuter : Nat) :
    ∀ (as : List Attempt) (outer : Nat) (s s' : RunState) (a : Attempt),
      runIncrementAux contractPolicy maxOuter outer as s = (s', .accepted a) →
      (∃ u iters, a.newton = .converged u iters) ∧
        a.alm.eligible := by
  intro as outer s s' a h
  have post := increment_post contractPolicy maxOuter outer as s
  rw [h] at post
  obtain ⟨_, _, hn, ha⟩ := post.2.2
  exact ⟨hn, ha rfl⟩

/-- 任意策略下的提交前提，包括 DIRECT 和提交后输出失败的路径。 -/
theorem committed_meets_requirements (p : Policy)
    (limit : Nat) (as : List Attempt) (s : RunState) (a : Attempt)
    (h : (runIncrement p limit as s).2.committedAttempt = some a) :
    CommitRequirements p a := by
  have post := increment_post p limit 0 as (beginTrial (discardTrial s))
  unfold runIncrement at h
  generalize runIncrementAux p limit 0 as (beginTrial (discardTrial s)) = r at h post
  cases r with
  | mk state o =>
    cases o with
    | exhausted => contradiction
    | accepted b =>
      simp [Outcome.committedAttempt] at h
      subst a
      exact post.2.2
    | failed f =>
      cases f <;> simp [Outcome.committedAttempt] at h
      subst a
      exact post.2.2

theorem committed_is_numerically_eligible (p : Policy) (strict : p.requireAlmConverged = true)
    (limit : Nat) (as : List Attempt) (s : RunState) (a : Attempt)
    (h : (runIncrement p limit as s).2.committedAttempt = some a) :
    a.numericallyEligible := by
  obtain ⟨_, _, hn, ha⟩ := committed_meets_requirements p limit as s a h
  exact ⟨hn, ha strict⟩

end NovaFEA.Theorems
