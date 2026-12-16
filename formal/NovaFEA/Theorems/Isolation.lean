/-
  试算隔离、丢弃与重试、ALM 重解保留候选、cutback 清除候选、reset 使旧状态失效。

  对应 `docs/state.md` 的状态机与 P5（区分试算、接受和失败）。
-/
import NovaFEA.Semantics.Increment

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 状态层：丢弃与重试 -/

/-- 丢弃试算不改变已接受状态。 -/
theorem discard_preserves_accepted {S : Type} (s : SolverState S) :
    (discardTrial s).accepted = s.accepted := rfl

/-- 丢弃后不存在活动试算。 -/
theorem discard_removes_trial {S : Type} (s : SolverState S) :
    (discardTrial s).trial = none := rfl

/-- 重试从原已接受状态开始：丢弃后再开始试算，候选恰为已接受状态的拷贝。 -/
theorem retry_from_accepted {S : Type} (s : SolverState S) :
    (beginTrial (discardTrial s)).trial = some s.accepted := rfl

/-- 试算已活动时 `beginTrial` 原样返回：候选（连同暂存乘子）不被重新复制覆盖。
    这是 ALM 外层在同一候选内重解的基础。 -/
theorem beginTrial_keeps_active_trial {S : Type} (s : SolverState S) (t : S)
    (h : s.trial = some t) : beginTrial s = s := by
  simp [beginTrial, h]

/-- 没有活动试算时 `beginTrial` 把已接受状态整体复制为候选。 -/
theorem beginTrial_copies_accepted {S : Type} (s : SolverState S) (h : s.trial = none) :
    (beginTrial s).trial = some s.accepted := by
  simp [beginTrial, h]

/-- 试算期间的任何写入都不触及已接受状态。 -/
theorem writeTrial_preserves_accepted {S : Type} (f : S → S) (s : SolverState S) :
    (writeTrial f s).accepted = s.accepted := by
  unfold writeTrial
  cases h : s.trial with
  | none => rfl
  | some t => rfl

/-- 试算期间的写入只改写候选，且候选保持活动。 -/
theorem writeTrial_keeps_trial_active {S : Type} (f : S → S) (s : SolverState S) (t : S)
    (h : s.trial = some t) : (writeTrial f s).trial = some (f t) := by
  simp [writeTrial, h]

/-- 没有活动试算时写入不生效。 -/
theorem writeTrial_without_trial {S : Type} (f : S → S) (s : SolverState S)
    (h : s.trial = none) : writeTrial f s = s := by
  simp [writeTrial, h]

/-! ## reset 与 seed -/

/-- `reset()` 清空全部状态并严格递增 epoch：依赖旧 epoch 的派生数据不得继续使用。 -/
theorem reset_invalidates_old_state {S : Type} [Inhabited S] (s : SolverState S) :
    (reset s).trial = none ∧ (reset s).accepted = default ∧
      (reset s).epoch = s.epoch + 1 ∧ s.epoch < (reset s).epoch := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  simp [reset]

/-- `seed()` 整体替换已接受状态并丢弃候选：它不是提交路径。 -/
theorem seed_drops_trial {S : Type} (s : SolverState S) (a : S) :
    (seed s a).trial = none ∧ (seed s a).accepted = a := ⟨rfl, rfl⟩

/-! ## cutback：丢弃整个试算，下一次尝试从同一已接受状态重建 -/

/-- cutback 分支：丢弃候选并立即开始新的试算，ALM 外层计数清零。 -/
theorem cutback_forgets_trial (p : Policy) (maxOuter outer : Nat) (a : Attempt)
    (rest : List Attempt) (s : RunState)
    (hdt : ¬ a.dt < a.dtMin) (hn : a.newton = .cutback) (hd : p.directMode = false) :
    runIncrementAux p maxOuter outer (a :: rest) s =
      runIncrementAux p maxOuter 0 rest (beginTrial (discardTrial s)) := by
  simp [runIncrementAux, hdt, hn, hd]

/-- 不收敛分支与 cutback 同样处理：丢弃候选并从同一已接受状态重试。 -/
theorem not_converged_retries_from_accepted (p : Policy) (maxOuter outer : Nat) (a : Attempt)
    (rest : List Attempt) (s : RunState)
    (hdt : ¬ a.dt < a.dtMin) (hn : a.newton = .notConverged) (hd : p.directMode = false) :
    runIncrementAux p maxOuter outer (a :: rest) s =
      runIncrementAux p maxOuter 0 rest (beginTrial (discardTrial s)) := by
  simp [runIncrementAux, hdt, hn, hd]

/-- cutback 后的新候选恰为已接受状态，被丢弃候选中的任何内容都不可达。 -/
theorem cutback_candidate_is_accepted {S : Type} (s : SolverState S) :
    (beginTrial (discardTrial s)).trial = some s.accepted := rfl

/-- 若已接受状态不含暂存乘子，cutback 后的新候选同样不含暂存乘子：
    被拒绝试算的暂存乘子不会留下。 -/
theorem cutback_candidate_has_no_staged (s : RunState) (h : noStaged s.accepted = true) :
    ∀ t, (beginTrial (discardTrial s)).trial = some t → noStaged t = true := by
  intro t ht
  rw [cutback_candidate_is_accepted] at ht
  injection ht with ht'
  rw [← ht']
  exact h

/-! ## ALM 外层重解：同一目标内不结束试算 -/

/-- ALM 修正量超容差且未达外层上限时：不丢弃候选，暂存乘子留在同一候选内继续有效，
    已接受状态不变。 -/
theorem alm_retry_preserves_trial (p : Policy) (maxOuter outer : Nat) (a : Attempt)
    (rest : List Attempt) (s : RunState) (u : List Int) (iters : Nat) (l : Int) (t : Fields)
    (hdt : ¬ a.dt < a.dtMin) (hn : a.newton = .converged u iters)
    (ha : a.alm = .exceedsTolerance l) (houter : outer + 1 < maxOuter)
    (hactive : s.trial = some t) :
    runIncrementAux p maxOuter outer (a :: rest) s =
        runIncrementAux p maxOuter (outer + 1) rest
          (writeTrial (stageMultiplier l) (writeTrial (fun c => { c with u := u }) s)) ∧
      (writeTrial (stageMultiplier l) (writeTrial (fun c => { c with u := u }) s)).accepted =
        s.accepted ∧
      (writeTrial (stageMultiplier l) (writeTrial (fun c => { c with u := u }) s)).trial =
        some (stageMultiplier l { t with u := u }) := by
  refine ⟨?_, ?_, ?_⟩
  · simp [runIncrementAux, hdt, hn, ha, houter]
  · simp [writeTrial, hactive]
  · simp [writeTrial, hactive]

/-- 对任意后续脚本，超限后的自动重试与从原已接受状态重新启动增量等价。
    缩步数值由后续脚本给出。DIRECT 在相同条件下终止。 -/
theorem alm_limit_restarts_or_stops (p : Policy) (strict : p.requireAlmConverged = true)
    (limit outer : Nat) (a : Attempt) (rest : List Attempt) (s : RunState)
    (u : List Int) (iters : Nat) (l : Int)
    (hdt : ¬ a.dt < a.dtMin) (hn : a.newton = .converged u iters)
    (ha : a.alm = .exceedsTolerance l) (hl : limit ≤ outer + 1) :
    runIncrementAux p limit outer (a :: rest) s =
      if p.directMode then (discardTrial s, .failed .almNotConverged)
      else runIncrement p limit rest s := by
  have hdiscard (f : Fields → Fields) (x : RunState) :
      discardTrial (writeTrial f x) = discardTrial x := by
    cases ht : x.trial <;> simp [writeTrial, ht, discardTrial]
  rw [runIncrementAux]
  simp only [hdt, hn, ha, Nat.not_lt.mpr hl, strict, ↓reduceIte, hdiscard, runIncrement]

/-- 候选步长不足时直接终止，不读取本轮 Newton 结果或后续脚本，DIRECT 同样适用。 -/
theorem below_min_stops (p : Policy) (clean : p.discardOnStepBelowMin = true)
    (limit outer : Nat) (a : Attempt) (rest : List Attempt) (s : RunState)
    (small : a.dt < a.dtMin) :
    runIncrementAux p limit outer (a :: rest) s =
      (discardTrial s, .failed .stepBelowMinimum) := by
  simp [runIncrementAux, small, clean]

/-- 任何接触的判据求值失败都必须终止，即使还有重试机会。 -/
theorem alm_evaluation_failure_stops (p : Policy) (limit outer : Nat)
    (a : Attempt) (rest : List Attempt) (s : RunState) (u : List Int) (iters : Nat)
    (hdt : ¬ a.dt < a.dtMin) (hn : a.newton = .converged u iters)
    (ha : a.alm = .evaluationFailed) :
    runIncrementAux p limit outer (a :: rest) s =
      (discardTrial s, .failed .almEvaluation) := by
  cases ht : s.trial <;> simp [runIncrementAux, hdt, hn, ha, discardTrial, writeTrial, ht]

end NovaFEA.Theorems
