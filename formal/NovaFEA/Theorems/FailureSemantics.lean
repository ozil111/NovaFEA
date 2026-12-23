/-
  单元求值失败语义契约：几何/运动学/凝聚/材料失败与构形处置。

  对应 C++：
  - `element::ElementFailure`（`system/element/ElementFailure.h`）
  - `NonlinearAssembly` 的 fatal 优先报告与 `NonlinearNewton` 的
    cutback/fatal 映射。

  本文件只形式化失败传播和状态语义，不建模 Jacobian 数值算法。
-/
import NovaFEA.Semantics.Evaluate
import NovaFEA.Semantics.Increment
import NovaFEA.Theorems.Composition

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 构形决定处置 -/

theorem reference_failure_is_fatal :
    dispositionForConfiguration .reference = .fatal := rfl

theorem accepted_start_failure_is_fatal :
    dispositionForConfiguration .acceptedStart = .fatal := rfl

theorem trial_midpoint_failure_is_retryable :
    dispositionForConfiguration .trialMidpoint = .retryable := rfl

theorem trial_endpoint_failure_is_retryable :
    dispositionForConfiguration .trialEndpoint = .retryable := rfl

theorem reference_or_accepted_failure_is_fatal (c : Configuration)
    (h : c = .reference ∨ c = .acceptedStart) :
    dispositionForConfiguration c = .fatal := by
  rcases h with rfl | rfl <;> rfl

theorem trial_failure_is_retryable (c : Configuration)
    (h : c = .trialMidpoint ∨ c = .trialEndpoint) :
    dispositionForConfiguration c = .retryable := by
  rcases h with rfl | rfl <;> rfl

/-! ## 单元失败出口携带类别与处置 -/

theorem failed_element_op (uid : Nat) (dofs : List Equation) (k : ElementKernel)
    (u : List Int) (h : Read → Option Int)
    (hfail : k.geomOk u ((h ⟨.accepted, .element uid⟩).getD 0) = false) :
    (elementOp uid dofs k).body u h =
      .failed (.elementFailure k.failureKind
        (dispositionForConfiguration k.failureConfiguration)) := by
  simp [elementOp, hfail]

theorem reference_geometry_failure_is_fatal (uid : Nat) (dofs : List Equation)
    (k : ElementKernel) (u : List Int) (h : Read → Option Int)
    (hfail : k.geomOk u ((h ⟨.accepted, .element uid⟩).getD 0) = false) :
    (elementOp uid dofs
        { k with failureKind := .geometry, failureConfiguration := .reference }
      ).body u h =
      .failed (.elementFailure .geometry .fatal) := by
  have h' := failed_element_op uid dofs
    { k with failureKind := .geometry, failureConfiguration := .reference } u h hfail
  simpa [dispositionForConfiguration] using h'

theorem trial_geometry_failure_is_retryable (uid : Nat) (dofs : List Equation)
    (k : ElementKernel) (u : List Int) (h : Read → Option Int)
    (hfail : k.geomOk u ((h ⟨.accepted, .element uid⟩).getD 0) = false) :
    (elementOp uid dofs
        { k with failureKind := .geometry, failureConfiguration := .trialEndpoint }
      ).body u h =
      .failed (.elementFailure .geometry .retryable) := by
  have h' := failed_element_op uid dofs
    { k with failureKind := .geometry, failureConfiguration := .trialEndpoint } u h hfail
  simpa [dispositionForConfiguration] using h'

/-! ## Newton / 增量处置 -/

/-- 失败到 Newton 结果的映射：fatal 终止，可缩步失败进入 cutback。 -/
def newtonOutcomeOfFailure : OpFailure → NewtonOutcome
  | .elementFailure _ .fatal => .fatal
  | .elementFailure _ .retryable => .cutback
  | .missingBinding => .fatal
  | .evaluation => .fatal

theorem fatal_failure_maps_to_fatal (kind : ElementFailureKind) :
    newtonOutcomeOfFailure (.elementFailure kind .fatal) = .fatal := rfl

theorem retryable_failure_maps_to_cutback (kind : ElementFailureKind) :
    newtonOutcomeOfFailure (.elementFailure kind .retryable) = .cutback := rfl

/-- 参考或已接受构形失效映射为 Newton fatal，不进入缩步重试。 -/
theorem fatal_element_failure_never_retried (p : Policy) (maxOuter outer : Nat)
    (a : Attempt) (rest : List Attempt) (s : RunState)
    (hdt : ¬ a.dt < a.dtMin) (h : a.newton = .fatal) :
    runIncrementAux p maxOuter outer (a :: rest) s =
      (discardTrial s, .failed .newtonFatal) := by
  simp [runIncrementAux, hdt, h]

/-- 试算几何失效允许流程在非 DIRECT 模式下缩步重试。 -/
theorem retryable_cutback_retries (p : Policy) (maxOuter outer : Nat)
    (a : Attempt) (rest : List Attempt) (s : RunState)
    (hdt : ¬ a.dt < a.dtMin) (h : a.newton = .cutback)
    (hd : p.directMode = false) :
    runIncrementAux p maxOuter outer (a :: rest) s =
      runIncrementAux p maxOuter 0 rest (beginTrial (discardTrial s)) := by
  simp [runIncrementAux, hdt, h, hd]

/-- DIRECT 模式下即使可缩步失败也终止，不重试。 -/
theorem direct_cutback_stops (p : Policy) (maxOuter outer : Nat)
    (a : Attempt) (rest : List Attempt) (s : RunState)
    (hdt : ¬ a.dt < a.dtMin) (h : a.newton = .cutback)
    (hd : p.directMode = true) :
    runIncrementAux p maxOuter outer (a :: rest) s =
      (discardTrial s, .failed .newtonNotConverged) := by
  simp [runIncrementAux, hdt, h, hd]

/-! ## 多失败合并：fatal 优先 -/

theorem selectFailure_prefers_fatal_left (a b : OpFailure)
    (h : a.isFatal = true) : selectFailure a b = a := by
  simp [selectFailure, h]

theorem selectFailure_prefers_fatal_right (a b : OpFailure)
    (ha : a.isFatal = false) (hb : b.isFatal = true) :
    selectFailure a b = b := by
  simp [selectFailure, ha, hb]

theorem selectFailure_keeps_first_retryable (a b : OpFailure)
    (ha : a.isFatal = false) (hb : b.isFatal = false) :
    selectFailure a b = a := by
  simp [selectFailure, ha, hb]

theorem isFatal_false_cases (a : OpFailure) (h : a.isFatal = false) :
    ∃ kind, a = .elementFailure kind .retryable := by
  cases a with
  | elementFailure kind disposition =>
      cases disposition with
      | fatal => simp [OpFailure.isFatal] at h
      | retryable => exact ⟨kind, rfl⟩
  | missingBinding => simp [OpFailure.isFatal] at h
  | evaluation => simp [OpFailure.isFatal] at h

theorem selectFailure_fatal_if_any (a b : OpFailure)
    (h : a.isFatal = true ∨ b.isFatal = true) :
    (selectFailure a b).isFatal = true := by
  rcases h with ha | hb
  · rw [selectFailure_prefers_fatal_left a b ha]
    exact ha
  · by_cases ha : a.isFatal = true
    · rw [selectFailure_prefers_fatal_left a b ha]
      exact ha
    · have haf : a.isFatal = false := by
        cases h' : a.isFatal <;> simp_all
      rw [selectFailure_prefers_fatal_right a b haf hb]
      exact hb

theorem fatal_element_failure_precedes_retryable :
    selectFailureList
      [.elementFailure .kinematics .retryable,
       .elementFailure .geometry .fatal] =
      some (.elementFailure .geometry .fatal) := by decide

theorem selectFailureList_cons_ne_none (f : OpFailure) (rest : List OpFailure) :
    selectFailureList (f :: rest) ≠ none := by
  unfold selectFailureList
  cases selectFailureList rest <;> simp

theorem selectFailureList_fatal_of_exists {fs : List OpFailure} {r : OpFailure}
    (hr : selectFailureList fs = some r)
    (hf : ∃ f ∈ fs, f.isFatal = true) :
    r.isFatal = true := by
  induction fs generalizing r with
  | nil =>
      rcases hf with ⟨f, hmem, _⟩
      simp at hmem
  | cons f rest ih =>
      rcases hf with ⟨g, hmem, hgf⟩
      simp only [List.mem_cons] at hmem
      rcases hmem with hgf_eq | hmem
      · subst g
        cases hrest : selectFailureList rest with
        | none =>
            have hsum : selectFailureList (f :: rest) = some f := by
              simp [selectFailureList, hrest]
            rw [hsum] at hr
            injection hr with hEq
            subst hEq
            exact hgf
        | some r2 =>
            have hsum : selectFailureList (f :: rest) = some (selectFailure f r2) := by
              simp [selectFailureList, hrest]
            rw [hsum] at hr
            injection hr with hEq
            subst hEq
            exact selectFailure_fatal_if_any f r2 (Or.inl hgf)
      · have hrestfatal : ∃ g ∈ rest, g.isFatal = true := ⟨g, hmem, hgf⟩
        cases hrest : selectFailureList rest with
        | none =>
            have hne : selectFailureList rest ≠ none := by
              cases rest with
              | nil => rcases hrestfatal with ⟨g', hg', _⟩; simp at hg'
              | cons f' r' => exact selectFailureList_cons_ne_none f' r'
            exact absurd hrest hne
        | some r2 =>
            have hr2f : r2.isFatal = true := ih hrest hrestfatal
            have hsum : selectFailureList (f :: rest) = some (selectFailure f r2) := by
              simp [selectFailureList, hrest]
            rw [hsum] at hr
            injection hr with hEq
            subst hEq
            exact selectFailure_fatal_if_any f r2 (Or.inr hr2f)

/-! ## 两种失败均不得提交候选历史 -/

theorem failed_element_op_writes_nothing (uid : Nat) (dofs : List Equation)
    (k : ElementKernel) (u : List Int) (h : Read → Option Int) (r : OpFailure)
    (hfail : (elementOp uid dofs k).body u h = .failed r) :
    ((elementOp uid dofs k).body u h).writes = [] := by
  simp [hfail, OpResult.writes]

theorem geometry_failure_writes_nothing (uid : Nat) (dofs : List Equation)
    (k : ElementKernel) (u : List Int) (h : Read → Option Int)
    (hfail : k.geomOk u ((h ⟨.accepted, .element uid⟩).getD 0) = false) :
    ((elementOp uid dofs k).body u h).writes = [] := by
  have hfailed := failed_element_op uid dofs k u h hfail
  exact failed_element_op_writes_nothing uid dofs k u h _ hfailed

theorem failed_chain_has_no_commit_result {ops : List Operator} {u : List Int}
    {s : SolverState Fields} {acc : Assembled} {r : OpFailure}
    (h : runOps ops u s acc = .failed r) :
    ∀ s' acc', runOps ops u s acc ≠ .ok s' acc' :=
  runOps_failure_yields_nothing h

end NovaFEA.Theorems
