/-
  算子契约的组合安全性：已接受状态只读、失败不部分提交、写入不越界、
  独立算子可交换、cutback 后重新求值不依赖旧候选，并与 00 阶段的提交定理衔接。

  对应 C++：`NonlinearAssembly.cpp`（阶段1 纯计算、阶段2 写 trial）、`ImplicitContact.cpp`
  （装配是纯函数、增广只写暂存、提交才写历史）、`StateManager`（唯一提交边界）。
-/
import NovaFEA.Semantics.Evaluate
import NovaFEA.Theorems.Commit
import NovaFEA.Theorems.Isolation

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 任意算子序列保持已接受状态 -/

/-- 应用一个算子不改变已接受状态：算子的写入只落在候选上。 -/
theorem applyOp_preserves_accepted (op : Operator) (u : List Int)
    (s : SolverState Fields) (acc : Assembled) :
    match applyOp op u s acc with
    | .ok s' _ => s'.accepted = s.accepted
    | .failed _ => True := by
  unfold applyOp
  cases op.body u (fun r => s.read r) with
  | ok c ws => simp [writeTrial_preserves_accepted]
  | failed r => trivial

/-- 任意算子序列（含中途失败的）都不改变已接受状态。 -/
theorem runOps_preserves_accepted :
    ∀ (ops : List Operator) (u : List Int) (s : SolverState Fields) (acc : Assembled),
      match runOps ops u s acc with
      | .ok s' _ => s'.accepted = s.accepted
      | .failed _ => True := by
  intro ops
  induction ops with
  | nil => intro u s acc; rfl
  | cons op rest ih =>
    intro u s acc
    unfold runOps
    cases hap : applyOp op u s acc with
    | failed r => trivial
    | ok s' acc' =>
      have hpres : s'.accepted = s.accepted := by
        have h := applyOp_preserves_accepted op u s acc
        rw [hap] at h
        simpa using h
      have ih' := ih u s' acc'
      cases hr : runOps rest u s' acc' with
      | failed r => simp only [hr]
      | ok s'' acc'' =>
        simp only [hr] at ih' ⊢
        exact ih'.trans hpres

/-- 成功的求值链：已接受状态仍等于起点。 -/
theorem runOps_ok_accepted {ops : List Operator} {u : List Int} {s s' : SolverState Fields}
    {acc acc' : Assembled} (h : runOps ops u s acc = .ok s' acc') :
    s'.accepted = s.accepted := by
  have h' := runOps_preserves_accepted ops u s acc
  rw [h] at h'
  exact h'

/-- 一次试算求值同样不推进已接受状态。 -/
theorem evaluateAttempt_preserves_accepted (plan : AssemblyPlan) (u : List Int)
    (s : SolverState Fields) :
    match evaluateAttempt plan u s with
    | .ok s' _ => s'.accepted = s.accepted
    | .failed _ => True :=
  runOps_preserves_accepted plan.ops u (beginTrial (discardTrial s)) zeroContrib

/-! ## 局部失败无法部分提交 -/

/-- 算子失败时不写候选、不累加贡献，也不产生任何状态。 -/
theorem applyOp_failed_atomic (op : Operator) (u : List Int) (s : SolverState Fields)
    (acc : Assembled) (r : OpFailure) (h : op.body u (fun q => s.read q) = .failed r) :
    applyOp op u s acc = .failed r := by
  simp [applyOp, h]

/-- 链中任一算子失败时整条链失败：调用方拿不到任何可以提交的部分结果。 -/
theorem runOps_failure_yields_nothing {ops : List Operator} {u : List Int}
    {s : SolverState Fields} {acc : Assembled} {r : OpFailure}
    (h : runOps ops u s acc = .failed r) :
    ∀ s' acc', runOps ops u s acc ≠ .ok s' acc' := by
  intro s' acc' h'
  rw [h] at h'
  nomatch h'

/-- 失败链之后丢弃候选并重新开始试算：候选恰为已接受状态，失败前的候选写入不可达。 -/
theorem failure_then_cutback_starts_from_accepted (s : SolverState Fields) :
    (beginTrial (discardTrial s)).trial = some s.accepted :=
  retry_from_accepted s

/-- 状态层的提交边界仍是唯一的生效点：求值链成功后提交，候选整体提升。
    复用 00 阶段的 `commit_atomic`。 -/
theorem chain_commit_is_atomic {ops : List Operator} {u : List Int}
    {s s' s'' : SolverState Fields} {acc acc' : Assembled} {t : Fields}
    (hchain : runOps ops u s acc = .ok s' acc')
    (ht : s'.trial = some t) (hacc : acceptTrial sameSize s' = .ok s'') :
    s''.accepted = t ∧ s''.trial = none ∧ s''.epoch = s'.epoch ∧ s'.accepted = s.accepted :=
  ⟨(commit_atomic ht hacc).1, (commit_atomic ht hacc).2.1,
    (commit_atomic ht hacc).2.2, runOps_ok_accepted hchain⟩

/-! ## 写入不越界：契约禁止隐藏写入 -/

/-- 候选上的写入若不落在某个读取的槽位上，该读取不变。 -/
theorem read_writeTrial_applyWrites_of_ne (s : SolverState Fields) (ws : List (Slot × Int))
    (layer : Layer) (slot : Slot) (h : ∀ p ∈ ws, p.1 ≠ slot) :
    (writeTrial (applyWrites ws) s).read ⟨layer, slot⟩ = s.read ⟨layer, slot⟩ := by
  cases layer <;> cases ht : s.trial
  · simp [SolverState.read, writeTrial, ht]
  · simp [SolverState.read, writeTrial, ht]
  · simp [SolverState.read, writeTrial, ht]
  · simp only [SolverState.read, writeTrial, ht]
    rw [Fields.readSlot_applyWrites]
    have hn : lastWrite slot ws = none := lastWrite_none_of_forall_ne h
    simp [hn]

/-- 另一算子写下的槽位不在本算子的读范围内时，本算子的输出不变。 -/
theorem body_after_disjoint_writes (op other : Operator) (hc : op.Contract) (u : List Int)
    (s : SolverState Fields) (ws : List (Slot × Int))
    (hws : ∀ p ∈ ws, p.1 ∈ other.writes)
    (hread : ∀ sl, sl ∈ other.writes → ∀ r ∈ op.reads, r.slot ≠ sl) :
    op.body u (fun r => (writeTrial (applyWrites ws) s).read r) =
      op.body u (fun r => s.read r) := by
  apply hc.2
  intro r hr
  cases r with
  | mk layer slot =>
    exact read_writeTrial_applyWrites_of_ne s ws layer slot
      (fun p hp => (hread p.1 (hws p hp) ⟨layer, slot⟩ hr).symm)

/-- 满足契约的算子不会改动声明范围之外的候选历史：隐藏写入会被这条定理挡住。 -/
theorem applyOp_no_hidden_write (op : Operator) (hc : op.Contract) (u : List Int)
    (s s' : SolverState Fields) (acc acc' : Assembled)
    (h : applyOp op u s acc = .ok s' acc') (sl : Slot) (hsl : sl ∉ op.writes) :
    s'.read ⟨Layer.candidate, sl⟩ = s.read ⟨Layer.candidate, sl⟩ := by
  unfold applyOp at h
  cases hb : op.body u (fun r => s.read r) with
  | failed r =>
    rw [hb] at h
    nomatch h
  | ok c ws =>
    rw [hb] at h
    cases h
    apply read_writeTrial_applyWrites_of_ne
    intro p hp heq
    have hmem : p ∈ (op.body u (fun r => s.read r)).writes := by
      rw [hb]
      exact hp
    have heq' : p.1 = sl := heq
    apply hsl
    rw [← heq']
    exact hc.1 u (fun r => s.read r) p hmem

/-! ## 交换次序所需的独立性前提 -/

theorem disjointWrites_of_independent {a b : Operator} {wa wb : List (Slot × Int)}
    (hwa : ∀ p ∈ wa, p.1 ∈ a.writes) (hwb : ∀ p ∈ wb, p.1 ∈ b.writes)
    (h : ∀ sl, sl ∈ a.writes → sl ∉ b.writes) : DisjointWrites wa wb := by
  intro p hp q hq heq
  have hq' : q.1 ∈ b.writes := hwb q hq
  rw [← heq] at hq'
  exact h p.1 (hwa p hp) hq'

theorem addContrib_swap (acc ca cb : Assembled) :
    addContrib (addContrib acc ca) cb = addContrib (addContrib acc cb) ca := by
  funext d
  simp only [addContrib]
  omega

/-- 独立算子可交换：两个次序都成功，且结果在可观察意义上相同。
    前提是写范围不相交、各自的读范围不包含对方写下的槽位；归约本身可交换。 -/
theorem independent_ops_commute (a b : Operator) (ha : a.Contract) (hb : b.Contract)
    (hi : Independent a b) (u : List Int) (s : SolverState Fields) (acc : Assembled)
    (ca cb : Assembled) (wa wb : List (Slot × Int))
    (ha_ok : a.body u (fun r => s.read r) = .ok ca wa)
    (hb_ok : b.body u (fun r => s.read r) = .ok cb wb) :
    ∃ s₁ acc₁ s₂ acc₂,
      runOps [a, b] u s acc = .ok s₁ acc₁ ∧
      runOps [b, a] u s acc = .ok s₂ acc₂ ∧
      ObsEq s₁ s₂ acc₁ acc₂ := by
  have hwa : ∀ p ∈ wa, p.1 ∈ a.writes := fun p hp =>
    ha.1 u (fun r => s.read r) p (by rw [ha_ok]; exact hp)
  have hwb : ∀ p ∈ wb, p.1 ∈ b.writes := fun p hp =>
    hb.1 u (fun r => s.read r) p (by rw [hb_ok]; exact hp)
  have hb_after : b.body u (fun r => (writeTrial (applyWrites wa) s).read r) = .ok cb wb := by
    rw [body_after_disjoint_writes b a hb u s wa hwa hi.2.1, hb_ok]
  have ha_after : a.body u (fun r => (writeTrial (applyWrites wb) s).read r) = .ok ca wa := by
    rw [body_after_disjoint_writes a b ha u s wb hwb hi.2.2, ha_ok]
  refine ⟨writeTrial (applyWrites wb) (writeTrial (applyWrites wa) s),
          addContrib (addContrib acc ca) cb,
          writeTrial (applyWrites wa) (writeTrial (applyWrites wb) s),
          addContrib (addContrib acc cb) ca, ?_, ?_, ?_⟩
  · simp only [runOps, applyOp, ha_ok, hb_after]
  · simp only [runOps, applyOp, hb_ok, ha_after]
  · refine ⟨?_, ?_, ?_⟩
    · simp only [writeTrial_preserves_accepted]
    · intro sl
      rw [writeTrial_comp, writeTrial_comp]
      cases ht : s.trial with
      | none => simp [SolverState.read, writeTrial, ht]
      | some t =>
        simp only [SolverState.read, writeTrial, ht]
        exact readSlot_applyWrites_comm t sl
          (disjointWrites_of_independent hwa hwb hi.1)
    · intro d
      have hacc := congrFun (addContrib_swap acc ca cb) d
      simp only [addContrib] at hacc ⊢
      omega

/-! ## cutback 后重新求值不依赖旧候选 -/

/-- 写入只在候选上做：候选相同时，写入后的状态也相同。 -/
theorem writeTrial_congr (f : Fields → Fields) {s₁ s₂ : SolverState Fields}
    (h₁ : s₁.accepted = s₂.accepted) (h₂ : s₁.trial = s₂.trial) :
    (writeTrial f s₁).accepted = (writeTrial f s₂).accepted ∧
      (writeTrial f s₁).trial = (writeTrial f s₂).trial := by
  cases ht : s₁.trial with
  | none =>
    have hn : s₂.trial = none := by rw [← h₂, ht]
    simp [writeTrial, ht, hn, h₁]
  | some t =>
    have hs : s₂.trial = some t := by rw [← h₂, ht]
    simp [writeTrial, ht, hs, h₁]

/-- 读视图只取决于已接受状态与候选：两者相同则整个读函数相同。 -/
theorem read_congr {s₁ s₂ : SolverState Fields}
    (h₁ : s₁.accepted = s₂.accepted) (h₂ : s₁.trial = s₂.trial) :
    (fun r => s₁.read r) = (fun r => s₂.read r) := by
  funext r
  cases r with
  | mk layer slot =>
    cases layer
    · simp [SolverState.read, h₁]
    · cases ht : s₁.trial with
      | none =>
        have hn : s₂.trial = none := by rw [← h₂, ht]
        simp [SolverState.read, ht, hn, h₁]
      | some t =>
        have hs : s₂.trial = some t := by rw [← h₂, ht]
        simp [SolverState.read, ht, hs]

/-- 已接受状态与候选都相同的两个状态上，同一条算子链给出相同的结果。 -/
theorem runOps_congr :
    ∀ (ops : List Operator) (u : List Int) (s₁ s₂ : SolverState Fields) (acc : Assembled),
      s₁.accepted = s₂.accepted → s₁.trial = s₂.trial →
      match runOps ops u s₁ acc, runOps ops u s₂ acc with
      | .ok a₁ b₁, .ok a₂ b₂ => a₁.accepted = a₂.accepted ∧ a₁.trial = a₂.trial ∧ b₁ = b₂
      | .failed r₁, .failed r₂ => r₁ = r₂
      | _, _ => False := by
  intro ops
  induction ops with
  | nil =>
    intro u s₁ s₂ acc h₁ h₂
    simp [runOps, h₁, h₂]
  | cons op rest ih =>
    intro u s₁ s₂ acc h₁ h₂
    have hread := read_congr h₁ h₂
    simp only [runOps, applyOp]
    cases hb : op.body u (fun r => s₁.read r) with
    | failed r =>
      have hb₂ : op.body u (fun r => s₂.read r) = .failed r := by rw [← hread, hb]
      simp [hb₂]
    | ok c ws =>
      have hb₂ : op.body u (fun r => s₂.read r) = .ok c ws := by rw [← hread, hb]
      simp only [hb₂]
      obtain ⟨hc₁, hc₂⟩ := writeTrial_congr (applyWrites ws) h₁ h₂
      exact ih u _ _ _ hc₁ hc₂

/-- cutback 后重新求值只取决于已接受状态：丢弃再开始试算得到的新候选就是已接受状态，
    因而已接受状态相同的两个起点给出相同的求值结果，与被丢弃的旧候选无关。 -/
theorem reevaluation_after_cutback_depends_only_on_accepted
    (ops : List Operator) (u : List Int) (s₁ s₂ : SolverState Fields)
    (h : s₁.accepted = s₂.accepted) :
    match runOps ops u (beginTrial (discardTrial s₁)) zeroContrib,
          runOps ops u (beginTrial (discardTrial s₂)) zeroContrib with
    | .ok a₁ b₁, .ok a₂ b₂ => a₁.accepted = a₂.accepted ∧ a₁.trial = a₂.trial ∧ b₁ = b₂
    | .failed r₁, .failed r₂ => r₁ = r₂
    | _, _ => False :=
  runOps_congr ops u _ _ zeroContrib h (by simp [beginTrial, discardTrial, h])

/-- cutback 后的候选层读到的就是已接受历史：被拒绝候选里的任何内容都不可达。 -/
theorem cutback_candidate_reads_accepted (s : SolverState Fields) (sl : Slot) :
    (beginTrial (discardTrial s)).read ⟨.candidate, sl⟩ = s.accepted.readSlot sl := rfl

/-- 任意成功前缀之后的局部错误原样传播，即使后缀非空。 -/
theorem local_failure_propagates (pre post : List Operator) (op : Operator)
    (u : List Int) (s t : FieldsState) (a b : Assembled) (r : OpFailure)
    (hp : runOps pre u s a = .ok t b)
    (hf : op.body u t.read = .failed r) :
    runOps (pre ++ op :: post) u s a = .failed r := by
  induction pre generalizing s a with
  | nil =>
    simp [runOps] at hp
    obtain ⟨rfl, rfl⟩ := hp
    simp [runOps, applyOp, hf]
  | cons x xs ih =>
    simp only [List.cons_append, runOps] at hp ⊢
    cases hx : applyOp x u s a <;> simp [hx] at hp ⊢
    exact ih _ _ hp

theorem prepared_commit_no_staged {s out : FieldsState}
    (h : acceptTrial sameSize (prepareContactHistory s) = .ok out) :
    noStaged out.accepted = true := by
  obtain ⟨t, ht, _, ho⟩ := acceptTrial_ok_shape h
  subst out
  cases hs : s.trial with
  | none => simp [prepareContactHistory, writeTrial, hs] at ht
  | some f =>
    simp [prepareContactHistory, writeTrial, hs] at ht
    subst t
    simp [noStaged, promoteStaged, List.all_eq_true]
    constructor <;> intro x _ <;> split <;> simp_all

end NovaFEA.Theorems
