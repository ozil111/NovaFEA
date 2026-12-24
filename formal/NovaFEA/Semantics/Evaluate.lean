/-
  求值链：单元（路径相关材料）、接触、ALM 增广、接触历史提交、载荷与约束。

  对应 C++：
  - `system/nonlinearstatic/NonlinearAssembly.cpp`：单元算子与 `trial->set_element`；
  - `system/contact/ImplicitContact.cpp`：`assemble_contact`、`alm_augment_if_needed`、`commit_contact_state`；
  - `system/nonlinearstatic/NonlinearStaticConstraints.cpp`：`build_force_vector_at`；
  - `system/contact/ImplicitContact.cpp` 的 `assemble_tie`：罚 tie 约束贡献。

  数值内容由调用方以“内核”参数给出；本文件固定每个算子的读范围、写范围与失败出口，
  并证明它们满足 `Operator.Contract`。
-/
import NovaFEA.Core.Operator

namespace NovaFEA.Semantics

open NovaFEA.Core

/-! ## 单元算子：路径相关材料 -/

/-- 单元内核：读试位移与已接受单元历史，产出内力与候选历史。
    对应 `compute_c3d8r_lg_element(coords0, u_trial, u_n, state_n, ...)` 的纯函数部分。 -/
structure ElementKernel where
  /-- 几何是否有效（`geom_ok`）。 -/
  geomOk : List Int → Int → Bool
  /-- 单元在某个全局方程上的内力分量（`f_int[i]` 与 `dof_g[i]`）。 -/
  force : List Int → Int → Equation → Int
  /-- 候选历史载荷（`trial_state`）。 -/
  history : List Int → Int → Int
  /-- 求值失败类别（默认几何，兼容只关心几何有效性的内核）。 -/
  failureKind : ElementFailureKind := .geometry
  /-- 失败发生构形，决定 fatal/retryable（默认试算终点即可缩步）。 -/
  failureConfiguration : Configuration := .trialEndpoint

/-- 单元算子：读已接受层的单元历史，写候选层的同一槽位。
    求值失败时失败且不写任何历史（`assemble_nonlinear` 在 `eval_ok = false` 时直接返回，
    不做装配也不写 trial）。 -/
def elementOp (uid : Nat) (dofs : List Equation) (k : ElementKernel) : Operator :=
  { id := (.element, uid)
    reads := [⟨.accepted, .element uid⟩]
    writes := [.element uid]
    body := fun u h =>
      let hist := (h ⟨.accepted, .element uid⟩).getD 0
      if k.geomOk u hist then
        .ok (contribOf (dofs.map (fun d => (d, k.force u hist d))))
          [(.element uid, k.history u hist)]
      else
        .failed (.elementFailure k.failureKind
          (dispositionForConfiguration k.failureConfiguration)) }

theorem elementOp_contract (uid : Nat) (dofs : List Equation) (k : ElementKernel) :
    (elementOp uid dofs k).Contract := by
  refine ⟨?_, ?_⟩
  · intro u h p hp
    simp only [elementOp, OpResult.writes] at hp
    by_cases hg : k.geomOk u ((h ⟨.accepted, .element uid⟩).getD 0) = true
    · simp only [hg, ↓reduceIte, List.mem_singleton] at hp
      rw [hp]
      exact List.mem_singleton_self _
    · simp [hg] at hp
  · intro u h₁ h₂ hh
    have hread : h₁ ⟨.accepted, .element uid⟩ = h₂ ⟨.accepted, .element uid⟩ :=
      hh ⟨.accepted, .element uid⟩ List.mem_cons_self
    simp only [elementOp, hread]

/-! ## 接触算子 -/

/-- 接触内核：读试位移、生效乘子与暂存乘子，产出接触力。 -/
structure ContactKernel where
  /-- 接触对求值是否成功（`evaluate_contact_pairs`）。 -/
  evalOk : List Int → Int → Int → Bool
  /-- 接触在某个全局方程上的力分量。 -/
  force : List Int → Int → Int → Equation → Int

/-- 接触算子：读候选层的接触历史与暂存乘子，只产生贡献，不写任何历史。
    候选层在没有活动试算时退回已接受状态，对应
    `assemble_nonlinear` 的 `trial != nullptr ? trial->contact : accepted.contact`。 -/
def contactOp (slave : Nat) (dofs : List Equation) (k : ContactKernel) : Operator :=
  { id := (.contact, slave)
    reads := [⟨.candidate, .contact slave⟩, ⟨.candidate, .staged slave⟩]
    writes := []
    body := fun u h =>
      let lam := (h ⟨.candidate, .contact slave⟩).getD 0
      let eff := (h ⟨.candidate, .staged slave⟩).getD lam
      if k.evalOk u lam eff then
        .ok (contribOf (dofs.map (fun d => (d, k.force u lam eff d)))) []
      else
        .failed .evaluation }

theorem contactOp_contract (slave : Nat) (dofs : List Equation) (k : ContactKernel) :
    (contactOp slave dofs k).Contract := by
  refine ⟨?_, ?_⟩
  · intro u h p hp
    simp only [contactOp, OpResult.writes] at hp
    by_cases hg : k.evalOk u ((h ⟨.candidate, .contact slave⟩).getD 0)
        ((h ⟨.candidate, .staged slave⟩).getD ((h ⟨.candidate, .contact slave⟩).getD 0)) = true
    · simp [hg] at hp
    · simp [hg] at hp
  · intro u h₁ h₂ hh
    have hlam : h₁ ⟨.candidate, .contact slave⟩ = h₂ ⟨.candidate, .contact slave⟩ :=
      hh ⟨.candidate, .contact slave⟩ List.mem_cons_self
    have hstaged : h₁ ⟨.candidate, .staged slave⟩ = h₂ ⟨.candidate, .staged slave⟩ :=
      hh ⟨.candidate, .staged slave⟩ (List.mem_cons_of_mem _ List.mem_cons_self)
    simp only [contactOp, hlam, hstaged]

/-! ## ALM 外层增广 -/

/-- ALM 外层增广：在收敛的试算上把新乘子写入候选的暂存槽位。
    对应 `alm_augment_if_needed`：先写 `lambda_trial`，再由控制流决定是否重解。 -/
def almAugmentOp (slave : Nat) (update : List Int → Int → Int) : Operator :=
  { id := (.augment, slave)
    reads := [⟨.candidate, .contact slave⟩, ⟨.candidate, .staged slave⟩]
    writes := [.staged slave]
    body := fun u h =>
      let lam := (h ⟨.candidate, .contact slave⟩).getD 0
      let eff := (h ⟨.candidate, .staged slave⟩).getD lam
      .ok zeroContrib [(.staged slave, update u eff)] }

theorem almAugmentOp_contract (slave : Nat) (update : List Int → Int → Int) :
    (almAugmentOp slave update).Contract := by
  refine ⟨?_, ?_⟩
  · intro u h p hp
    simp only [almAugmentOp, OpResult.writes, List.mem_singleton] at hp
    rw [hp]
    exact List.mem_singleton_self _
  · intro u h₁ h₂ hh
    have hlam : h₁ ⟨.candidate, .contact slave⟩ = h₂ ⟨.candidate, .contact slave⟩ :=
      hh ⟨.candidate, .contact slave⟩ List.mem_cons_self
    have hstaged : h₁ ⟨.candidate, .staged slave⟩ = h₂ ⟨.candidate, .staged slave⟩ :=
      hh ⟨.candidate, .staged slave⟩ (List.mem_cons_of_mem _ List.mem_cons_self)
    simp only [almAugmentOp, hlam, hstaged]

/-! ## 接触历史提交 -/

/-- 接触求值成功后、接受前，统一处理普通和 mortar 暂存乘子。 -/
def prepareContactHistory (s : FieldsState) : FieldsState := writeTrial promoteStaged s

/-! ## 载荷与约束 -/

/-- 载荷算子：节点力与跟随压力。跟随压力读试位移（构形相关），不读任何历史。
    对应 `build_force_vector_at`：先 `reset_external_forces` 再累加。 -/
def loadOp (id : Nat) (dofs : List Equation) (force : List Int → Equation → Int) : Operator :=
  { id := (.load, id)
    reads := []
    writes := []
    body := fun u _ => .ok (contribOf (dofs.map (fun d => (d, force u d)))) [] }

theorem loadOp_contract (id : Nat) (dofs : List Equation) (force : List Int → Equation → Int) :
    (loadOp id dofs force).Contract := by
  refine ⟨?_, ?_⟩
  · intro u h p hp
    simp [loadOp, OpResult.writes] at hp
  · intro u h₁ h₂ _
    rfl

/-- 约束算子（罚 tie 与固定消元行）：纯贡献；缺集合或映射、约束行非法时失败。
    对应 `ImplicitContact::assemble_tie` 与 `TieEliminationTransform::init`。 -/
def tiePenaltyOp (id : Nat) (dofs : List Equation) (force : List Int → Equation → Int)
    (rowsOk : Bool) : Operator :=
  { id := (.tie, id)
    reads := []
    writes := []
    body := fun u _ =>
      if rowsOk then .ok (contribOf (dofs.map (fun d => (d, force u d)))) []
      else .failed .missingBinding }

theorem tiePenaltyOp_contract (id : Nat) (dofs : List Equation) (force : List Int → Equation → Int)
    (rowsOk : Bool) : (tiePenaltyOp id dofs force rowsOk).Contract := by
  refine ⟨?_, ?_⟩
  · intro u h p hp
    simp only [tiePenaltyOp, OpResult.writes] at hp
    by_cases hr : rowsOk = true
    · simp [hr] at hp
    · simp [hr] at hp
  · intro u h₁ h₂ _
    rfl

/-! ## 一次试算求值 -/

/-- 一轮装配只允许每个来源一次、每个候选槽位一个写者。 -/
structure AssemblyPlan where
  ops : List Operator
  contracts : ∀ op ∈ ops, op.Contract
  singleWrite : ∀ op ∈ ops, ∀ u h, ((op.body u h).writes.map Prod.fst).Nodup
  sources : (ops.map Operator.id).Nodup
  writers : (ops.flatMap Operator.writes).Nodup

/-- 一次试算求值：丢弃旧候选、从已接受状态开始试算、在空缓冲上运行算子链。
    对应 runner 的 `discard_trial(); begin_trial();` 与 `evaluate` 之前 `F_int.setZero`、
    `reset_external_forces` 的清零责任。 -/
def evaluateAttempt (plan : AssemblyPlan) (u : List Int) (s : SolverState Fields) : StepResult :=
  runOps plan.ops u (beginTrial (discardTrial s)) zeroContrib

end NovaFEA.Semantics
