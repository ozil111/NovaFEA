/-
  罚函数 Tie：`K + k · GᵀG`。

  对应 C++：`system/contact/ImplicitContact.cpp` 的 `assemble_tie`
  （`emit_block` 按 `k * c_a * c_b` 发 triplet，等价于 `K += k GᵀG`，
  约束形式为 `g = u_s − Σ w u_m`），以及 `linearstatic_runner.cpp` /
  `modal_runner.cpp` / `NonlinearAssembly.cpp` 对它的调用。

  设计原则：P4（罚函数与精确消元是两种约束实现，语义不同）、
  P7（罚函数是近似：保持对称与正定，但不精确满足约束）。

  简化（有意为之）：
  - 约束矩阵 `G` 的行是约束行系数，列是自由度；不建模 `assemble_tie` 的节点块结构。
  - 只在精确算术下讨论；`k → ∞` 的极限与条件数不在本目录内。
-/
import NovaFEA.Core.Transform

namespace NovaFEA.Core

/-- 一条罚函数约束行：`g(u) = u[slave] − Σ w · u[master]`。 -/
structure ConstraintRow where
  slave : Nat
  masters : List (Nat × Int)
  deriving DecidableEq, Repr

/-- 约束行在某自由度上的系数。 -/
def rowCoef (r : ConstraintRow) (a : Nat) : Int :=
  (if a = r.slave then 1 else 0) - ((r.masters.filter (fun m => m.1 == a)).map Prod.snd).sum

/-- 约束违反量 `g(u)`。 -/
def rowValue (r : ConstraintRow) (u : Vec) : Int :=
  u r.slave - (r.masters.map (fun m => m.2 * u m.1)).sum

/-- 罚函数刚度 `K + k · GᵀG`。`G` 的行数是约束数 `nrows`；列维度由使用它的求和上限给出。 -/
def penaltyMat (nrows : Nat) (k : Int) (G K : Mat) : Mat :=
  fun i j => K i j + k * sandwich nrows G identMat i j

/-- `GᵀG` 对称。 -/
theorem sandwich_identMat_symmetric (nrows : Nat) (G : Mat) :
    Symmetric (sandwich nrows G identMat) :=
  sandwich_symmetric G identMat_symmetric

/-- 罚函数刚度保持对称性。 -/
theorem penaltyMat_symmetric {nrows : Nat} (k : Int) (G : Mat) {K : Mat}
    (hK : Symmetric K) : Symmetric (penaltyMat nrows k G K) := by
  intro i j
  unfold penaltyMat
  have hS := sandwich_identMat_symmetric nrows G i j
  rw [hK i j, hS]

/-- `GᵀG` 的二次型是约束违反量的平方和。 -/
theorem quad_sandwich_identMat (nrows ndof : Nat) (G : Mat) (u : Vec) :
    quad ndof (sandwich nrows G identMat) u =
      sumRange nrows (fun r =>
        (sumRange ndof (fun a => G r a * u a)) * (sumRange ndof (fun a => G r a * u a))) := by
  rw [quad_sandwich nrows ndof G identMat u, quad_identMat]
  rfl

/-- 罚函数刚度的二次型：原二次型加上 `k` 倍的约束违反量平方和。 -/
theorem quad_penaltyMat (nrows ndof : Nat) (k : Int) (G K : Mat) (u : Vec) :
    quad ndof (penaltyMat nrows k G K) u =
      quad ndof K u + k * sumRange nrows (fun r =>
        (sumRange ndof (fun a => G r a * u a)) * (sumRange ndof (fun a => G r a * u a))) := by
  have hsplit : penaltyMat nrows k G K =
      fun i j => K i j + (fun i j => k * sandwich nrows G identMat i j) i j := rfl
  rw [hsplit, quad_add_matrix, quad_mul_matrix, quad_sandwich_identMat]

/-- 罚函数刚度保持正定性（`k ≥ 0`）：罚项是平方和，不会引入负特征方向。 -/
theorem penaltyMat_posDef {nrows ndof : Nat} {k : Int} (hk : 0 ≤ k) (G : Mat) {K : Mat}
    (hK : PosDef ndof K) : PosDef ndof (penaltyMat nrows k G K) := by
  refine ⟨penaltyMat_symmetric k G hK.1, ?_⟩
  intro u hu
  rw [quad_penaltyMat]
  have hpos := hK.2 u hu
  have hsq : 0 ≤ sumRange nrows (fun r =>
      (sumRange ndof (fun a => G r a * u a)) * (sumRange ndof (fun a => G r a * u a))) :=
    sumRange_nonneg (fun r _ => mul_self_nonneg _)
  have hnonneg : 0 ≤ k * sumRange nrows (fun r =>
      (sumRange ndof (fun a => G r a * u a)) * (sumRange ndof (fun a => G r a * u a))) :=
    Int.mul_nonneg hk hsq
  omega

/-- 行系数给出的有符号违反量与原约束一致，重复主项也必须累加。 -/
theorem rowCoef_action (n : Nat) (r : ConstraintRow) (u : Vec)
    (hs : r.slave < n) (hm : ∀ m ∈ r.masters, m.1 < n) :
    dot n (rowCoef r) u = rowValue r u := by
  rcases r with ⟨s, ms⟩
  change s < n at hs
  change ∀ m ∈ ms, m.1 < n at hm
  induction ms with
  | nil =>
    rw [dot_comm]
    have hz : rowCoef ⟨s, []⟩ = fun i => if s = i then 1 else 0 := by
      funext i
      simp [rowCoef, eq_comm]
    rw [hz, dot_delta]
    simp [rowValue, hs]
  | cons m ms ih =>
    have hlt := hm m List.mem_cons_self
    have ht := ih (fun x hx => hm x (List.mem_cons_of_mem _ hx))
    have he : rowCoef ⟨s, m :: ms⟩ = fun a =>
        rowCoef ⟨s, ms⟩ a - (if m.1 = a then m.2 else 0) := by
      funext a
      by_cases ha : m.1 = a <;> simp [rowCoef, ha] <;> omega
    rw [he, dot_sub_left, ht, dot_comm _ _ u, dot_delta, ite_eq_left hlt]
    simp only [rowValue, List.map_cons, List.sum_cons, Int.mul_comm (u m.1)]
    omega

end NovaFEA.Core
