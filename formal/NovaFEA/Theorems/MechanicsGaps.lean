/-
  06 阶段的合法实例与反例。

  合法实例：双块拉伸形状的三自由度模型（一个规定自由度、一条 Tie 约束行），
  验证装配、约束变换与虚功保持。反例：
  - 遗漏偏置：右端用 `Tᵀ f` 而不是 `Tᵀ (f − K c)`；
  - 秩亏：T 不满列秩时，K 正定而 `Tᵀ K T` 不正定；
  - 错误质量变换：模态里质量只做指标缩减而刚度做约束变换；
  - 罚函数近似：罚函数解满足罚方程但不满足约束行，精确消元解严格满足约束行；
  - 重复装配：同一来源装配两次，虚功翻倍。
-/
import NovaFEA.Theorems.Mechanics

namespace NovaFEA.Core

/-! ## 合法实例：双块算例 -/

/-- 双块算例的刚度：三自由度链式弹簧，由条目装配而成。 -/
def twoBlockK : Mat := matOf
  [ { row := 0, col := 0, val := 2 }, { row := 0, col := 1, val := -1 },
    { row := 1, col := 0, val := -1 }, { row := 1, col := 1, val := 2 },
    { row := 1, col := 2, val := -1 }, { row := 2, col := 1, val := -1 },
    { row := 2, col := 2, val := 2 } ]

/-- 节点载荷：作用在自由度 1 上。 -/
def twoBlockF : Vec := contribOf [(1, 2)]

/-- 规定值：自由度 0 被规定为 2。 -/
def twoBlockVal : Vec := contribOf [(0, 2)]

/-- 双块算例的消元变换：自由度 0 被规定，自由度 2 从属于自由度 1，保留自由度 1。 -/
def twoBlockElim : TieElim :=
  { ndof := 3
    prescribed := fun a => a == 0
    slaveRow := fun a => if a == 2 then some [(1, 1)] else none
    retained := [1] }

theorem twoBlock_wellFormed : twoBlockElim.WellFormed := by
  refine ⟨by decide, ?_, ?_⟩
  · intro a ha
    simp only [twoBlockElim, List.mem_singleton] at ha
    subst ha
    decide
  · intro a ha
    simp only [twoBlockElim, List.mem_singleton] at ha
    subst ha
    decide

/-- 变换后的刚度 `Tᵀ K T` 是 2。 -/
theorem twoBlock_reduced_stiffness :
    sandwich 3 (tieT twoBlockElim) twoBlockK 0 0 = 2 := by decide

/-- 变换后的右端 `Tᵀ (f − K u0)` 是 4；若遗漏偏置则只有 `Tᵀ f = 2`。 -/
theorem twoBlock_reduced_rhs :
    reducedRhs 3 (tieT twoBlockElim) twoBlockK twoBlockF (u0Of twoBlockElim twoBlockVal) 0 = 4 := by
  decide

theorem twoBlock_rhs_without_offset :
    applyTT 3 (tieT twoBlockElim) twoBlockF 0 = 2 := by decide

/-- 变换后方程的解：`q = 2`。 -/
theorem twoBlock_solution :
    mulVec 1 (sandwich 3 (tieT twoBlockElim) twoBlockK) (fun _ => 2) 0 =
      reducedRhs 3 (tieT twoBlockElim) twoBlockK twoBlockF (u0Of twoBlockElim twoBlockVal) 0 := by
  decide

/-- 恢复出的位移：三个自由度都是 2（规定值、保留未知量与从属行分别由 `u0`、`T q` 与约束行给出）。 -/
theorem twoBlock_recovered_0 :
    affine 1 (tieT twoBlockElim) (fun _ => 2) (u0Of twoBlockElim twoBlockVal) 0 = 2 := by
  decide

theorem twoBlock_recovered_1 :
    affine 1 (tieT twoBlockElim) (fun _ => 2) (u0Of twoBlockElim twoBlockVal) 1 = 2 := by
  decide

theorem twoBlock_recovered_2 :
    affine 1 (tieT twoBlockElim) (fun _ => 2) (u0Of twoBlockElim twoBlockVal) 2 = 2 := by
  decide

/-- 约束行严格满足：从属自由度 2 等于主自由度 1。 -/
theorem twoBlock_satisfies_row :
    affine 1 (tieT twoBlockElim) (fun _ => 2) (u0Of twoBlockElim twoBlockVal) 2 =
      affine 1 (tieT twoBlockElim) (fun _ => 2) (u0Of twoBlockElim twoBlockVal) 1 := by
  decide

/-- 虚功原理：全自由度残差在容许虚位移 `T δq` 上为零。 -/
theorem twoBlock_virtual_work :
    dot 3 (applyT 1 (tieT twoBlockElim) (fun _ => 1))
      (residual 3 twoBlockK twoBlockF
        (affine 1 (tieT twoBlockElim) (fun _ => 2) (u0Of twoBlockElim twoBlockVal))) = 0 := by
  decide

/-- 单元局部虚功等于散射后的全局虚功（两自由度弹簧单元）。 -/
def barElement : Element :=
  { size := 2, dof := fun a => a, k := fun a b => if a = b then 1 else -1 }

theorem barElement_virtual_work :
    dot 2 (fun i => i + 1) (mulVec 2 (matOf (entriesOf barElement)) (fun i => 2 * i + 1)) =
      localWork barElement (fun i => i + 1) (fun i => 2 * i + 1) := by
  decide

/-! ## 反例：遗漏偏置 -/

/-- 遗漏偏置时（`Tᵀ f` 代替 `Tᵀ (f − K c)`）得到的 `q' = 1` 满足错误方程，
    但恢复出的位移不满足虚功原理。 -/
theorem omitted_offset_solves_wrong_system :
    mulVec 1 (sandwich 3 (tieT twoBlockElim) twoBlockK) (fun _ => 1) 0 =
      applyTT 3 (tieT twoBlockElim) twoBlockF 0 := by
  decide

theorem omitted_offset_breaks_virtual_work :
    dot 3 (applyT 1 (tieT twoBlockElim) (fun _ => 1))
      (residual 3 twoBlockK twoBlockF
        (affine 1 (tieT twoBlockElim) (fun _ => 1) (u0Of twoBlockElim twoBlockVal))) = 2 := by
  decide

/-- 遗漏偏置得到的位移与正确解不同。 -/
theorem omitted_offset_differs_from_solution :
    affine 1 (tieT twoBlockElim) (fun _ => 1) (u0Of twoBlockElim twoBlockVal) 1 ≠
      affine 1 (tieT twoBlockElim) (fun _ => 2) (u0Of twoBlockElim twoBlockVal) 1 := by
  decide

/-! ## 反例：秩亏 -/

/-- 秩亏的 T：两列相同。 -/
def rankDefT : Mat := fun _ _ => 1

/-- 落在 T 的核里的非零向量。 -/
def rankDefQ : Vec := fun p => if p = 0 then 1 else -1

theorem rankDefQ_nonzero : NonZeroOn 2 rankDefQ := ⟨0, by decide, by decide⟩

/-- 秩亏的 T 不满列秩。 -/
theorem rank_defT_not_full_column_rank : ¬ FullColumnRank 2 2 rankDefT := by
  intro h
  obtain ⟨i, hi, hne⟩ := h rankDefQ rankDefQ_nonzero
  have hzero : applyT 2 rankDefT rankDefQ i = 0 := by
    match i with
    | 0 => decide
    | 1 => decide
    | n + 2 => omega
  exact hne hzero

/-- 秩亏时 `Tᵀ K T` 不正定，尽管 `K = I` 正定：核向量给出零二次型。 -/
theorem rank_deficient_sandwich_not_posDef :
    ¬ PosDef 2 (sandwich 2 rankDefT identMat) := by
  intro h
  have hpos := h.2 rankDefQ rankDefQ_nonzero
  have hq : quad 2 (sandwich 2 rankDefT identMat) rankDefQ = 0 := by decide
  rw [hq] at hpos
  omega

/-- 对照：同一个 T 作用在正定的 `K = I` 上，若 T 满列秩则结果正定
    （`sandwich_posDef` 的前提不可省）。 -/
theorem identMat_is_posDef : PosDef 2 identMat := identMat_posDef 2

/-! ## 反例：错误质量变换 -/

/-- 模态算例：自由度 1 从属于自由度 0，保留自由度 0，没有规定值（齐次变换）。 -/
def modalElim : TieElim :=
  { ndof := 2
    prescribed := fun _ => false
    slaveRow := fun a => if a == 1 then some [(0, 1)] else none
    retained := [0] }

def modalK : Mat := matOf
  [ { row := 0, col := 0, val := 2 }, { row := 0, col := 1, val := -1 },
    { row := 1, col := 0, val := -1 }, { row := 1, col := 1, val := 2 } ]

def modalM : Mat := identMat

theorem modalElim_wellFormed : modalElim.WellFormed := by
  refine ⟨by decide, ?_, ?_⟩
  · intro a ha
    simp only [modalElim, List.mem_singleton] at ha
    subst ha
    decide
  · intro a ha
    simp only [modalElim, List.mem_singleton] at ha
    subst ha
    decide

/-- 同一变换下：刚度与质量都折到保留自由度上，`K̂ = 2`、`M̂ = 2`。 -/
theorem modal_reduced_stiffness :
    sandwich 2 (tieT modalElim) modalK 0 0 = 2 := by decide

theorem modal_reduced_mass :
    sandwich 2 (tieT modalElim) modalM 0 0 = 2 := by decide

/-- 正确的变换后特征方程：`φ = 1`、`ω² = 1` 满足 `(K̂ − ω² M̂) φ = 0`。 -/
theorem modal_correct_mode :
    mulVec 1 (sandwich 2 (tieT modalElim) modalK) (fun _ => 1) 0 -
      1 * mulVec 1 (sandwich 2 (tieT modalElim) modalM) (fun _ => 1) 0 = 0 := by
  decide

/-- 变换后的特征残差等于 `Tᵀ` 作用在全自由度特征残差上（模态用齐次变换）。 -/
theorem modal_reduced_residual_matches_full :
    mulVec 1 (sandwich 2 (tieT modalElim) modalK) (fun _ => 1) 0 -
      1 * mulVec 1 (sandwich 2 (tieT modalElim) modalM) (fun _ => 1) 0 =
    applyTT 2 (tieT modalElim) (fun a => mulVec 2 modalK (applyT 1 (tieT modalElim) (fun _ => 1)) a -
      1 * mulVec 2 modalM (applyT 1 (tieT modalElim) (fun _ => 1)) a) 0 := by
  decide

/-- 错误质量变换：质量只做指标缩减（主子块），刚度仍做约束变换。
    此时 `M̂' = 1`，同一个模态不再满足特征方程。 -/
theorem modal_wrong_mass_transform :
    sandwich 2 (selectT (fun _ => 0)) modalM 0 0 = 1 := by decide

theorem modal_wrong_mass_breaks_mode :
    mulVec 1 (sandwich 2 (tieT modalElim) modalK) (fun _ => 1) 0 -
      1 * sandwich 2 (selectT (fun _ => 0)) modalM 0 0 ≠ 0 := by
  decide

/-! ## 反例：罚函数近似 -/

/-- 罚函数算例的约束矩阵：`g = u[1] − u[0]`。 -/
def penRow : ConstraintRow := { slave := 1, masters := [(0, 1)] }

def penG : Mat := fun r a => if r = 0 then rowCoef penRow a else 0

def penK : Mat := matOf
  [ { row := 0, col := 0, val := 2 }, { row := 0, col := 1, val := -1 },
    { row := 1, col := 0, val := -1 }, { row := 1, col := 1, val := 2 } ]

def penF : Vec := contribOf [(0, 10)]

/-- 罚函数解 `u = (6, 4)`（`k = 1`）。 -/
def penU : Vec := fun a => if a = 0 then 6 else 4

/-- 罚函数解满足罚方程 `(K + k GᵀG) u = f`。 -/
theorem penalty_solution_solves_penalized_system :
    mulVec 2 (penaltyMat 1 1 penG penK) penU 0 = penF 0 ∧
      mulVec 2 (penaltyMat 1 1 penG penK) penU 1 = penF 1 := by
  decide

/-- 但罚函数解不满足约束行：违反量为 −2（`g = u[1] − u[0] = 4 − 6`）。 -/
theorem penalty_solution_violates_constraint :
    rowValue penRow penU = -2 := by
  decide

/-- 精确消元解 `q = 5` 满足变换后方程，恢复出的位移严格满足约束行。 -/
theorem elimination_solution_solves_reduced_system :
    mulVec 1 (sandwich 2 (tieT modalElim) penK) (fun _ => 5) 0 =
      reducedRhs 2 (tieT modalElim) penK penF (u0Of modalElim (fun _ => 0)) 0 := by
  decide

theorem elimination_solution_satisfies_constraint :
    rowValue penRow (affine 1 (tieT modalElim) (fun _ => 5) (u0Of modalElim (fun _ => 0))) = 0 := by
  decide

/-- 两种约束实现的解不同：罚函数解不是消元解。 -/
theorem penalty_and_elimination_differ :
    penU 0 ≠ affine 1 (tieT modalElim) (fun _ => 5) (u0Of modalElim (fun _ => 0)) 0 := by
  decide

theorem twoBlock_complete : twoBlockElim.Complete := by
  refine ⟨twoBlock_wellFormed, ?_, ?_, ?_⟩
  · intro a _ hp
    simp [twoBlockElim] at hp
    subst a; rfl
  · intro a ha hp hn
    simp [twoBlockElim] at ha hp hn
    have : a = 1 := by omega
    subst a; exact ⟨0, rfl⟩
  · intro a ms _ hr m hm
    simp [twoBlockElim] at hr
    obtain ⟨_, rfl⟩ := hr
    simp at hm
    subst m; decide

/-- 两个独立自由度中漏掉第二个。仍满列秩，却丢失第二个平衡方程。 -/
def missingColumn : TieElim :=
  { ndof := 2, prescribed := fun _ => false, slaveRow := fun _ => none, retained := [0] }

theorem missing_column_false_equilibrium :
    FullColumnRank 2 1 (tieT missingColumn) ∧ ¬ missingColumn.Complete ∧
    (∀ dq, dot 2 (applyT 1 (tieT missingColumn) dq) (fun i => if i = 1 then 1 else 0) = 0) ∧
    missingColumn.Admissible (fun _ => 0) (fun i => if i = 1 then 1 else 0) ∧
    dot 2 (fun i => if i = 1 then 1 else 0) (fun i => if i = 1 then 1 else 0) = 1 := by
  refine ⟨tieT_fullColumnRank missingColumn ?_, ?_, ?_, ?_, by decide⟩
  · constructor <;> simp [missingColumn]
  · intro h
    obtain ⟨p, hp⟩ := h.covers 1 (by decide) rfl rfl
    simp [missingColumn, indexOfNat] at hp
  · intro dq
    simp [dot, applyT, tieT, missingColumn, indexOfNat, sumRange]
  · simp [TieElim.Admissible, missingColumn]

theorem penalty_signed_gap :
    mulVec 2 penG penU 0 = rowValue penRow penU ∧ rowValue penRow penU = -2 := by decide

/-- 规定主自由度也对从属位移有贡献；扰动中该贡献为零。 -/
def mixedElim : TieElim :=
  { ndof := 3, prescribed := fun i => i == 0,
    slaveRow := fun i => if i = 2 then some [(0, 2), (1, -1)] else none
    retained := [1] }

theorem static_offset_not_in_mode :
    affine 1 (tieT mixedElim) (fun _ => 1) (u0Of mixedElim twoBlockVal) 2 = 3 ∧
    applyT 1 (tieT mixedElim) (fun _ => 1) 2 = -1 := by decide

end NovaFEA.Core
