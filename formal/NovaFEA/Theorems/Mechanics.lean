/-
  06 阶段定理：装配、约束变换与罚函数之间的数学关系。

  依赖 01～03 的模型（`Core/Assembly.lean` 复用 03 的 `contribOf`），
  覆盖 P1、P4、P7：
  - 装配保持虚功，且与遍历顺序无关；
  - 约束变换把全局虚功限制到约束流形上，变换后刚度的虚功等于各单元局部虚功之和；
  - 重复装配同一来源会重复计入虚功（与 03 的 `duplicate_assembly_doubles` 一致）；
  - 罚函数保持对称与正定，但只是近似（反例见 `Theorems/MechanicsGaps.lean`）。
-/
import NovaFEA.Core.Assembly
import NovaFEA.Core.Transform
import NovaFEA.Core.TieElim
import NovaFEA.Core.Penalty

namespace NovaFEA.Core

/-! ## 变换后的双线性型 -/

/-- 变换后刚度的双线性型：`δqᵀ (Tᵀ K T) q = (T δq)ᵀ K (T q)`。
    这是“约束流形上的虚功等于全自由度虚功”的形式。 -/
theorem sandwich_bilinear (ndof nq : Nat) (T K : Mat) (dq q : Vec) :
    dot nq dq (mulVec nq (sandwich ndof T K) q) =
      dot ndof (applyT nq T dq) (mulVec ndof K (applyT nq T q)) := by
  rw [← sandwich_apply, applyTT_adjoint]

/-! ## 装配与约束变换的组合 -/

/-- 变换后刚度的虚功等于各单元在容许位移上的局部虚功之和：
    装配（局部 → 全局）与约束变换（全局 → 约束流形）可交换地保持虚功。 -/
theorem reduced_stiffness_work_is_element_work
    (ndof nq : Nat) (T : Mat) (es : List Element) (q dq : Vec)
    (hb : ∀ e ∈ es, ∀ a < e.size, e.dof a < ndof) :
    dot nq dq (mulVec nq (sandwich ndof T (assemble es)) q) =
      (es.map (fun e => localWork e (applyT nq T dq) (applyT nq T q))).sum := by
  rw [sandwich_bilinear]
  exact assemble_virtual_work ndof es (applyT nq T dq) (applyT nq T q) hb

/-- 装配整体虚功等于各单元局部虚功之和（`assemble_virtual_work` 的直接表述）。 -/
theorem assembly_preserves_virtual_work
    (n : Nat) (es : List Element) (du u : Vec)
    (hb : ∀ e ∈ es, ∀ a < e.size, e.dof a < n) :
    dot n du (mulVec n (assemble es) u) = (es.map (fun e => localWork e du u)).sum :=
  assemble_virtual_work n es du u hb

/-- 装配与单元遍历顺序无关（精确算术）。 -/
theorem assembly_order_independent {es₁ es₂ : List Element} (h : es₁.Perm es₂) :
    assemble es₁ = assemble es₂ := assemble_perm h

/-- 装配与条目顺序无关（精确算术）。 -/
theorem assembly_entries_order_independent {ts₁ ts₂ : List Entry} (h : ts₁.Perm ts₂) :
    matOf ts₁ = matOf ts₂ := matOf_perm h

/-! ## 重复装配 -/

/-- 同一单元装配两次，虚功翻倍：局部贡献必须恰好装配一次（与 03 的结论一致）。 -/
theorem duplicate_assembly_doubles (n : Nat) (e : Element) (du u : Vec)
    (h : ∀ a < e.size, e.dof a < n) :
    dot n du (mulVec n (matOf (entriesOf e ++ entriesOf e)) u) = 2 * localWork e du u := by
  rw [matOf_append]
  have hsplit : dot n du (mulVec n (addMat (matOf (entriesOf e)) (matOf (entriesOf e))) u) =
      dot n du (mulVec n (matOf (entriesOf e)) u) +
        dot n du (mulVec n (matOf (entriesOf e)) u) := by
    rw [← dot_add_right]
    exact dot_congr (fun _ _ => rfl) (fun i _ => mulVec_add_matrix n _ _ u i)
  rw [hsplit, element_virtual_work n e du u h]
  omega

/-! ## 罚函数与精确消元 -/

/-- 罚函数刚度对称（`K` 对称时）。 -/
theorem penalty_keeps_symmetry {nrows : Nat} (k : Int) (G : Mat) {K : Mat}
    (hK : Symmetric K) : Symmetric (penaltyMat nrows k G K) :=
  penaltyMat_symmetric k G hK

/-- 罚函数刚度正定（`k ≥ 0` 且 `K` 正定时）。 -/
theorem penalty_keeps_posDef {nrows ndof : Nat} {k : Int} (hk : 0 ≤ k) (G : Mat) {K : Mat}
    (hK : PosDef ndof K) : PosDef ndof (penaltyMat nrows k G K) :=
  penaltyMat_posDef hk G hK

/-- 罚函数刚度的二次型等于原二次型加上 `k` 倍的约束违反量平方和：
    罚函数不改变原问题的能量，只惩罚约束违反量。 -/
theorem penalty_energy (nrows ndof : Nat) (k : Int) (G K : Mat) (u : Vec) :
    quad ndof (penaltyMat nrows k G K) u =
      quad ndof K u + k * sumRange nrows (fun r =>
        (sumRange ndof (fun a => G r a * u a)) * (sumRange ndof (fun a => G r a * u a))) :=
  quad_penaltyMat nrows ndof k G K u

/-! ## 模态：质量矩阵与刚度矩阵使用同一变换 -/

/-- 模态的变换后刚度与质量用同一个 T：变换后的特征残差等于 `Tᵀ` 作用在全自由度
    特征残差上（规定值按零处理，即齐次变换）。 -/
theorem modal_same_transform (ndof nq : Nat) (T K M : Mat) (φ : Vec) (ω2 : Int) (p : Nat) :
    mulVec nq (sandwich ndof T K) φ p - ω2 * mulVec nq (sandwich ndof T M) φ p =
      applyTT ndof T (fun a => mulVec ndof K (applyT nq T φ) a -
        ω2 * mulVec ndof M (applyT nq T φ) a) p :=
  modal_reduced_residual ndof nq T K M φ ω2 p

/-- 变换后的质量二次型等于全自由度质量二次型在 `T q` 上的取值（动能不变）。 -/
theorem modal_mass_energy (ndof nq : Nat) (T M : Mat) (q : Vec) :
    quad nq (sandwich ndof T M) q = quad ndof M (applyT nq T q) :=
  quad_sandwich_mass ndof nq T M q

/-- 集中质量正定且 T 满列秩时，变换后的质量矩阵正定。 -/
theorem modal_mass_positive {ndof nq : Nat} (T : Mat) {M : Mat}
    (hM : PosDef ndof M) (hT : FullColumnRank ndof nq T) :
    PosDef nq (sandwich ndof T M) :=
  modal_mass_posDef T hM hT

/-! ## 满列秩前提 -/

/-- 由 Tie 约束行构造的 T 满列秩：工程路径满足 `sandwich_posDef` 的前提。 -/
theorem tie_transform_is_full_column_rank (e : TieElim) (h : e.WellFormed) :
    FullColumnRank e.ndof e.nq (tieT e) :=
  tieT_fullColumnRank e h

/-- 普通 SPC 缩减（选择矩阵）在保留自由度互不相同时也满列秩。 -/
theorem spc_reduction_is_full_column_rank (ndof nq : Nat) (retain : Nat → Nat)
    (hrange : ∀ p < nq, retain p < ndof)
    (hinj : ∀ p₁ < nq, ∀ p₂ < nq, retain p₁ = retain p₂ → p₁ = p₂) :
    FullColumnRank ndof nq (selectT retain) :=
  selectT_fullColumnRank ndof nq retain hrange hinj

/-- 全空间残差可含约束反力。只要求它与所有容许虚位移正交。 -/
theorem projected_zero_iff (e : TieElim) (h : e.Complete) (r : Vec) :
    (∀ p < e.nq, applyTT e.ndof (tieT e) r p = 0) ↔
    (∀ du, e.Admissible (fun _ => 0) du → dot e.ndof du r = 0) := by
  constructor
  · intro hz du hd
    obtain ⟨dq, he⟩ := admissible_represented e h _ _ hd
    have he' : ∀ i < e.ndof, du i = applyT e.nq (tieT e) dq i := by
      intro i hi
      simpa [affine, u0_zero] using (he i hi).symm
    rw [dot_congr he' (fun _ _ => rfl), ← applyTT_adjoint,
      dot_congr (fun _ _ => rfl) hz, dot_zero_right]
  · intro hw p hp
    have hr := hw _ (homogeneous_tie e h (fun i => if p = i then 1 else 0))
    rw [← applyTT_adjoint, dot_comm, dot_delta] at hr
    simpa [hp] using hr

/-- 用独立定义的物理容许虚位移检验静力平衡，排除漏列导致的假平衡。 -/
theorem tie_equilibrium_iff (e : TieElim) (h : e.Complete) (K : Mat) (f val q : Vec) :
    (∀ p < e.nq, mulVec e.nq (sandwich e.ndof (tieT e) K) q p =
      reducedRhs e.ndof (tieT e) K f (u0Of e val) p) ↔
    ∀ du, e.Admissible (fun _ => 0) du →
      dot e.ndof du (residual e.ndof K f (affine e.nq (tieT e) q (u0Of e val))) = 0 := by
  rw [← projected_zero_iff e h]
  simp only [reduced_residual]
  constructor <;> intro he p hp <;> have := he p hp <;> omega

/-- 约化特征方程与固定约束下的模态虚功等价。非零振型还需 φ 非零。 -/
theorem tie_modal_iff (e : TieElim) (h : e.Complete) (K M : Mat) (φ : Vec) (ω2 : Int) :
    (∀ p < e.nq, mulVec e.nq (sandwich e.ndof (tieT e) K) φ p -
      ω2 * mulVec e.nq (sandwich e.ndof (tieT e) M) φ p = 0) ↔
    ∀ du, e.Admissible (fun _ => 0) du →
      dot e.ndof du (fun a => mulVec e.ndof K (applyT e.nq (tieT e) φ) a -
        ω2 * mulVec e.ndof M (applyT e.nq (tieT e) φ) a) = 0 := by
  rw [← projected_zero_iff e h]
  simp only [modal_reduced_residual]

end NovaFEA.Core
