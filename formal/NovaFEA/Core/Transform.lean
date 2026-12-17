/-
  固定仿射自由度变换 `u = T q + c`：变换后刚度 `Tᵀ K T`、变换后右端 `Tᵀ (f − K c)`，
  以及对称性、正定性与满列秩前提。

  对应 C++：`system/contact/tie/TieElimination.cpp` 的 `TieEliminationTransform`
  （`t_columns` / `apply_residual` / `apply_tangent` / `recover_update`）与
  `solve_with_tie_elimination`：
    u = u0 + T q，K' = Tᵀ K T，rhs = Tᵀ (F − K u0)。
  同一变换也用于 `system/modal_runner.cpp`（K 与 M 都过 `apply_tangent`）与
  `system/nonlinearstatic/NonlinearNewton.cpp`（`Tᵀ(F_ext − F_int)`、`Tᵀ(K − G)T`、`du = T dq`）。
  普通 SPC 路径（`linearstatic_runner.cpp` 的 `K_ff` 与 `rhs −= K_fc u_c`）是同一变换的特例：
  T 是选择矩阵、c 是规定值，见 `selectT` 相关定理。

  设计原则：P4（共享的应是物理语义：同一约束定义构造自由度变换，供线性静力的刚度
  和模态的刚度、质量使用）、P7（数学前提显式化）。

  简化（有意为之）：
  - 精确算术（`Int`）。浮点容差、罚函数近似与构形相关约束另列边界。
  - T 以函数表示（行是全自由度、列是保留未知量），对应 C++ 的稀疏列 `t_columns`。
  - 满列秩写成“保留空间上非零的 q 映到全自由度上非零”，即 `FullColumnRank`。
    整数矩阵的秩可通过非零子式与实数域比较，本目录不引入 Mathlib，
    因此只把这条前提显式写出，不声称已证明该等价（见 README 的边界）。
  - 变换后系统的方程只对 `p < nq` 有意义（保留未知量的编号范围），
    因此平衡与虚功定理按 `∀ p < nq` 陈述。
-/
import NovaFEA.Core.Linear

namespace NovaFEA.Core

/-! ## 变换算子 -/

/-- T 的第 `p` 列：保留未知量 `p` 对全自由度的贡献。 -/
def colT (T : Mat) (p : Nat) : Vec := fun a => T a p

/-- `u = T q`：把保留未知量展开到全自由度（`recover_update`）。 -/
def applyT (nq : Nat) (T : Mat) (q : Vec) : Vec :=
  fun a => sumRange nq (fun p => T a p * q p)

/-- `Tᵀ r`：把全自由度残差折到保留未知量上（`apply_residual`）。 -/
def applyTT (ndof : Nat) (T : Mat) (r : Vec) : Vec :=
  fun p => sumRange ndof (fun a => T a p * r a)

/-- `K̂ = Tᵀ K T`（`apply_tangent`）。 -/
def sandwich (ndof : Nat) (T K : Mat) : Mat :=
  fun p q => dot ndof (colT T p) (mulVec ndof K (colT T q))

/-- 仿射变换 `u = T q + c`。`c` 是规定值与约束行在规定主自由度上的贡献（`u0`）。 -/
def affine (nq : Nat) (T : Mat) (q c : Vec) : Vec :=
  fun a => applyT nq T q a + c a

/-- 全自由度残差 `f − K u`。 -/
def residual (ndof : Nat) (K : Mat) (f u : Vec) : Vec :=
  fun a => f a - mulVec ndof K u a

/-- 变换后的右端 `Tᵀ (f − K c)`。 -/
def reducedRhs (ndof : Nat) (T K : Mat) (f c : Vec) : Vec :=
  fun p => applyTT ndof T f p - applyTT ndof T (mulVec ndof K c) p

/-! ## 线性性 -/

theorem applyT_add (nq : Nat) (T : Mat) (q₁ q₂ : Vec) (a : Nat) :
    applyT nq T (fun p => q₁ p + q₂ p) a = applyT nq T q₁ a + applyT nq T q₂ a := by
  unfold applyT
  rw [← sumRange_add]
  exact sumRange_congr (fun p _ => Int.mul_add (T a p) (q₁ p) (q₂ p))

theorem applyT_sub (nq : Nat) (T : Mat) (q₁ q₂ : Vec) (a : Nat) :
    applyT nq T (fun p => q₁ p - q₂ p) a = applyT nq T q₁ a - applyT nq T q₂ a := by
  unfold applyT
  rw [← sumRange_sub]
  exact sumRange_congr (fun p _ => Int.mul_sub (T a p) (q₁ p) (q₂ p))

theorem applyT_mul (nq : Nat) (c : Int) (T : Mat) (q : Vec) (a : Nat) :
    applyT nq T (fun p => c * q p) a = c * applyT nq T q a := by
  unfold applyT
  dsimp only []
  rw [mul_sumRange]
  exact sumRange_congr (fun p _ => by ac_rfl)

theorem applyT_zero (nq : Nat) (T : Mat) (a : Nat) : applyT nq T (fun _ => 0) a = 0 := by
  unfold applyT
  simp [Int.mul_zero, sumRange_zero]

theorem applyTT_add (ndof : Nat) (T : Mat) (r₁ r₂ : Vec) (p : Nat) :
    applyTT ndof T (fun a => r₁ a + r₂ a) p = applyTT ndof T r₁ p + applyTT ndof T r₂ p := by
  unfold applyTT
  rw [← sumRange_add]
  exact sumRange_congr (fun a _ => Int.mul_add (T a p) (r₁ a) (r₂ a))

theorem applyTT_sub (ndof : Nat) (T : Mat) (r₁ r₂ : Vec) (p : Nat) :
    applyTT ndof T (fun a => r₁ a - r₂ a) p = applyTT ndof T r₁ p - applyTT ndof T r₂ p := by
  unfold applyTT
  rw [← sumRange_sub]
  exact sumRange_congr (fun a _ => Int.mul_sub (T a p) (r₁ a) (r₂ a))

theorem applyTT_mul (ndof : Nat) (c : Int) (T : Mat) (r : Vec) (p : Nat) :
    applyTT ndof T (fun a => c * r a) p = c * applyTT ndof T r p := by
  unfold applyTT
  dsimp only []
  rw [mul_sumRange]
  exact sumRange_congr (fun a _ => by ac_rfl)

/-- `applyTT` 就是与 T 的第 `p` 列作点积。 -/
theorem applyTT_eq_dot (ndof : Nat) (T : Mat) (r : Vec) (p : Nat) :
    applyTT ndof T r p = dot ndof (colT T p) r := rfl

/-! ## 伴随：变换保持虚功 -/

/-- 伴随恒等式 `δqᵀ (Tᵀ r) = (T δq)ᵀ r`：
    变换后残差的虚功等于全自由度残差在容许虚位移 `T δq` 上的虚功。 -/
theorem applyTT_adjoint (ndof nq : Nat) (T : Mat) (dq r : Vec) :
    dot nq dq (applyTT ndof T r) = dot ndof (applyT nq T dq) r := by
  unfold dot applyTT applyT
  have h₁ : sumRange nq (fun p => dq p * sumRange ndof (fun a => T a p * r a)) =
      sumRange nq (fun p => sumRange ndof (fun a => dq p * (T a p * r a))) := by
    refine sumRange_congr (fun p _ => ?_)
    rw [mul_sumRange]
  have h₂ : sumRange nq (fun p => sumRange ndof (fun a => dq p * (T a p * r a))) =
      sumRange ndof (fun a => sumRange nq (fun p => dq p * (T a p * r a))) :=
    sumRange_comm nq ndof (fun p a => dq p * (T a p * r a))
  have h₃ : sumRange ndof (fun a => sumRange nq (fun p => dq p * (T a p * r a))) =
      sumRange ndof (fun a => sumRange nq (fun p => (T a p * dq p) * r a)) := by
    refine sumRange_congr (fun a _ => sumRange_congr (fun p _ => by ac_rfl))
  have h₄ : sumRange ndof (fun a => sumRange nq (fun p => (T a p * dq p) * r a)) =
      sumRange ndof (fun a => sumRange nq (fun p => T a p * dq p) * r a) := by
    refine sumRange_congr (fun a _ => ?_)
    rw [sumRange_mul]
  rw [h₁, h₂, h₃, h₄]

/-! ## `Tᵀ K T` 的作用 -/

/-- `mulVec` 对按保留未知量展开的向量是线性的。 -/
theorem mulVec_applyT (ndof nq : Nat) (K T : Mat) (q : Vec) (a : Nat) :
    mulVec ndof K (applyT nq T q) a =
      sumRange nq (fun p => q p * mulVec ndof K (colT T p) a) := by
  have h₁ : mulVec ndof K (applyT nq T q) a =
      sumRange ndof (fun b => K a b * sumRange nq (fun p => T b p * q p)) := rfl
  have h₂ : sumRange ndof (fun b => K a b * sumRange nq (fun p => T b p * q p)) =
      sumRange ndof (fun b => sumRange nq (fun p => K a b * (T b p * q p))) := by
    refine sumRange_congr (fun b _ => ?_)
    rw [mul_sumRange]
  have h₃ : sumRange ndof (fun b => sumRange nq (fun p => K a b * (T b p * q p))) =
      sumRange nq (fun p => sumRange ndof (fun b => K a b * (T b p * q p))) :=
    sumRange_comm ndof nq (fun b p => K a b * (T b p * q p))
  have h₄ : sumRange nq (fun p => sumRange ndof (fun b => K a b * (T b p * q p))) =
      sumRange nq (fun p => q p * sumRange ndof (fun b => K a b * T b p)) := by
    refine sumRange_congr (fun p _ => ?_)
    rw [mul_sumRange]
    exact sumRange_congr (fun b _ => by ac_rfl)
  rw [h₁, h₂, h₃, h₄]
  rfl

/-- `Tᵀ (K (T q)) = (Tᵀ K T) q`：变换后的矩阵作用等于先展开、再作用、再折回。 -/
theorem sandwich_apply (ndof nq : Nat) (T K : Mat) (q : Vec) :
    applyTT ndof T (mulVec ndof K (applyT nq T q)) = mulVec nq (sandwich ndof T K) q := by
  funext p
  rw [applyTT_eq_dot]
  have h₁ : dot ndof (colT T p) (mulVec ndof K (applyT nq T q)) =
      sumRange ndof (fun a => sumRange nq (fun p' =>
        colT T p a * (q p' * mulVec ndof K (colT T p') a))) := by
    unfold dot
    refine sumRange_congr (fun a _ => ?_)
    rw [mulVec_applyT, mul_sumRange]
  have h₂ : sumRange ndof (fun a => sumRange nq (fun p' =>
        colT T p a * (q p' * mulVec ndof K (colT T p') a))) =
      sumRange nq (fun p' => sumRange ndof (fun a =>
        colT T p a * (q p' * mulVec ndof K (colT T p') a))) :=
    sumRange_comm ndof nq (fun a p' => colT T p a * (q p' * mulVec ndof K (colT T p') a))
  have h₃ : sumRange nq (fun p' => sumRange ndof (fun a =>
        colT T p a * (q p' * mulVec ndof K (colT T p') a))) =
      sumRange nq (fun p' => q p' * sumRange ndof (fun a =>
        colT T p a * mulVec ndof K (colT T p') a)) := by
    refine sumRange_congr (fun p' _ => ?_)
    rw [mul_sumRange]
    exact sumRange_congr (fun a _ => by ac_rfl)
  have h₄ : sumRange nq (fun p' => q p' * sumRange ndof (fun a =>
        colT T p a * mulVec ndof K (colT T p') a)) =
      mulVec nq (sandwich ndof T K) q p := by
    unfold mulVec
    refine sumRange_congr (fun p' _ => ?_)
    change q p' * sandwich ndof T K p p' = sandwich ndof T K p p' * q p'
    exact Int.mul_comm _ _
  rw [h₁, h₂, h₃, h₄]

/-! ## 对称性与正定性 -/

/-- K 对称时 `Tᵀ K T` 也对称。 -/
theorem sandwich_symmetric {ndof : Nat} (T : Mat) {K : Mat} (hK : Symmetric K) :
    Symmetric (sandwich ndof T K) := by
  intro p q
  unfold sandwich
  exact bilinear_symm hK (colT T p) (colT T q)

/-- 变换后的二次型等于全自由度二次型在 `T q` 上的取值：约束流形上的能量不变。 -/
theorem quad_sandwich (ndof nq : Nat) (T K : Mat) (q : Vec) :
    quad nq (sandwich ndof T K) q = quad ndof K (applyT nq T q) := by
  unfold quad
  rw [← sandwich_apply]
  exact applyTT_adjoint ndof nq T q (mulVec ndof K (applyT nq T q))

/-- 满列秩：保留空间上的非零向量映到全自由度上仍非零。
    没有它，变换后的矩阵可以奇异，即使原矩阵正定。 -/
def FullColumnRank (ndof nq : Nat) (T : Mat) : Prop :=
  ∀ q : Vec, NonZeroOn nq q → NonZeroOn ndof (applyT nq T q)

/-- K 正定且 T 满列秩时，`Tᵀ K T` 正定。 -/
theorem sandwich_posDef {ndof nq : Nat} (T : Mat) {K : Mat}
    (hK : PosDef ndof K) (hT : FullColumnRank ndof nq T) :
    PosDef nq (sandwich ndof T K) := by
  refine ⟨sandwich_symmetric T hK.1, ?_⟩
  intro q hq
  rw [quad_sandwich]
  exact hK.2 (applyT nq T q) (hT q hq)

/-! ## 仿射变换与静力平衡 -/

/-- 变换后的残差：`Tᵀ (f − K (T q + c)) = (Tᵀ K T) q − Tᵀ (f − K c)`。
    这是 `solve_with_tie_elimination` 里 `rhs = Tᵀ (F − K u0)` 与 `K' = Tᵀ K T` 的依据。 -/
theorem reduced_residual (ndof nq : Nat) (T K : Mat) (f q c : Vec) (p : Nat) :
    applyTT ndof T (residual ndof K f (affine nq T q c)) p =
      reducedRhs ndof T K f c p - mulVec nq (sandwich ndof T K) q p := by
  have h₁ : applyTT ndof T (residual ndof K f (affine nq T q c)) p =
      applyTT ndof T f p -
        applyTT ndof T (fun a => mulVec ndof K (affine nq T q c) a) p := by
    unfold residual
    exact applyTT_sub ndof T f _ p
  have h₂ : applyTT ndof T (fun a => mulVec ndof K (affine nq T q c) a) p =
      applyTT ndof T (mulVec ndof K (applyT nq T q)) p +
        applyTT ndof T (mulVec ndof K c) p := by
    have hsplit : (fun a => mulVec ndof K (affine nq T q c) a) =
        fun a => mulVec ndof K (applyT nq T q) a + mulVec ndof K c a := by
      funext a
      exact mulVec_add_vec ndof K (applyT nq T q) c a
    rw [hsplit]
    exact applyTT_add ndof T _ _ p
  rw [h₁, h₂, sandwich_apply]
  unfold reducedRhs
  omega

/-- 变换后方程的解满足虚功原理：任何容许虚位移 `δu = T δq` 上的全自由度残差为零。 -/
theorem reduced_virtual_work {ndof nq : Nat} (T K : Mat) (f q c : Vec)
    (hsol : ∀ p < nq, mulVec nq (sandwich ndof T K) q p = reducedRhs ndof T K f c p)
    (dq : Vec) :
    dot ndof (applyT nq T dq) (residual ndof K f (affine nq T q c)) = 0 := by
  rw [← applyTT_adjoint ndof nq T dq (residual ndof K f (affine nq T q c))]
  have hfn : applyTT ndof T (residual ndof K f (affine nq T q c)) =
      fun p => reducedRhs ndof T K f c p - mulVec nq (sandwich ndof T K) q p := by
    funext p
    exact reduced_residual ndof nq T K f q c p
  rw [hfn]
  have hsub : dot nq dq (fun p => reducedRhs ndof T K f c p -
        mulVec nq (sandwich ndof T K) q p) =
      dot nq dq (reducedRhs ndof T K f c) -
        dot nq dq (mulVec nq (sandwich ndof T K) q) :=
    dot_sub_right nq dq _ _
  rw [hsub]
  have hzero : dot nq dq (mulVec nq (sandwich ndof T K) q) =
      dot nq dq (reducedRhs ndof T K f c) := by
    unfold dot
    refine sumRange_congr (fun p hp => ?_)
    rw [hsol p hp]
  rw [hzero, Int.sub_self]

/-- 反过来：若全自由度残差在所有容许虚位移上为零，则变换后方程成立。 -/
theorem reduced_equilibrium_of_virtual_work {ndof nq : Nat} (T K : Mat) (f q c : Vec)
    (hw : ∀ dq : Vec, dot ndof (applyT nq T dq) (residual ndof K f (affine nq T q c)) = 0)
    (p : Nat) (hp : p < nq) :
    mulVec nq (sandwich ndof T K) q p = reducedRhs ndof T K f c p := by
  have h := hw (fun p' => if p' = p then 1 else 0)
  rw [← applyTT_adjoint ndof nq T _ _] at h
  have hfn : applyTT ndof T (residual ndof K f (affine nq T q c)) =
      fun p' => reducedRhs ndof T K f c p' - mulVec nq (sandwich ndof T K) q p' := by
    funext p'
    exact reduced_residual ndof nq T K f q c p'
  rw [hfn] at h
  have hsub : dot nq (fun p' => if p' = p then 1 else 0)
        (fun p' => reducedRhs ndof T K f c p' - mulVec nq (sandwich ndof T K) q p') =
      dot nq (fun p' => if p' = p then 1 else 0) (reducedRhs ndof T K f c) -
        dot nq (fun p' => if p' = p then 1 else 0) (mulVec nq (sandwich ndof T K) q) :=
    dot_sub_right nq _ _ _
  rw [hsub] at h
  have hleft : dot nq (fun p' => if p' = p then 1 else 0) (mulVec nq (sandwich ndof T K) q) =
      mulVec nq (sandwich ndof T K) q p := by
    unfold dot
    have hc : sumRange nq (fun p' => (if p' = p then 1 else 0) *
          mulVec nq (sandwich ndof T K) q p') =
        sumRange nq (fun p' => if p' = p then mulVec nq (sandwich ndof T K) q p' else 0) :=
      sumRange_congr (fun p' _ => by by_cases hp' : p' = p <;> simp [hp'])
    rw [hc, sumRange_delta]
    simp [hp]
  have hright : dot nq (fun p' => if p' = p then 1 else 0) (reducedRhs ndof T K f c) =
      reducedRhs ndof T K f c p := by
    unfold dot
    have hc : sumRange nq (fun p' => (if p' = p then 1 else 0) *
          reducedRhs ndof T K f c p') =
        sumRange nq (fun p' => if p' = p then reducedRhs ndof T K f c p' else 0) :=
      sumRange_congr (fun p' _ => by by_cases hp' : p' = p <;> simp [hp'])
    rw [hc, sumRange_delta]
    simp [hp]
  rw [hleft, hright] at h
  omega

/-! ## 模态：质量矩阵使用同一齐次变换 -/

/-- 模态的约束变换是齐次的（规定值按零处理，`system/modal_runner.cpp` 的注释）。
    变换后的特征残差 `(Tᵀ K T) φ − ω² (Tᵀ M T) φ` 等于 `Tᵀ` 作用在全自由度
    特征残差 `K (T φ) − ω² M (T φ)` 上。 -/
theorem modal_reduced_residual (ndof nq : Nat) (T K M : Mat) (φ : Vec) (ω2 : Int) (p : Nat) :
    mulVec nq (sandwich ndof T K) φ p - ω2 * mulVec nq (sandwich ndof T M) φ p =
      applyTT ndof T (fun a => mulVec ndof K (applyT nq T φ) a -
        ω2 * mulVec ndof M (applyT nq T φ) a) p := by
  have h₁ : applyTT ndof T (fun a => mulVec ndof K (applyT nq T φ) a -
        ω2 * mulVec ndof M (applyT nq T φ) a) p =
      applyTT ndof T (mulVec ndof K (applyT nq T φ)) p -
        applyTT ndof T (fun a => ω2 * mulVec ndof M (applyT nq T φ) a) p :=
    applyTT_sub ndof T _ _ p
  rw [h₁, applyTT_mul, sandwich_apply, sandwich_apply]

/-- 质量矩阵与刚度矩阵用同一变换时，变换后的质量二次型等于全自由度质量二次型
    在 `T q` 上的取值（动能不变）。 -/
theorem quad_sandwich_mass (ndof nq : Nat) (T M : Mat) (q : Vec) :
    quad nq (sandwich ndof T M) q = quad ndof M (applyT nq T q) :=
  quad_sandwich ndof nq T M q

/-- 集中质量正定且 T 满列秩时，变换后的质量矩阵正定。 -/
theorem modal_mass_posDef {ndof nq : Nat} (T : Mat) {M : Mat}
    (hM : PosDef ndof M) (hT : FullColumnRank ndof nq T) :
    PosDef nq (sandwich ndof T M) :=
  sandwich_posDef T hM hT

/-! ## 选择矩阵：普通 SPC 缩减是同一变换的特例 -/

/-- 选择矩阵：保留未知量 `p` 对应全局自由度 `retain p`。
    对应 `linearstatic_runner.cpp` 的 `old_to_free` / `free_to_old`。 -/
def selectT (retain : Nat → Nat) : Mat := fun a p => if a = retain p then 1 else 0

theorem applyTT_selectT (ndof : Nat) (retain : Nat → Nat) (r : Vec) (p : Nat)
    (h : retain p < ndof) :
    applyTT ndof (selectT retain) r p = r (retain p) := by
  unfold applyTT selectT
  have hc : sumRange ndof (fun a => (if a = retain p then 1 else 0) * r a) =
      sumRange ndof (fun a => if a = retain p then r a else 0) :=
    sumRange_congr (fun a _ => by by_cases ha : a = retain p <;> simp [ha])
  rw [hc, sumRange_delta]
  simp [h]

theorem applyT_selectT (nq : Nat) (retain : Nat → Nat) (q : Vec) (a : Nat)
    (ha : a < nq) (hinj : ∀ p < nq, retain a = retain p → a = p) :
    applyT nq (selectT retain) q (retain a) = q a := by
  unfold applyT selectT
  have hc : sumRange nq (fun p => (if retain a = retain p then 1 else 0) * q p) =
      sumRange nq (fun p => if a = p then q p else 0) := by
    refine sumRange_congr (fun p hp_lt => ?_)
    by_cases hp : retain a = retain p
    · have hpeq : a = p := hinj p hp_lt hp
      simp [hpeq]
    · have hne : a ≠ p := fun heq => hp (by rw [heq])
      simp [hp, hne]
  rw [hc, sumRange_delta']
  simp [ha]

/-- 选择矩阵下的 `Tᵀ K T` 就是主子块 `K_ff`。 -/
theorem sandwich_selectT (ndof : Nat) (retain : Nat → Nat) (K : Mat) (p q : Nat)
    (hp : retain p < ndof) (hq : retain q < ndof) :
    sandwich ndof (selectT retain) K p q = K (retain p) (retain q) := by
  unfold sandwich
  have hmv : mulVec ndof K (colT (selectT retain) q) = fun a => K a (retain q) := by
    funext a
    unfold mulVec colT selectT
    have hc : sumRange ndof (fun b => K a b * (if b = retain q then 1 else 0)) =
        sumRange ndof (fun b => if b = retain q then K a b else 0) :=
      sumRange_congr (fun b _ => by by_cases hb : b = retain q <;> simp [hb])
    rw [hc, sumRange_delta]
    simp [hq]
  rw [hmv]
  unfold dot colT selectT
  have hc : sumRange ndof (fun a => (if a = retain p then 1 else 0) * K a (retain q)) =
      sumRange ndof (fun a => if a = retain p then K a (retain q) else 0) :=
    sumRange_congr (fun a _ => by by_cases ha : a = retain p <;> simp [ha])
  rw [hc, sumRange_delta]
  simp [hp]

/-- 选择矩阵满列秩：保留自由度互不相同即可（`free_to_old` 是单射）。 -/
theorem selectT_fullColumnRank (ndof nq : Nat) (retain : Nat → Nat)
    (hrange : ∀ p < nq, retain p < ndof)
    (hinj : ∀ p₁ < nq, ∀ p₂ < nq, retain p₁ = retain p₂ → p₁ = p₂) :
    FullColumnRank ndof nq (selectT retain) := by
  intro q hq
  obtain ⟨p, hp, hne⟩ := hq
  refine ⟨retain p, hrange p hp, ?_⟩
  rw [applyT_selectT nq retain q p hp (fun p' hp' h => hinj p hp p' hp' h)]
  exact hne

/-- 只要约化矩阵正定，T 必须满列秩，即使 K 本身不是正定矩阵。 -/
theorem posDef_requires_rank {ndof nq : Nat} {T K : Mat}
    (h : PosDef nq (sandwich ndof T K)) : FullColumnRank ndof nq T := by
  intro q hq
  have hp := h.2 q hq
  rw [quad_sandwich] at hp
  apply Classical.byContradiction
  intro hn
  have hz : ∀ i < ndof, applyT nq T q i = 0 := by
    intro i hi
    exact Classical.byContradiction (fun hne => hn ⟨i, hi, hne⟩)
  unfold quad at hp
  rw [dot_congr hz (fun _ _ => rfl), dot_zero_left] at hp
  omega

end NovaFEA.Core
