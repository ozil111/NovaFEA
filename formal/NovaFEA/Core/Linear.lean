/-
  有限维精确算术线性代数：有限求和、向量、矩阵、点积、矩阵向量乘与二次型。

  对应 C++：`Eigen::VectorXd` / `Eigen::SparseMatrix<double>` 上的装配与求解。
  设计原则：P7（数值声明需要独立依据）、P1（精确算术下离散问题的数学含义）。

  简化（有意为之）：
  - 全部用 `Int`，即“精确算术”。浮点次序、容差与条件数不在本文件内，
    它们属于 P7 的单独契约（逐位可复现另行声明）。
  - 向量是 `Nat → Int`，矩阵是 `Nat → Nat → Int`，维度作为求和上限显式给出。
    越界下标不取值（求和只覆盖 `0..n-1`），因此“维度不匹配”表现为定理前提，
    而不是隐式补零。
  - 矩阵以函数表示，不区分稀疏与稠密。C++ 的 triplet 与 `setFromTriplets`
    （重复项求和）在 `Core/Assembly.lean` 里按条目列表建模。
-/
namespace NovaFEA.Core

/-- 向量：按方程号取值。 -/
abbrev Vec := Nat → Int

/-- 矩阵：按（行方程，列方程）取值。 -/
abbrev Mat := Nat → Nat → Int

/-! ## 有限求和 -/

/-- 前 `n` 项之和：`sumRange n f = f 0 + … + f (n-1)`。 -/
def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

theorem sumRange_zero : ∀ n, sumRange n (fun _ => 0) = 0
  | 0 => rfl
  | n + 1 => by simp [sumRange, sumRange_zero n]

theorem sumRange_add (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i + g i) = sumRange n f + sumRange n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumRange, ih]; omega

theorem sumRange_sub (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i - g i) = sumRange n f - sumRange n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumRange, ih]; omega

theorem sumRange_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumRange n (fun i => c * f i) = c * sumRange n f := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih => simp [sumRange, ih, Int.mul_add]

theorem sumRange_mul_right (n : Nat) (c : Int) (f : Nat → Int) :
    sumRange n (fun i => f i * c) = sumRange n f * c := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih => simp [sumRange, ih, Int.add_mul]

theorem sumRange_congr {n : Nat} {f g : Nat → Int} (h : ∀ i < n, f i = g i) :
    sumRange n f = sumRange n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [sumRange, ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]

/-- 双重求和可交换次序（Fubini）。装配顺序无关与矩阵乘法的结合性都依赖它。 -/
theorem sumRange_comm (n m : Nat) (g : Nat → Nat → Int) :
    sumRange n (fun i => sumRange m (fun j => g i j)) =
      sumRange m (fun j => sumRange n (fun i => g i j)) := by
  induction n with
  | zero => simp [sumRange, sumRange_zero]
  | succ n ih => simp only [sumRange, ih, ← sumRange_add]

/-- 只在第 `a` 项非零的求和：落在求和范围内时取该项，否则为零。 -/
theorem sumRange_delta (n a : Nat) (f : Nat → Int) :
    sumRange n (fun i => if i = a then f i else 0) = if a < n then f a else 0 := by
  induction n generalizing a with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih a]
    by_cases ha : a < n
    · have hne : n ≠ a := Nat.ne_of_gt ha
      have hlt : a < n + 1 := Nat.lt_succ_of_lt ha
      simp [ha, hne, hlt]
    · by_cases heq : a = n
      · subst heq
        have hlt : a < a + 1 := Nat.lt_succ_self a
        simp [hlt]
      · have hgt : n < a := Nat.lt_of_le_of_ne (Nat.not_lt.mp ha) (Ne.symm heq)
        have hne : n ≠ a := Nat.ne_of_lt hgt
        have hlt : ¬ (a < n + 1) := by omega
        simp [ha, hne, hlt]

/-- 把常数因子推进求和号：`c * Σ f = Σ (c * f)`。 -/
theorem mul_sumRange (n : Nat) (c : Int) (f : Nat → Int) :
    c * sumRange n f = sumRange n (fun i => c * f i) := (sumRange_mul_left n c f).symm

/-- 把常数因子推进求和号：`Σ f * c = Σ (f * c)`。 -/
theorem sumRange_mul (n : Nat) (f : Nat → Int) (c : Int) :
    sumRange n f * c = sumRange n (fun i => f i * c) := (sumRange_mul_right n c f).symm

/-- 只在第 `a` 项取值的求和（等式方向与 `sumRange_delta` 相反）。 -/
theorem sumRange_delta' (n a : Nat) (f : Nat → Int) :
    sumRange n (fun i => if a = i then f i else 0) = if a < n then f a else 0 := by
  have h : sumRange n (fun i => if a = i then f i else 0) =
      sumRange n (fun i => if i = a then f i else 0) := by
    refine sumRange_congr (fun i _ => ?_)
    by_cases hi : a = i
    · subst hi; simp
    · have hi' : i ≠ a := fun heq => hi heq.symm
      simp [hi, hi']
  rw [h, sumRange_delta]

/-- 列表求和与 `sumRange` 的对应：按 `List.range` 展开。 -/
theorem sum_map_range (n : Nat) (f : Nat → Int) :
    ((List.range n).map f).sum = sumRange n f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp [sumRange]

/-- 列表 `flatMap` 后的求和等于逐项求和之和。 -/
theorem sum_flatMap_range {α : Type} (n : Nat) (g : Nat → List α) (f : α → Int) :
    (((List.range n).flatMap g).map f).sum =
      sumRange n (fun a => ((g a).map f).sum) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, List.map_append, List.sum_append, ih]
    simp [sumRange]

/-! ## 点积 -/

/-- 前 `n` 个分量的点积。 -/
def dot (n : Nat) (u v : Vec) : Int := sumRange n (fun i => u i * v i)

theorem dot_comm (n : Nat) (u v : Vec) : dot n u v = dot n v u := by
  unfold dot
  exact sumRange_congr (fun i _ => Int.mul_comm (u i) (v i))

theorem dot_add_right (n : Nat) (u v w : Vec) :
    dot n u (fun i => v i + w i) = dot n u v + dot n u w := by
  unfold dot
  rw [← sumRange_add]
  exact sumRange_congr (fun i _ => Int.mul_add (u i) (v i) (w i))

theorem dot_add_left (n : Nat) (u v w : Vec) :
    dot n (fun i => u i + v i) w = dot n u w + dot n v w := by
  unfold dot
  rw [← sumRange_add]
  exact sumRange_congr (fun i _ => Int.add_mul (u i) (v i) (w i))

theorem dot_sub_right (n : Nat) (u v w : Vec) :
    dot n u (fun i => v i - w i) = dot n u v - dot n u w := by
  unfold dot
  rw [← sumRange_sub]
  exact sumRange_congr (fun i _ => Int.mul_sub (u i) (v i) (w i))

theorem dot_sub_left (n : Nat) (u v w : Vec) :
    dot n (fun i => u i - v i) w = dot n u w - dot n v w := by
  unfold dot
  rw [← sumRange_sub]
  exact sumRange_congr (fun i _ => Int.sub_mul (u i) (v i) (w i))

theorem dot_mul_right (n : Nat) (c : Int) (u v : Vec) :
    dot n u (fun i => c * v i) = c * dot n u v := by
  unfold dot
  dsimp only []
  rw [← sumRange_mul_left]
  exact sumRange_congr (fun i _ => by ac_rfl)

theorem dot_mul_left (n : Nat) (c : Int) (u v : Vec) :
    dot n (fun i => c * u i) v = c * dot n u v := by
  unfold dot
  dsimp only []
  rw [← sumRange_mul_left]
  exact sumRange_congr (fun i _ => by ac_rfl)

theorem dot_zero_right (n : Nat) (u : Vec) : dot n u (fun _ => 0) = 0 := by
  unfold dot
  simpa using sumRange_zero n

theorem dot_zero_left (n : Nat) (v : Vec) : dot n (fun _ => 0) v = 0 := by
  unfold dot
  simpa using sumRange_zero n

theorem dot_congr {n : Nat} {u₁ u₂ v₁ v₂ : Vec}
    (hu : ∀ i < n, u₁ i = u₂ i) (hv : ∀ i < n, v₁ i = v₂ i) :
    dot n u₁ v₁ = dot n u₂ v₂ :=
  sumRange_congr (fun i hi => by rw [hu i hi, hv i hi])

/-- 点积与单点取值：只有第 `a` 个分量非零时，点积取该分量。 -/
theorem dot_delta (n a : Nat) (du : Vec) (v : Int) :
    dot n du (fun i => if a = i then v else 0) = if a < n then du a * v else 0 := by
  unfold dot
  have h : sumRange n (fun i => du i * (if a = i then v else 0)) =
      sumRange n (fun i => if a = i then du i * v else 0) :=
    sumRange_congr (fun i _ => by by_cases hi : a = i <;> simp [hi])
  rw [h, sumRange_delta']

/-! ## 矩阵向量乘 -/

/-- 矩阵向量乘：`mulVec n A u` 的第 `i` 行是 `A` 的第 `i` 行与 `u` 的点积。 -/
def mulVec (n : Nat) (A : Mat) (u : Vec) : Vec := fun i => sumRange n (fun j => A i j * u j)

theorem mulVec_add_matrix (n : Nat) (A B : Mat) (u : Vec) (i : Nat) :
    mulVec n (fun a b => A a b + B a b) u i = mulVec n A u i + mulVec n B u i := by
  unfold mulVec
  rw [← sumRange_add]
  exact sumRange_congr (fun j _ => Int.add_mul (A i j) (B i j) (u j))

theorem mulVec_sub_matrix (n : Nat) (A B : Mat) (u : Vec) (i : Nat) :
    mulVec n (fun a b => A a b - B a b) u i = mulVec n A u i - mulVec n B u i := by
  unfold mulVec
  rw [← sumRange_sub]
  exact sumRange_congr (fun j _ => Int.sub_mul (A i j) (B i j) (u j))

theorem mulVec_add_vec (n : Nat) (A : Mat) (u v : Vec) (i : Nat) :
    mulVec n A (fun j => u j + v j) i = mulVec n A u i + mulVec n A v i := by
  unfold mulVec
  rw [← sumRange_add]
  exact sumRange_congr (fun j _ => Int.mul_add (A i j) (u j) (v j))

theorem mulVec_sub_vec (n : Nat) (A : Mat) (u v : Vec) (i : Nat) :
    mulVec n A (fun j => u j - v j) i = mulVec n A u i - mulVec n A v i := by
  unfold mulVec
  rw [← sumRange_sub]
  exact sumRange_congr (fun j _ => Int.mul_sub (A i j) (u j) (v j))

theorem mulVec_mul_vec (n : Nat) (c : Int) (A : Mat) (u : Vec) (i : Nat) :
    mulVec n A (fun j => c * u j) i = c * mulVec n A u i := by
  unfold mulVec
  dsimp only []
  rw [← sumRange_mul_left]
  exact sumRange_congr (fun j _ => by ac_rfl)

theorem mulVec_zero_matrix (n : Nat) (u : Vec) (i : Nat) :
    mulVec n (fun _ _ => 0) u i = 0 := by
  unfold mulVec
  simpa using sumRange_zero n

theorem mulVec_zero_vec (n : Nat) (A : Mat) (i : Nat) :
    mulVec n A (fun _ => 0) i = 0 := by
  unfold mulVec
  simpa using sumRange_zero n

theorem mulVec_congr {n : Nat} {A₁ A₂ : Mat} {u₁ u₂ : Vec}
    (hA : ∀ i j, i < n → j < n → A₁ i j = A₂ i j) (hu : ∀ j < n, u₁ j = u₂ j)
    (i : Nat) (hi : i < n) :
    mulVec n A₁ u₁ i = mulVec n A₂ u₂ i :=
  sumRange_congr (fun j hj => by rw [hA i j hi hj, hu j hj])

/-! ## 对称性与二次型 -/

/-- 矩阵对称。 -/
def Symmetric (A : Mat) : Prop := ∀ i j, A i j = A j i

/-- 二次型 `uᵀ A u`，即虚功在 `δu = u` 时的取值。 -/
def quad (n : Nat) (A : Mat) (u : Vec) : Int := dot n u (mulVec n A u)

/-- 向量在前 `n` 个分量上非零。 -/
def NonZeroOn (n : Nat) (u : Vec) : Prop := ∃ i < n, u i ≠ 0

/-- 正定：对称，且任何非零向量的二次型为正。 -/
def PosDef (n : Nat) (A : Mat) : Prop :=
  Symmetric A ∧ ∀ u : Vec, NonZeroOn n u → quad n A u > 0

theorem quad_congr {n : Nat} {A₁ A₂ : Mat} {u₁ u₂ : Vec}
    (hA : ∀ i j, i < n → j < n → A₁ i j = A₂ i j) (hu : ∀ j < n, u₁ j = u₂ j) :
    quad n A₁ u₁ = quad n A₂ u₂ := by
  unfold quad dot
  exact sumRange_congr (fun i hi => by
    rw [mulVec_congr hA hu i hi, hu i hi])

/-- 对称矩阵的双线性型可交换两个变元：`xᵀ A y = yᵀ A x`。
    这是“虚功与检验位移的取法无关”的代数形式。 -/
theorem bilinear_symm {n : Nat} {A : Mat} (hA : Symmetric A) (x y : Vec) :
    dot n x (mulVec n A y) = dot n y (mulVec n A x) := by
  unfold dot mulVec
  have h₁ : sumRange n (fun i => x i * sumRange n (fun j => A i j * y j)) =
      sumRange n (fun i => sumRange n (fun j => x i * (A i j * y j))) := by
    refine sumRange_congr (fun i _ => ?_)
    rw [sumRange_mul_left]
  have h₂ : sumRange n (fun i => sumRange n (fun j => x i * (A i j * y j))) =
      sumRange n (fun j => sumRange n (fun i => x i * (A i j * y j))) :=
    sumRange_comm n n (fun i j => x i * (A i j * y j))
  have h₃ : sumRange n (fun j => sumRange n (fun i => x i * (A i j * y j))) =
      sumRange n (fun j => sumRange n (fun i => y j * (A j i * x i))) := by
    refine sumRange_congr (fun j _ => sumRange_congr (fun i _ => ?_))
    rw [hA i j]
    ac_rfl
  have h₄ : sumRange n (fun j => sumRange n (fun i => y j * (A j i * x i))) =
      sumRange n (fun j => y j * sumRange n (fun i => A j i * x i)) := by
    refine sumRange_congr (fun j _ => ?_)
    rw [sumRange_mul_left]
  rw [h₁, h₂, h₃, h₄]

/-- 平方非负。 -/
theorem mul_self_nonneg (a : Int) : 0 ≤ a * a := by
  cases a with
  | ofNat n => exact Int.natCast_nonneg (n * n)
  | negSucc n => exact Int.natCast_nonneg ((n + 1) * (n + 1))

/-! ## 非负求和 -/

theorem sumRange_nonneg : ∀ {n : Nat} {f : Nat → Int}, (∀ i < n, 0 ≤ f i) → 0 ≤ sumRange n f
  | 0, _, _ => by simp [sumRange]
  | n + 1, f, h => by
    have ih := sumRange_nonneg (n := n) (f := f) (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have hn : 0 ≤ f n := h n (Nat.lt_succ_self n)
    simp only [sumRange]
    exact Int.add_nonneg ih hn

theorem sumRange_pos_of_nonneg : ∀ {n : Nat} {f : Nat → Int},
    (∀ i < n, 0 ≤ f i) → (∃ i < n, 0 < f i) → 0 < sumRange n f
  | 0, _, _, hex => by
    obtain ⟨i, hi, _⟩ := hex
    omega
  | n + 1, f, h, hex => by
    have hn : 0 ≤ f n := h n (Nat.lt_succ_self n)
    simp only [sumRange]
    by_cases hpos : 0 < f n
    · have ih := sumRange_nonneg (n := n) (f := f) (fun i hi => h i (Nat.lt_succ_of_lt hi))
      omega
    · obtain ⟨i, hi, hipos⟩ := hex
      have hine : i < n := by
        by_cases heq : i = n
        · subst heq
          exact absurd hipos hpos
        · omega
      have ih := sumRange_pos_of_nonneg (n := n) (f := f)
        (fun i' hi' => h i' (Nat.lt_succ_of_lt hi')) ⟨i, hine, hipos⟩
      omega

/-! ## 二次型对矩阵的线性性 -/

theorem quad_add_matrix (n : Nat) (A B : Mat) (u : Vec) :
    quad n (fun i j => A i j + B i j) u = quad n A u + quad n B u := by
  unfold quad dot
  rw [← sumRange_add]
  refine sumRange_congr (fun i _ => ?_)
  rw [mulVec_add_matrix, Int.mul_add]

theorem quad_sub_matrix (n : Nat) (A B : Mat) (u : Vec) :
    quad n (fun i j => A i j - B i j) u = quad n A u - quad n B u := by
  unfold quad dot
  rw [← sumRange_sub]
  refine sumRange_congr (fun i _ => ?_)
  rw [mulVec_sub_matrix, Int.mul_sub]

theorem quad_mul_matrix (n : Nat) (c : Int) (A : Mat) (u : Vec) :
    quad n (fun i j => c * A i j) u = c * quad n A u := by
  unfold quad dot
  rw [← sumRange_mul_left]
  refine sumRange_congr (fun i _ => ?_)
  have hmv : mulVec n (fun a b => c * A a b) u i = c * mulVec n A u i := by
    unfold mulVec
    dsimp only []
    rw [← sumRange_mul_left]
    exact sumRange_congr (fun j _ => by ac_rfl)
  rw [hmv]
  ac_rfl

/-! ## 恒等矩阵 -/

/-- 恒等矩阵。维度由使用它的求和上限给出，因此这里不带维度参数。 -/
def identMat : Mat := fun i j => if i = j then 1 else 0

theorem identMat_symmetric : Symmetric identMat := by
  intro i j
  unfold identMat
  by_cases h : i = j
  · subst h; simp
  · have h' : j ≠ i := fun heq => h heq.symm
    simp [h, h']

theorem mulVec_identMat (n : Nat) (v : Vec) (i : Nat) (hi : i < n) :
    mulVec n identMat v i = v i := by
  unfold mulVec identMat
  have hc : sumRange n (fun j => (if i = j then 1 else 0) * v j) =
      sumRange n (fun j => if i = j then v j else 0) :=
    sumRange_congr (fun j _ => by by_cases h : i = j <;> simp [h])
  rw [hc, sumRange_delta']
  simp [hi]

theorem quad_identMat (n : Nat) (u : Vec) : quad n identMat u = dot n u u := by
  unfold quad dot
  exact sumRange_congr (fun i hi => by rw [mulVec_identMat n u i hi])

/-- 恒等矩阵正定。 -/
theorem identMat_posDef (n : Nat) : PosDef n identMat := by
  refine ⟨identMat_symmetric, ?_⟩
  intro u hu
  rw [quad_identMat]
  unfold dot
  obtain ⟨i, hi, hne⟩ := hu
  refine sumRange_pos_of_nonneg (fun j _ => mul_self_nonneg (u j)) ⟨i, hi, ?_⟩
  have hpos : 0 < u i * u i := by
    by_cases hlt : u i < 0
    · have hpos' : 0 < -(u i) := by omega
      have hsq : u i * u i = (-(u i)) * (-(u i)) := by
        simp [Int.neg_mul_neg]
      rw [hsq]
      exact Int.mul_pos hpos' hpos'
    · have hgt : 0 < u i := by omega
      exact Int.mul_pos hgt hgt
  exact hpos

end NovaFEA.Core
