import NovaFEA.Core.Tet4

namespace NovaFEA.Tet4
variable {R : Type} [Lean.Grind.Field R]

private theorem mul_assoc (A B C : Mat R) :
    mul (mul A B) C = mul A (mul B C) := by
  funext i j
  simp only [mul, dot]
  grind only

private theorem det_mul (A B : Mat R) :
    det (mul A B) = det A * det B := by
  simp only [det, mul, dot]
  grind only

private theorem det_transpose (A : Mat R) : det (transpose A) = det A := by
  simp only [det, transpose]
  grind only

private theorem mul_ident (A : Mat R) : mul A ident = A := by
  funext i j
  match j with
  | 0 | 1 | 2 => simp [mul, dot, ident] <;> grind only

private theorem ident_mul (A : Mat R) : mul ident A = A := by
  funext i j
  match i with
  | 0 | 1 | 2 => simp [mul, dot, ident] <;> grind only

/-- L1：两个应力度量对应同一响应时，逐节点缩并等价。 -/
theorem contraction_eq (V v J : R) (σ H : Mat R) (G g : Nodes R)
    (hv : v = J * V) (hg : ∀ a i, g a i = dot (H i) (G a)) :
    force V (piola J σ H) G = force v σ g := by
  funext a i
  simp only [force, dot, piola, mul, hg, hv]
  grind only

/-- 由四节点位移展开 F，得到 Fᵀ = I + B · T(u)。 -/
private theorem deformation_transpose (u : Nodes R) (B : Mat R) :
    transpose (deformation u (gradients B)) =
      fun i j => ident i j + mul B (edges u) i j := by
  funext i j
  have h : ident j i = (ident i j : R) := by simp [ident, eq_comm]
  simp only [transpose, deformation, h, mul, dot, edges]
  simp [gradients]
  grind only

/-- 从节点坐标推导 T(x) = T(X) Fᵀ，约定 x = X + u。 -/
theorem edges_current (X u : Nodes R) (B : Mat R) (hB : mul (edges X) B = ident) :
    edges (current X u) = mul (edges X) (transpose (deformation u (gradients B))) := by
  rw [deformation_transpose]
  have hu : mul (edges X) (mul B (edges u)) = edges u := by
    rw [← mul_assoc, hB, ident_mul]
  funext i j
  have h₁ := congrFun (congrFun hu i) j
  have h₂ := congrFun (congrFun (mul_ident (edges X)) i) j
  simp only [mul, dot, edges, current] at h₁ h₂ ⊢
  grind only

/-- L2：由两个构形的独立逆矩阵见证推出四个梯度的变换，含节点 4。 -/
theorem gradients_current (X u : Nodes R) (B b H : Mat R)
    (hB : mul (edges X) B = ident)
    (hb : mul b (edges (current X u)) = ident)
    (hH : mul (transpose (deformation u (gradients B))) H = ident) :
    ∀ a i, gradients b a i = dot (H i) (gradients B a) := by
  have h : mul (edges (current X u)) (mul H B) = ident := by
    rw [edges_current X u B hB, mul_assoc, ← mul_assoc _ H, hH, ident_mul, hB]
  have heq : b = mul H B := by
    calc
      b = mul b ident := (mul_ident b).symm
      _ = mul H B := by rw [← h, ← mul_assoc, hb, ident_mul]
  rw [heq]
  intro a i
  unfold dot
  by_cases ha : a.val < 3
  · simp [gradients, ha, mul, dot]
  · simp [gradients, ha, mul, dot]
    grind only

/-- L3：从两个边矩阵的行列式计算体积比。 -/
theorem volume_current (X u : Nodes R) (B : Mat R) (hB : mul (edges X) B = ident) :
    volume (current X u) = det (deformation u (gradients B)) * volume X := by
  unfold volume
  rw [edges_current X u B hB, det_mul, det_transpose]
  simp only [Lean.Grind.Field.div_eq_mul_inv]
  grind only

/-- L4：输入坐标、试位移和同一材料响应，仅要求三个逆矩阵恒等式和 Piola 关系。 -/
theorem tl_eq_ul (X u : Nodes R) (B b H P σ : Mat R)
    (hB : mul (edges X) B = ident)
    (hb : mul b (edges (current X u)) = ident)
    (hH : mul (transpose (deformation u (gradients B))) H = ident)
    (hp : P = piola (det (deformation u (gradients B))) σ H) :
    force (volume X) P (gradients B) =
      force (volume (current X u)) σ (gradients b) := by
  rw [hp]
  exact contraction_eq _ _ _ _ _ _ _ (volume_current X u B hB)
    (gradients_current X u B b H hB hb hH)

end NovaFEA.Tet4

/- 精确有理数实例：T(X) = -I，沿 x 拉伸两倍并叠加 xy 剪切。
   F 的首行是 (2,1,0)，J = 2。σ = I。纯对角例子辨别不了逆和逆转置。 -/
namespace NovaFEA.Tet4.Shear

private def X : Nodes Rat := fun a i => if a.val = i.val then -1 else 0
private def u : Nodes Rat := fun a i => if i = 0 ∧ a.val < 2 then -1 else 0
private def B : Mat Rat := fun i j => -ident i j
private def H : Mat Rat := fun i j =>
  if j = 0 then (if i = 0 then 1/2 else if i = 1 then -1/2 else 0) else ident i j
private def b : Mat Rat := fun i j => -H i j
private def P : Mat Rat := fun i j => 2 * H i j

/-- 非空见证：两套独立给出的梯度、应力度量满足主定理的全部前提。 -/
theorem valid :
    force (volume X) P (gradients B) =
      force (volume (current X u)) ident (gradients b) := by
  apply tl_eq_ul X u B b H P ident
  all_goals
    funext i j
    match i, j with
    | 0, 0 | 0, 1 | 0, 2 | 1, 0 | 1, 1 | 1, 2 | 2, 0 | 2, 1 | 2, 2 => decide +kernel

/-- 若误用 J σ F⁻¹，第一节点的 y 内力从 1/6 变为 0。 -/
theorem wrong_transpose :
    force (volume X) (transpose P) (gradients B) 0 1 = 0 ∧
    force (volume (current X u)) ident (gradients b) 0 1 = 1/6 ∧
    force (volume X) (transpose P) (gradients B) ≠
      force (volume (current X u)) ident (gradients b) := by
  refine ⟨by decide +kernel, by decide +kernel, ?_⟩
  intro heq
  exact (by decide +kernel : force (volume X) (transpose P) (gradients B) 0 1 ≠
    force (volume (current X u)) ident (gradients b) 0 1) (congrFun (congrFun heq 0) 1)

end NovaFEA.Tet4.Shear
