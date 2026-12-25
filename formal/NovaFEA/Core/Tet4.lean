/-
  C3D4 单个有效构形的内力，精确域算术。与 Tet4ElementOperators.cpp 一致，
  T 的行是前三个节点相对于第四个节点的边。两构形都取正向单元，
  因而 abs(det T) = -det T。这里只建模有向体积，几何准入由调用方保证。
  不涉及本构演化、失败分支、切线或浮点误差。
-/
import Std

namespace NovaFEA.Tet4

abbrev Vec (R : Type) := Fin 3 → R
abbrev Mat (R : Type) := Fin 3 → Vec R
abbrev Nodes (R : Type) := Fin 4 → Vec R

variable {R : Type} [Lean.Grind.Field R]

def dot (x y : Vec R) := x 0 * y 0 + x 1 * y 1 + x 2 * y 2
def mul (A B : Mat R) : Mat R := fun i j => dot (A i) (fun k => B k j)
def ident : Mat R := fun i j => if i = j then 1 else 0
def transpose (A : Mat R) : Mat R := fun i j => A j i

def det (A : Mat R) : R :=
  A 0 0 * (A 1 1 * A 2 2 - A 1 2 * A 2 1)
  - A 0 1 * (A 1 0 * A 2 2 - A 1 2 * A 2 0)
  + A 0 2 * (A 1 0 * A 2 1 - A 1 1 * A 2 0)

def edges (x : Nodes R) : Mat R := fun a i => x a.castSucc i - x 3 i
def current (X u : Nodes R) : Nodes R := fun a i => X a i + u a i
def volume (x : Nodes R) : R := -det (edges x) / 6

/-- compute_gradients 的输入 B 是边矩阵的逆。最后一个梯度由单位分解给出。 -/
def gradients (B : Mat R) : Nodes R := fun a i =>
  if h : a.val < 3 then B i ⟨a.val, h⟩ else -(B i 0 + B i 1 + B i 2)

/-- Tet4TL.cpp 的 deformation_gradient，保留四个节点的贡献。 -/
def deformation (u G : Nodes R) : Mat R := fun i j =>
  ident i j + u 0 i * G 0 j + u 1 i * G 1 j + u 2 i * G 2 j + u 3 i * G 3 j

/-- H 为逆转置。应力度量转换是本构适配器的契约。 -/
def piola (J : R) (σ H : Mat R) : Mat R := fun i j => J * mul σ H i j

/-- contract_internal_force 的 4 × 3 个节点分量。 -/
def force (vol : R) (s : Mat R) (grad : Nodes R) : Nodes R :=
  fun a i => vol * dot (s i) (grad a)

end NovaFEA.Tet4
